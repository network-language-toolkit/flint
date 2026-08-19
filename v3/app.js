// Flint FOIA Search v3 — static-page front end.
//
// Architecture: no database engine. The page cold-loads a packed 2-bit
// (uint2) learned-scalar-quantization scan tier (~25 MB Brotli over the wire,
// 83.9 MB decoded) covering all 327,670 emails, plus a per-dim codebook. For
// each query the page POSTs the text to the Cloudflare Worker (which holds
// the HF API token and returns the BGE-large embedding), scans the whole
// corpus locally via a 256-entry lookup table per 4-dim group, takes the
// top-100 candidates, range-fetches their float32 vectors for an exact
// rescore, collapses near-duplicate FOIA re-productions, and range-fetches
// display metadata for just the shown results.

const WORKER_URL = 'https://flint-embed.flint-search.workers.dev/embed';

// Production artifact host (Cloudflare R2). Overridable for local dev:
//   ?artifacts=http://localhost:8123
const DEFAULT_ARTIFACT_BASE = 'https://flint-artifacts.flint-search.workers.dev';
const ARTIFACT_BASE =
  new URLSearchParams(location.search).get('artifacts') || DEFAULT_ARTIFACT_BASE;

const QUERY_PROMPT = 'Represent this sentence for searching relevant passages: ';
const DIM = 1024;
const GROUPS = DIM / 4;
const ROW_BYTES = GROUPS;          // 256 B/email in the uint2 tier
const VEC_BYTES = DIM * 4;         // 4096 B/email in the float32 rescore tier
const VEC_SHARD_ROWS = 65536;      // rescore tier is sharded for R2 upload limits
const CANDIDATES = 100;            // scan pool depth (measured: J@10 = 1.0000)

// Archive.org repos that have a browseable "details" landing page.
const VALID_ARCHIVE = new Set([
  'MSP004', 'MSP005', 'MSP008', 'MSP009', 'MSP011', 'MSP012',
  'Staff_1', 'Staff_10', 'Staff_11', 'Staff_12', 'Staff_13',
  'Staff_14', 'Staff_15', 'Staff_16', 'Staff_17',
]);

const S3_PREFIX = 'https://rjdgrlmrpwnzwmdwgizseanca.s3.us-east-2.amazonaws.com';
const METADATA_KEYS = ['From', 'Date', 'To', 'Cc', 'Subject', 'Attachment'];

// ----- Artifact bootstrap ----------------------------------------------------

let index = null;   // { rows, codes, centers, dupGroup, metaOffsets }
let indexReady = null;

function artifactUrl(name) {
  return `${ARTIFACT_BASE}/${name}`;
}

async function fetchBuffer(name) {
  const res = await fetch(artifactUrl(name));
  if (!res.ok) throw new Error(`Failed to fetch ${name}: HTTP ${res.status}`);
  return res.arrayBuffer();
}

async function initIndex() {
  setStatus('Downloading search index (~25 MB, one-time)…', 'info');
  const manifestRes = await fetch(artifactUrl('manifest.json'));
  if (!manifestRes.ok) throw new Error(`Failed to fetch manifest: HTTP ${manifestRes.status}`);
  const manifest = await manifestRes.json();
  const rows = manifest.rows;

  const [codesBuf, centersBuf, dupBuf, offBuf] = await Promise.all([
    fetchBuffer('uint2_codes.bin'),
    fetchBuffer('uint2_centers.f32'),
    fetchBuffer('dup_group.u32'),
    fetchBuffer('meta_offsets.u64'),
  ]);

  const codes = new Uint8Array(codesBuf);
  if (codes.length !== rows * ROW_BYTES) {
    throw new Error(`uint2 tier size mismatch: ${codes.length} bytes for ${rows} rows`);
  }
  index = {
    rows,
    codes,
    centers: new Float32Array(centersBuf),        // DIM x 4, row-major
    dupGroup: new Uint32Array(dupBuf),
    metaOffsets: new BigUint64Array(offBuf),      // rows + 1 entries
  };
  setStatus('', null);
}

// ----- Embedding (calls the Worker) -----------------------------------------

class RateLimitError extends Error {
  constructor(retryAfter) {
    super(`Too many queries in a short time. Please wait ~${retryAfter}s before searching again.`);
    this.name = 'RateLimitError';
    this.retryAfter = retryAfter;
  }
}

function l2Normalize(vec) {
  let norm = 0;
  for (let i = 0; i < vec.length; i++) norm += vec[i] * vec[i];
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < vec.length; i++) vec[i] /= norm;
  return vec;
}

async function fetchEmbedding(userQuery) {
  // Dev hook: ?devq=N uses row N of the canned query embeddings
  // (queries_f32.bin) so the scan path can be verified without the Worker.
  const devq = new URLSearchParams(location.search).get('devq');
  if (devq !== null) {
    const n = Number(devq) | 0;
    const buf = await fetchRange('queries_f32.bin', n * VEC_BYTES, VEC_BYTES);
    return l2Normalize(new Float32Array(buf));
  }

  const text = QUERY_PROMPT + userQuery;
  const res = await fetch(WORKER_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query: text }),
  });
  if (res.status === 429) {
    let retryAfter = 60;
    try {
      const j = await res.json();
      if (typeof j.retry_after === 'number') retryAfter = j.retry_after;
    } catch { /* ignore */ }
    throw new RateLimitError(retryAfter);
  }
  if (!res.ok) {
    let detail = '';
    try {
      const j = await res.json();
      detail = j.error || j.body || JSON.stringify(j);
    } catch {
      detail = await res.text();
    }
    throw new Error(`Embedding service returned ${res.status}: ${detail.slice(0, 300)}`);
  }
  const { embedding } = await res.json();
  if (!Array.isArray(embedding) || embedding.length !== DIM) {
    throw new Error(`Unexpected embedding shape: length=${embedding?.length}`);
  }
  return l2Normalize(Float32Array.from(embedding));
}

// ----- Scan + rescore --------------------------------------------------------

// 256-entry LUT per 4-dim group: LUT[group][byte] = sum over the 4 dims of
// query[dim] * centers[dim][code], where byte packs the 4 codes 2 bits each.
function buildLut(query, centers) {
  const lut = new Float32Array(GROUPS * 256);
  for (let group = 0; group < GROUPS; group++) {
    const d0 = group * 4;
    const lutBase = group * 256;
    for (let byte = 0; byte < 256; byte++) {
      let score = 0;
      for (let j = 0; j < 4; j++) {
        const code = (byte >> (2 * j)) & 3;
        const dimIndex = d0 + j;
        score += query[dimIndex] * centers[dimIndex * 4 + code];
      }
      lut[lutBase + byte] = score;
    }
  }
  return lut;
}

function topK(scores, k) {
  const idx = [];
  const vals = [];
  for (let i = 0; i < scores.length; i++) {
    const score = scores[i];
    if (idx.length < k) {
      idx.push(i);
      vals.push(score);
      continue;
    }
    let minAt = 0;
    let minVal = vals[0];
    for (let j = 1; j < k; j++) {
      if (vals[j] < minVal) {
        minVal = vals[j];
        minAt = j;
      }
    }
    if (score > minVal) {
      idx[minAt] = i;
      vals[minAt] = score;
    }
  }
  idx.sort((a, b) => scores[b] - scores[a]);
  return idx;
}

function scanCandidates(query) {
  const { rows, codes, centers } = index;
  const lut = buildLut(query, centers);
  const scores = new Float32Array(rows);
  for (let row = 0; row < rows; row++) {
    let sum = 0;
    const codeBase = row * GROUPS;
    for (let group = 0; group < GROUPS; group++) {
      sum += lut[group * 256 + codes[codeBase + group]];
    }
    scores[row] = sum;
  }
  return topK(scores, Math.min(CANDIDATES, rows));
}

async function fetchRange(name, start, length) {
  const res = await fetch(artifactUrl(name), {
    headers: { Range: `bytes=${start}-${start + length - 1}` },
  });
  if (res.status !== 206 && res.status !== 200) {
    throw new Error(`Range fetch of ${name} failed: HTTP ${res.status}`);
  }
  const buf = await res.arrayBuffer();
  if (res.status === 200) {
    // Server ignored the Range header; slice locally (dev-server fallback).
    return buf.slice(start, start + length);
  }
  return buf;
}

async function rescore(query, pool) {
  const scored = await Promise.all(pool.map(async (row) => {
    const shard = Math.floor(row / VEC_SHARD_ROWS);
    const localRow = row % VEC_SHARD_ROWS;
    const name = `vectors_f32_${String(shard).padStart(2, '0')}.bin`;
    const buf = await fetchRange(name, localRow * VEC_BYTES, VEC_BYTES);
    const vec = new Float32Array(buf);
    let dot = 0;
    for (let i = 0; i < DIM; i++) dot += vec[i] * query[i];
    return { row, score: dot };
  }));
  scored.sort((a, b) => b.score - a.score);
  return scored;
}

// Collapse near-duplicate FOIA re-productions: keep the best-scoring row per
// dup_group value, remembering how many pool copies were folded into it.
function collapseDuplicates(ranked) {
  const byGroup = new Map();
  const out = [];
  for (const item of ranked) {
    const group = index.dupGroup[item.row];
    const seen = byGroup.get(group);
    if (seen === undefined) {
      const entry = { ...item, extraCopies: 0 };
      byGroup.set(group, entry);
      out.push(entry);
    } else {
      seen.extraCopies += 1;
    }
  }
  return out;
}

async function fetchMeta(row) {
  const start = Number(index.metaOffsets[row]);
  const end = Number(index.metaOffsets[row + 1]);
  const buf = await fetchRange('meta.jsonl', start, end - start);
  return JSON.parse(new TextDecoder().decode(buf));
}

async function search(userQuery) {
  await indexReady;
  const embedding = await fetchEmbedding(userQuery);
  const pool = scanCandidates(embedding);
  const ranked = await rescore(embedding, pool);
  return collapseDuplicates(ranked);
}

// ----- Result rendering -----------------------------------------------------

function unwrapBraces(s) {
  if (s == null) return '';
  return String(s).replaceAll('{', '').replaceAll('}', '');
}

function escapeText(s) {
  // Strip markdown-syntactic chars that show up in OCR'd text.
  return String(s).replace(/[\\`*_{}#+$"]/g, '').replaceAll('\t', '');
}

function parsePgTextArray(s) {
  if (!s) return [];
  const inner = String(s).trim().replace(/^\{/, '').replace(/\}$/, '');
  if (!inner) return [];
  return inner.split(',')
    .map((part) => part.trim().replace(/^"/, '').replace(/"$/, ''))
    .filter(Boolean);
}

function isEpa(uid) {
  return String(uid || '').startsWith('epa_');
}

function pageImageUrl(directory, stem) {
  return `${S3_PREFIX}/${encodeURIComponent(directory)}/${encodeURIComponent(stem)}.png`;
}

function archiveLinkForRepo(repo) {
  return VALID_ARCHIVE.has(repo)
    ? `https://archive.org/details/snyder_flint_emails/${repo}/`
    : `https://archive.org/download/snyder_flint_emails/${repo}.pdf`;
}

function renderResult(doc, extraCopies) {
  const el = document.createElement('article');
  el.className = 'result';

  // source badge
  const badge = document.createElement('p');
  badge.className = 'source-badge';
  const span = document.createElement('span');
  span.className = isEpa(doc.uid) ? 'badge badge-epa' : 'badge badge-mi';
  span.textContent = isEpa(doc.uid) ? 'EPA release' : 'State of Michigan release';
  badge.appendChild(span);
  if (extraCopies > 0) {
    const dup = document.createElement('span');
    dup.className = 'badge badge-dup';
    dup.textContent = `+${extraCopies} near-duplicate cop${extraCopies === 1 ? 'y' : 'ies'} collapsed`;
    badge.appendChild(dup);
  }
  el.appendChild(badge);

  // metadata block
  for (const key of METADATA_KEYS) {
    const dbKey = key === 'Date' ? 'Sent' : key;
    const raw = unwrapBraces(doc[dbKey]);
    if (!raw) continue;
    const parts = raw.split('","').map(escapeText).filter(Boolean);
    if (!parts.length) continue;
    const p = document.createElement('p');
    p.className = 'meta';
    const small = document.createElement('small');
    small.appendChild(document.createTextNode(`${key}: `));
    const b = document.createElement('b');
    b.textContent = parts.join(', ');
    small.appendChild(b);
    p.appendChild(small);
    el.appendChild(p);
  }

  // parsed-text expander
  const det = document.createElement('details');
  const sum = document.createElement('summary');
  sum.textContent = 'See the Parsed Text';
  det.appendChild(sum);
  const pre = document.createElement('pre');
  pre.textContent = doc.content || '';
  det.appendChild(pre);
  el.appendChild(det);

  // images
  const stems = parsePgTextArray(doc.image_lookup);
  if (!stems.length) return el;

  const imagePaths = stems.map((stem) => pageImageUrl(doc.directory, stem));
  const labels = stems.map((stem) => `${stem}.png`);
  const tabsContainer = document.createElement('div');
  tabsContainer.className = 'image-tabs';

  if (imagePaths.length > 1) {
    const tabButtons = document.createElement('div');
    tabButtons.className = 'tab-buttons';
    const figure = document.createElement('figure');
    const img = document.createElement('img');
    const caption = document.createElement('figcaption');
    figure.appendChild(img);
    figure.appendChild(caption);
    imagePaths.forEach((path, i) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = labels[i];
      btn.setAttribute('aria-selected', i === 0 ? 'true' : 'false');
      btn.addEventListener('click', () => {
        tabButtons.querySelectorAll('button').forEach((b) => b.setAttribute('aria-selected', 'false'));
        btn.setAttribute('aria-selected', 'true');
        img.src = path;
        img.alt = labels[i];
        caption.textContent = labels[i];
      });
      tabButtons.appendChild(btn);
    });
    img.src = imagePaths[0];
    img.alt = labels[0];
    img.loading = 'lazy';
    caption.textContent = labels[0];
    tabsContainer.appendChild(tabButtons);
    tabsContainer.appendChild(figure);
  } else {
    const figure = document.createElement('figure');
    const img = document.createElement('img');
    img.src = imagePaths[0];
    img.alt = labels[0];
    img.loading = 'lazy';
    const caption = document.createElement('figcaption');
    caption.textContent = labels[0];
    figure.appendChild(img);
    figure.appendChild(caption);
    tabsContainer.appendChild(figure);
  }
  el.appendChild(tabsContainer);

  // archive.org link (Michigan collections live under snyder_flint_emails;
  // the EPA release is its own item, epa-flint-documents)
  const archiveHref = isEpa(doc.uid)
    ? 'https://archive.org/details/epa-flint-documents'
    : (doc.directory.match(/^(.+)_jp2$/) ? archiveLinkForRepo(doc.directory.match(/^(.+)_jp2$/)[1]) : null);
  if (archiveHref) {
    const link = document.createElement('p');
    const a = document.createElement('a');
    a.href = archiveHref;
    a.target = '_blank';
    a.rel = 'noopener';
    a.textContent = 'Click here to explore more on Archive.org';
    link.appendChild(a);
    el.appendChild(link);
  }

  return el;
}

// ----- UI wiring ------------------------------------------------------------

const elements = {
  form: document.getElementById('search-form'),
  query: document.getElementById('query'),
  numResults: document.getElementById('num-results'),
  status: document.getElementById('status'),
  results: document.getElementById('results'),
};

function setStatus(text, level) {
  elements.status.textContent = text || '';
  if (level) {
    elements.status.setAttribute('data-level', level);
  } else {
    elements.status.removeAttribute('data-level');
  }
}

async function runSearch() {
  const q = elements.query.value.trim();
  elements.results.innerHTML = '';
  if (!q) return;
  const n = Math.max(1, Math.min(100, Number(elements.numResults.value) || 10));
  setStatus(`Searching for “${q}”…`, 'info');
  try {
    const ranked = (await search(q)).slice(0, n);
    if (!ranked.length) {
      setStatus('No results.', 'info');
      return;
    }
    setStatus(`${ranked.length} result${ranked.length === 1 ? '' : 's'}.`, null);
    const docs = await Promise.all(ranked.map((item) => fetchMeta(item.row)));
    const frag = document.createDocumentFragment();
    docs.forEach((doc, i) => frag.appendChild(renderResult(doc, ranked[i].extraCopies)));
    elements.results.appendChild(frag);
  } catch (e) {
    console.error(e);
    if (e instanceof RateLimitError) {
      setStatus(e.message, 'warning');
    } else {
      setStatus(`Error: ${e.message}`, 'error');
    }
  }
}

elements.form.addEventListener('submit', (e) => {
  e.preventDefault();
  runSearch();
});

document.querySelectorAll('.suggestions button').forEach((btn) => {
  btn.addEventListener('click', () => {
    elements.query.value = btn.dataset.q;
    runSearch();
  });
});

// Kick off the artifact bootstrap once, asynchronously. runSearch() awaits it.
indexReady = initIndex().catch((e) => {
  console.error(e);
  setStatus(`Failed to initialize search engine: ${e.message}`, 'error');
});
