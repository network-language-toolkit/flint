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
// The override is a local-dev hook only; honoring it on the public origin
// would let a crafted link render spoofed "FOIA" content under this domain.
const artifactsParam = new URLSearchParams(location.search).get('artifacts');
const ARTIFACT_BASE =
  (artifactsParam && ['localhost', '127.0.0.1'].includes(location.hostname))
    ? artifactsParam
    : DEFAULT_ARTIFACT_BASE;

const QUERY_PROMPT = 'Represent this sentence for searching relevant passages: ';
const DIM = 1024;
const GROUPS = DIM / 4;
const ROW_BYTES = GROUPS;          // 256 B/email in the uint2 tier
const VEC_BYTES = DIM * 4;         // 4096 B/email in the float32 rescore tier
const VEC_SHARD_ROWS = 65536;      // rescore tier is sharded for R2 upload limits
const CANDIDATES = 100;            // scan pool depth (measured: J@10 = 1.0000)
const MAX_QUERY_LEN = 1000;        // matches MAX_QUERY_LEN in the embed Worker

// Cache the four bootstrap artifacts explicitly so the mobile download gate can
// distinguish a first visit from a reload. Bump this name whenever the packed
// index build changes; Cache Storage is separate from the browser's HTTP cache.
const INDEX_CACHE_PREFIX = 'flint-search-index-';
const INDEX_CACHE_NAME = `${INDEX_CACHE_PREFIX}v3.4-327670-v2`;
const INDEX_BOOTSTRAP_FILES = [
  'uint2_codes.bin',
  'uint2_centers.f32',
  'dup_group.u32',
  'meta_offsets.u64',
];

// Archive.org PDFs that have a browseable BookReader page preview.
const VALID_ARCHIVE = new Set([
  'MSP004', 'MSP005', 'MSP008', 'MSP009', 'MSP011', 'MSP012',
  'Staff_1', 'Staff_10', 'Staff_11', 'Staff_12', 'Staff_13',
  'Staff_14', 'Staff_15', 'Staff_16', 'Staff_17',
]);

// Archive.org's displayed decimal-MB sizes (floor(bytes / 1,000,000)) for
// Michigan PDFs that do not have a BookReader page preview.
const ARCHIVE_PDF_SIZE_MB = new Map([
  ['deq025', 233],
  ['deq026', 255],
  ['deq027', 248],
  ['deq028', 142],
  ['deq24', 114],
  ['DHHS002', 286],
  ['DHHS1', 31],
  ['DTMB001', 115],
  ['DTMB002', 174],
  ['DTMB003', 214],
  ['DTMB004', 140],
  ['DTMB005', 210],
  ['DTMB006', 203],
  ['DTMB007', 319],
  ['DTMB008', 285],
  ['DTMB009', 401],
  ['DTMB010', 190],
  ['DTMB011', 416],
  ['DTMB012', 199],
  ['DTMB013', 212],
  ['DTMB014', 237],
  ['DTMB015', 275],
  ['DTMB016', 172],
  ['DTMB017', 175],
  ['DTMB018', 228],
  ['DTMB019', 185],
  ['DTMB020', 207],
  ['DTMB021', 231],
  ['DTMB022', 190],
  ['DTMB023', 209],
  ['DTMB024', 210],
  ['DTMB025', 205],
  ['DTMB026', 289],
  ['DTMB027', 437],
  ['DTMB028', 218],
  ['DTMB029', 367],
  ['DTMB030', 454],
  ['DTMB031', 573],
  ['DTMB032', 205],
  ['DTMB033', 212],
  ['DTMB034', 175],
  ['GOV004', 208],
  ['GOV005', 231],
  ['GOV1', 56],
  ['MSP001', 281],
  ['MSP002', 290],
  ['MSP003', 326],
  ['MSP006', 296],
  ['MSP007', 263],
  ['MSP010', 265],
  ['snyder-flint-emails-jan2016release', 32],
  ['Staff_18', 72],
  ['Staff_2', 384],
  ['Staff_3', 291],
  ['Staff_4', 491],
  ['Staff_5', 500],
  ['Staff_6', 443],
  ['Staff_7', 313],
  ['Staff_8', 433],
  ['Staff_9', 614],
  ['TED001', 22],
  ['TIA001', 69],
  ['Treasury1', 259],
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
  const url = artifactUrl(name);
  let cache = null;

  if ('caches' in window && INDEX_BOOTSTRAP_FILES.includes(name)) {
    try {
      cache = await caches.open(INDEX_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) return cached.arrayBuffer();
    } catch (e) {
      console.warn(`Could not read ${name} from the browser cache.`, e);
    }
  }

  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${name}: HTTP ${res.status}`);

  let cacheWrite = Promise.resolve();
  if (cache) {
    cacheWrite = cache.put(url, res.clone()).catch((e) => {
      // Storage may be unavailable or full (notably in private browsing). The
      // current search can still proceed; only the next reload may ask again.
      console.warn(`Could not save ${name} in the browser cache.`, e);
    });
  }
  const buffer = await res.arrayBuffer();
  await cacheWrite;
  return buffer;
}

async function cachedIndexAvailable() {
  if (!('caches' in window)) return false;
  try {
    const cache = await caches.open(INDEX_CACHE_NAME);
    const matches = await Promise.all(
      INDEX_BOOTSTRAP_FILES.map((name) => cache.match(artifactUrl(name))),
    );
    return matches.every(Boolean);
  } catch (e) {
    console.warn('Could not inspect the saved search index.', e);
    return false;
  }
}

async function removeOutdatedIndexCaches() {
  if (!('caches' in window)) return;
  try {
    const names = await caches.keys();
    await Promise.all(
      names
        .filter((name) => name.startsWith(INDEX_CACHE_PREFIX) && name !== INDEX_CACHE_NAME)
        .map((name) => caches.delete(name)),
    );
  } catch (e) {
    console.warn('Could not remove an outdated saved search index.', e);
  }
}

async function initIndex(fromCache = false) {
  setStatus(
    fromCache
      ? 'Loading the saved search index…'
      : 'Downloading search index (~25 MB, one-time)…',
    'info',
  );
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
  if (!index) {
    throw new Error('The search index failed to load — reload the page to retry.');
  }
  const embedding = await fetchEmbedding(userQuery);
  const pool = scanCandidates(embedding);
  const ranked = await rescore(embedding, pool);
  return collapseDuplicates(ranked);
}

// ----- Result rendering -----------------------------------------------------

// Strip only the pg-array wrapper braces at the ends; interior braces are
// legitimate content. (All rendering uses textContent, so nothing here is
// needed for safety — this is purely wrapper cleanup.)
// Parse a pg-style text array ({"a","b, c","d \"quoted\""}) into elements.
// Quote-aware: commas inside quoted elements do not split, and backslash
// escapes (\" \\) decode to the character they escape instead of rendering
// literally. Global character stripping corrupted real metadata (john_smith@…
// became johnsmith@…, "$600K" became "600K"), so nothing content-bearing is
// removed; tabs become spaces for display.
function parsePgTextArray(s) {
  if (s == null) return [];
  const inner = String(s).trim().replace(/^\{/, '').replace(/\}$/, '');
  if (!inner) return [];
  const parts = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < inner.length; i++) {
    const ch = inner[i];
    if (ch === '\\' && i + 1 < inner.length) {
      cur += inner[i + 1];
      i++;
    } else if (ch === '"') {
      inQuotes = !inQuotes;
    } else if (ch === ',' && !inQuotes) {
      parts.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  parts.push(cur);
  return parts.map((p) => p.replaceAll('\t', ' ').trim()).filter(Boolean);
}

function isEpa(uid) {
  return String(uid || '').startsWith('epa_');
}

function pageImageUrl(directory, stem) {
  return `${S3_PREFIX}/${encodeURIComponent(directory)}/${encodeURIComponent(stem)}.png`;
}

// Archive.org BookReader leaf index. Verified empirically against both
// collections (MSP011_0301 = leaf n301; EPA ..._1134 = leaf n1134): the
// image stem number IS the 0-based leaf index — no offset.
function archivePageIndex(stem) {
  const match = String(stem || '').match(/_(\d+)$/);
  return match ? Number(match[1]) : null;
}

function sourcePdfPageNumber(stem) {
  const match = String(stem || '').match(/_(\d+)$/);
  return match ? Number(match[1]) + 1 : null;
}

function archivePdfDownloadLabel(repo, pdfPage) {
  const sizeMb = ARCHIVE_PDF_SIZE_MB.get(repo);
  const pageText = pdfPage === null
    ? ''
    : ` and go to page ${pdfPage.toLocaleString('en-US')}`;
  if (sizeMb === undefined) {
    return `Download the full source PDF on Archive.org${pageText}`;
  }
  if (sizeMb >= 100) {
    return `Archive.org has no page-level preview. This file is large (${sizeMb} MB); download the full PDF${pageText}`;
  }
  return `Archive.org has no page-level preview; open the full PDF (${sizeMb} MB)${pageText}`;
}

function archiveTargetForPage(doc, stem) {
  const pageIndex = archivePageIndex(stem);
  const pdfPage = sourcePdfPageNumber(stem);
  if (isEpa(doc.uid) && pageIndex !== null) {
    return {
      href: `https://archive.org/details/epa-flint-documents/page/n${pageIndex}/mode/2up`,
      label: pdfPage === null
        ? 'View this source page on Archive.org'
        : `View source PDF page ${pdfPage} on Archive.org`,
    };
  }

  const match = String(doc.directory || '').match(/^(.+)_jp2$/);
  if (!match) return null;
  const repo = match[1];
  if (VALID_ARCHIVE.has(repo) && pageIndex !== null) {
    return {
      href: `https://archive.org/details/snyder_flint_emails/${repo}/page/n${pageIndex}/mode/2up`,
      label: pdfPage === null
        ? 'View this source page on Archive.org'
        : `View source PDF page ${pdfPage} on Archive.org`,
    };
  }
  return {
    href: `https://archive.org/download/snyder_flint_emails/${repo}.pdf`,
    label: archivePdfDownloadLabel(repo, pdfPage),
  };
}

// Shareable deep link for one result: row addresses the meta tier directly,
// uid guards against links outliving the index build they were made from.
function permalinkFor(row, uid, page) {
  const params = new URLSearchParams({ doc: String(row), uid: String(uid || '') });
  if (page) params.set('p', String(page));
  // Local dev only: keep the artifact override so copied links stay usable
  // against the local artifact server. Production links never carry it.
  if (ARTIFACT_BASE !== DEFAULT_ARTIFACT_BASE) params.set('artifacts', ARTIFACT_BASE);
  return `${location.origin}${location.pathname}?${params}`;
}

function renderResult(doc, extraCopies, row, initialPage) {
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
  let permalink = null;
  if (row !== undefined) {
    permalink = document.createElement('a');
    permalink.className = 'permalink';
    permalink.href = permalinkFor(row, doc.uid);
    permalink.textContent = 'Link to this result';
    badge.appendChild(permalink);
  }
  el.appendChild(badge);

  // metadata block
  for (const key of METADATA_KEYS) {
    const dbKey = key === 'Date' ? 'Sent' : key;
    const parts = parsePgTextArray(doc[dbKey]);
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
  sum.textContent = 'See the Parsed Text (matched email only)';
  det.appendChild(sum);
  const pre = document.createElement('pre');
  pre.textContent = doc.content || '';
  // Long bodies overflow-scroll; make the scroll container keyboard-reachable.
  pre.tabIndex = 0;
  pre.setAttribute('role', 'region');
  pre.setAttribute('aria-label', 'Parsed email text');
  det.appendChild(pre);
  el.appendChild(det);

  // images
  const stems = parsePgTextArray(doc.image_lookup);
  if (!stems.length) return el;

  const imagePaths = stems.map((stem) => pageImageUrl(doc.directory, stem));
  const labels = stems.map((stem) => `${stem}.png`);
  const captions = stems.map((stem, i) => {
    const pdfPage = sourcePdfPageNumber(stem);
    return pdfPage === null ? labels[i] : `${labels[i]} — source PDF page ${pdfPage}`;
  });
  // Alt text describes role and provenance; the filename stays in the visible
  // caption for citation, and the full text is under "See the Parsed Text".
  const altTexts = stems.map((stem) => {
    const pdfPage = sourcePdfPageNumber(stem);
    return `Scanned page image of this email${pdfPage === null ? '' : ` (source PDF page ${pdfPage})`}; text available under “See the Parsed Text”`;
  });
  const tabsContainer = document.createElement('div');
  tabsContainer.className = 'image-tabs';

  // With multiple pages, the image set covers the email's whole scanned
  // thread while the parsed text above is the matched email alone — say so.
  if (imagePaths.length > 1) {
    const note = document.createElement('p');
    note.className = 'tabs-note';
    note.textContent = `Scanned pages for this email's full thread (${imagePaths.length} pages):`;
    tabsContainer.appendChild(note);
  }

  if (imagePaths.length > 1) {
    const tabButtons = document.createElement('div');
    tabButtons.className = 'tab-buttons';
    const figure = document.createElement('figure');
    const frame = document.createElement('div');
    frame.className = 'image-frame';
    const img = document.createElement('img');
    const caption = document.createElement('figcaption');
    frame.appendChild(img);
    figure.appendChild(frame);
    figure.appendChild(caption);

    let current = 0;
    const selectImage = (i) => {
      current = i;
      tabButtons.querySelectorAll('button').forEach((b, j) => {
        b.setAttribute('aria-pressed', j === i ? 'true' : 'false');
      });
      img.src = imagePaths[i];
      img.alt = altTexts[i];
      caption.textContent = `${captions[i]} (page ${i + 1} of ${imagePaths.length} in this thread)`;
      prev.disabled = i === 0;
      next.disabled = i === imagePaths.length - 1;
      if (permalink) permalink.href = permalinkFor(row, doc.uid, i || undefined);
      const archiveAnchor = el.querySelector('.archive-link a');
      const archiveTarget = archiveTargetForPage(doc, stems[i]);
      if (archiveAnchor && archiveTarget) {
        archiveAnchor.href = archiveTarget.href;
        archiveAnchor.textContent = archiveTarget.label;
        archiveAnchor.setAttribute('aria-label', `${archiveTarget.label} (opens in new tab)`);
      }
    };

    imagePaths.forEach((path, i) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = labels[i];
      // aria-pressed is the valid state attribute on a plain button
      // (aria-selected requires role=tab and a full tablist pattern).
      btn.setAttribute('aria-pressed', i === 0 ? 'true' : 'false');
      btn.addEventListener('click', () => selectImage(i));
      tabButtons.appendChild(btn);
    });

    // Edge navigation: click zones over the left/right of the scan step
    // through the thread's pages; the pill highlight follows.
    const makeEdge = (side, delta, text) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = `edge-nav edge-${side}`;
      b.setAttribute('aria-label', text);
      const chev = document.createElement('span');
      chev.setAttribute('aria-hidden', 'true');
      chev.textContent = side === 'prev' ? '‹' : '›';
      b.appendChild(chev);
      b.addEventListener('click', () => {
        const i = current + delta;
        if (i >= 0 && i < imagePaths.length) selectImage(i);
      });
      return b;
    };
    const prev = makeEdge('prev', -1, 'Previous page in thread');
    const next = makeEdge('next', 1, 'Next page in thread');
    frame.appendChild(prev);
    frame.appendChild(next);

    img.loading = 'lazy';
    tabsContainer.appendChild(tabButtons);
    tabsContainer.appendChild(figure);
    const startPage = Number.isInteger(initialPage)
      ? Math.max(0, Math.min(imagePaths.length - 1, initialPage))
      : 0;
    selectImage(startPage);
  } else {
    const figure = document.createElement('figure');
    const img = document.createElement('img');
    img.src = imagePaths[0];
    img.alt = altTexts[0];
    img.loading = 'lazy';
    const caption = document.createElement('figcaption');
    caption.textContent = captions[0];
    figure.appendChild(img);
    figure.appendChild(caption);
    tabsContainer.appendChild(figure);
  }
  el.appendChild(tabsContainer);

  // Archive.org exposes page-level BookReader links for EPA and selected
  // Michigan collections. Other Michigan source PDFs are download-only.
  const archiveTarget = archiveTargetForPage(doc, stems[0]);
  if (archiveTarget) {
    const link = document.createElement('p');
    link.className = 'archive-link';
    const a = document.createElement('a');
    a.href = archiveTarget.href;
    a.target = '_blank';
    a.rel = 'noopener';
    a.textContent = archiveTarget.label;
    a.setAttribute('aria-label', `${archiveTarget.label} (opens in new tab)`);
    link.appendChild(a);
    el.appendChild(link);
  }

  return el;
}

// ----- UI wiring ------------------------------------------------------------

const elements = {
  form: document.getElementById('search-form'),
  query: document.getElementById('query'),
  submit: document.querySelector('#search-form button[type="submit"]'),
  indexGate: document.getElementById('index-gate'),
  startSearch: document.getElementById('start-search'),
  numResults: document.getElementById('num-results'),
  status: document.getElementById('status'),
  results: document.getElementById('results'),
};
const suggestionButtons = [...document.querySelectorAll('.suggestions button')];

function setSearchEnabled(enabled) {
  elements.submit.disabled = !enabled;
  suggestionButtons.forEach((button) => { button.disabled = !enabled; });
}

function setStatus(text, level) {
  elements.status.textContent = text || '';
  if (level) {
    elements.status.setAttribute('data-level', level);
  } else {
    elements.status.removeAttribute('data-level');
  }
}

// Generation token: a newer search invalidates every DOM write of the ones
// before it, so rapid re-submits can't interleave two result sets.
let searchGeneration = 0;

async function runSearch() {
  const q = elements.query.value.trim();
  const generation = ++searchGeneration;
  // Clearing the container can destroy the focused node; recover focus first.
  if (elements.results.contains(document.activeElement)) {
    elements.query.focus();
  }
  elements.results.innerHTML = '';
  if (!q) return;
  if (q.length > MAX_QUERY_LEN) {
    // The input's maxlength normally prevents this; guard the Worker call
    // anyway so an oversized query never burns a rate-limit token on a 400.
    setStatus(`Query is too long (${q.length} characters; the limit is ${MAX_QUERY_LEN}).`, 'warning');
    return;
  }
  const parsed = Math.floor(Number(elements.numResults.value));
  const n = Number.isFinite(parsed) && parsed >= 1 ? Math.min(100, parsed) : 10;
  setStatus(`Searching for “${q}”…`, 'info');
  try {
    const ranked = (await search(q)).slice(0, n);
    if (generation !== searchGeneration) return;
    if (!ranked.length) {
      setStatus('No results.', 'info');
      return;
    }
    const docs = await Promise.all(ranked.map((item) => fetchMeta(item.row)));
    if (generation !== searchGeneration) return;
    setStatus(`${ranked.length} result${ranked.length === 1 ? '' : 's'}.`, null);
    const frag = document.createDocumentFragment();
    docs.forEach((doc, i) => frag.appendChild(renderResult(doc, ranked[i].extraCopies, ranked[i].row)));
    elements.results.appendChild(frag);
  } catch (e) {
    console.error(e);
    if (generation !== searchGeneration) return;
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

suggestionButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    elements.query.value = btn.dataset.q;
    runSearch();
  });
});

// Keep query actions disabled until the one-time index download completes so
// a slow first visit cannot look like a search has hung. Desktop visitors keep
// the automatic bootstrap; mobile, Save-Data, and slow-connection visitors
// explicitly opt into the ~25 MB full-corpus download.
setSearchEnabled(false);

const START_SEARCH_LABEL = 'Start full search (~25 MB)';

function setStartButtonLoading(loading) {
  elements.startSearch.disabled = loading;
  elements.startSearch.textContent = loading ? 'Downloading index…' : START_SEARCH_LABEL;
  elements.startSearch.classList.toggle('is-loading', loading);
  if (loading) {
    elements.startSearch.setAttribute('aria-busy', 'true');
  } else {
    elements.startSearch.removeAttribute('aria-busy');
  }
}

function startIndex(fromCache = false) {
  if (indexReady) return indexReady;
  setStartButtonLoading(true);
  indexReady = initIndex(fromCache)
    .then(() => {
      setSearchEnabled(true);
      setStartButtonLoading(false);
      elements.indexGate.hidden = true;
      elements.form.hidden = false;
    })
    .catch((e) => {
      console.error(e);
      indexReady = null;
      setStartButtonLoading(false);
      elements.indexGate.hidden = false;
      elements.form.hidden = true;
      setStatus(`Failed to initialize search engine: ${e.message}`, 'error');
      throw e;
    });
  return indexReady;
}

elements.startSearch.addEventListener('click', () => {
  startIndex()
    .then(() => elements.query.focus())
    .catch(() => { /* initIndex already reported the error */ });
});

const connection = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
const effectiveType = String(connection?.effectiveType || '');
const hasSavedResult = new URLSearchParams(location.search).has('doc');
const shouldAskBeforeDownload = !hasSavedResult && (
  window.matchMedia('(max-width: 720px)').matches
  || connection?.saveData === true
  || effectiveType === 'slow-2g'
  || effectiveType === '2g'
  || effectiveType === '3g'
);

async function initializeSearch() {
  await removeOutdatedIndexCaches();

  if (!shouldAskBeforeDownload) {
    elements.form.hidden = false;
    await startIndex();
    return;
  }

  if (await cachedIndexAvailable()) {
    await startIndex(true);
    return;
  }

  elements.indexGate.hidden = false;
  elements.form.hidden = true;
  setStatus('The full search is ready to download when you choose.', 'info');
}

initializeSearch().catch(() => { /* initIndex already reported the error */ });

// Deep link: ?doc=<row>[&uid=…][&p=N] re-renders one saved result straight
// from the meta tier — no query, no embed call. uid mismatch means the link
// came from a different index build; fail with an explanation, not silence.
async function showDeepLink() {
  const params = new URLSearchParams(location.search);
  if (!params.has('doc')) return;
  const generation = searchGeneration;
  try {
    await startIndex();
    if (!index || generation !== searchGeneration) return;
    const row = Number(params.get('doc'));
    if (!Number.isInteger(row) || row < 0 || row >= index.rows) {
      throw new Error('the link points outside the current search index.');
    }
    const doc = await fetchMeta(row);
    if (generation !== searchGeneration) return;
    const expectedUid = params.get('uid');
    if (expectedUid && doc.uid !== expectedUid) {
      throw new Error('the link was made with an older version of the search index and no longer matches.');
    }
    const page = Number(params.get('p'));
    setStatus('Showing a saved result. Use the search box to explore more.', 'info');
    elements.results.innerHTML = '';
    elements.results.appendChild(
      renderResult(doc, 0, row, Number.isInteger(page) ? page : undefined),
    );
  } catch (e) {
    console.error(e);
    if (generation === searchGeneration) {
      setStatus(`Could not open the saved result: ${e.message}`, 'error');
    }
  }
}
showDeepLink();
