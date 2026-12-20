// Flint FOIA Search v3.5 — static-page front end.
//
// Architecture: no search database. The page cold-loads a packed 2-bit (uint2)
// learned-scalar-quantization scan tier (~23.5 MB Brotli over the wire, ~30.9 MB
// decoded) covering all 120,615 parsed emails (118,125 State of Michigan +
// 2,490 EPA Region 5), plus a per-dim codebook and duplicate-group table
// (~23.6 MB total wire; metadata offsets are fetched on demand via /batch-meta).
//
// For each query:
//   1. Embed query via Cloudflare Worker (IP rate limit) -> Hugging Face
//      Inference API (BAAI/bge-large-en-v1.5), cached per session.
//   2. Scan the 120,615-email uint2 tier locally (~0.02–0.1 s), optionally
//      scoped to State of Michigan or EPA Region 5 before top-K selection.
//   3. Batch-fetch float32 vectors for the top-120 pool (<=3 Worker calls) to
//      compute exact cosine scores, collapse EPA near-duplicates, and
//      batch-fetch metadata + S3 page scans for just the displayed results.
//
// Direct record permalinks (?uid=…) bypass the index download and embed API
// entirely: they load ~1–3 KB via GET /doc/<uid> (or 3-range client fallback
// on uid_hash_index.bin -> meta_offsets.u64 -> meta.jsonl).

const WORKER_URL = 'https://flint-embed.flint-search.workers.dev/embed';

// Production versioned artifact host (Cloudflare Worker + R2).
// Local dev override (?artifacts=http://localhost:8123) is strictly localhost-gated
// so crafted public links cannot spoof FOIA content under this domain.
const DEFAULT_ARTIFACT_BASE = 'https://flint-artifacts.flint-search.workers.dev/v3.5-120615';
const LEGACY_ARTIFACT_BASE = 'https://flint-artifacts.flint-search.workers.dev';
const LEGACY_V34_ROWS = 327670;
const DEFAULT_BUILD_ID = 'v3.5-120615';
const DEFAULT_TOTAL_ROWS = 120615;
const DEFAULT_MI_ROWS = 118125;
const DEFAULT_EPA_ROWS = 2490;

const IS_LOCALHOST = ['localhost', '127.0.0.1'].includes(location.hostname);
const initialParams = new URLSearchParams(location.search);
const rawArtifactsParam = initialParams.get('artifacts');
const ARTIFACT_BASE = (IS_LOCALHOST && rawArtifactsParam)
  ? rawArtifactsParam.replace(/\/+$/, '')
  : DEFAULT_ARTIFACT_BASE;

const QUERY_PROMPT = 'Represent this sentence for searching relevant passages: ';
const DIM = 1024;
const GROUPS = DIM / 4;            // 256 groups of 4 dims
const ROW_BYTES = GROUPS;          // 256 B/email in the uint2 tier
const VEC_BYTES = DIM * 4;         // 4096 B/email in the float32 rescore tier
const DEFAULT_VEC_SHARD_ROWS = 65536;
const CANDIDATES = 120;            // 3 x 40 /batch-vectors calls; J@10 = 1.0000 on 30/30 queries
const MAX_DISPLAY_RESULTS = 100;   // #n= clamp and Show 10 more display cap
const CENTERS_BYTES = DIM * 4 * 4; // 16,384 B (1024 x 4 float32)
const MAX_QUERY_LEN = 1000;        // Worker MAX_QUERY_LEN = 1057 (57-char prompt + 1000-char query)
const DEFAULT_PAGE_SIZE = 10;
const WEAK_MATCH_THRESHOLD = 0.68;
const UID_PATTERN = /^[A-Za-z0-9._\- ]+$/;
const UID_MAX_LEN = 160;
const UID_HASH_HEADER_BYTES = 4097 * 4; // 16,388 B

const BASE_TITLE = 'Flint FOIA Response Search Engine';

// Cache Storage for the bootstrap artifacts; older flint-search-index-* caches
// are evicted automatically on startup.
const INDEX_CACHE_PREFIX = 'flint-search-index-';
const INDEX_CACHE_NAME = `${INDEX_CACHE_PREFIX}v3.5-120615-v1`;
const INDEX_BOOTSTRAP_FILES = [
  'uint2_codes.bin',
  'uint2_centers.f32',
  'dup_group.u32',
];

const BATCH_VECTORS_MAX = 40;
const BATCH_META_MAX = 20;
const IS_LE = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
const sharedLut = new Float32Array(GROUPS * 256);

const SESSION_CACHE_LIMIT = 25;
const SESSION_EMBED_STORAGE_PREFIX = 'flint-emb-v1:';
const SESSION_EMBED_INDEX_KEY = 'flint-emb-v1:__keys__';

// Archive.org PDFs that have a browseable BookReader page preview.
const VALID_ARCHIVE = new Set([
  'MSP004', 'MSP005', 'MSP008', 'MSP009', 'MSP011', 'MSP012',
  'Staff_1', 'Staff_10', 'Staff_11', 'Staff_12', 'Staff_13',
  'Staff_14', 'Staff_15', 'Staff_16', 'Staff_17',
]);

// Archive.org's displayed decimal-MB sizes (floor(bytes / 1,000,000)) for
// Michigan PDFs that do not have a BookReader page preview.
const ARCHIVE_PDF_SIZE_MB = new Map([
  ['deq025', 233], ['deq026', 255], ['deq027', 248], ['deq028', 142], ['deq24', 114],
  ['DHHS002', 286], ['DHHS1', 31],
  ['DTMB001', 115], ['DTMB002', 174], ['DTMB003', 214], ['DTMB004', 140], ['DTMB005', 210],
  ['DTMB006', 203], ['DTMB007', 319], ['DTMB008', 285], ['DTMB009', 401], ['DTMB010', 190],
  ['DTMB011', 416], ['DTMB012', 199], ['DTMB013', 212], ['DTMB014', 237], ['DTMB015', 275],
  ['DTMB016', 172], ['DTMB017', 175], ['DTMB018', 228], ['DTMB019', 185], ['DTMB020', 207],
  ['DTMB021', 231], ['DTMB022', 190], ['DTMB023', 209], ['DTMB024', 210], ['DTMB025', 205],
  ['DTMB026', 289], ['DTMB027', 437], ['DTMB028', 218], ['DTMB029', 367], ['DTMB030', 454],
  ['DTMB031', 573], ['DTMB032', 205], ['DTMB033', 212], ['DTMB034', 175],
  ['GOV004', 208], ['GOV005', 231], ['GOV1', 56],
  ['MSP001', 281], ['MSP002', 290], ['MSP003', 326], ['MSP006', 296], ['MSP007', 263], ['MSP010', 265],
  ['snyder-flint-emails-jan2016release', 32],
  ['Staff_18', 72], ['Staff_2', 384], ['Staff_3', 291], ['Staff_4', 491], ['Staff_5', 500],
  ['Staff_6', 443], ['Staff_7', 313], ['Staff_8', 433], ['Staff_9', 614],
  ['TED001', 22], ['TIA001', 69], ['Treasury1', 259],
]);

const S3_PREFIX = 'https://rjdgrlmrpwnzwmdwgizseanca.s3.us-east-2.amazonaws.com';
const METADATA_KEYS = ['From', 'Date', 'To', 'Cc', 'Attachment'];
const STOPWORDS = new Set([
  'about', 'after', 'again', 'being', 'could', 'doing', 'during', 'from', 'have',
  'into', 'more', 'most', 'only', 'other', 'over', 'some', 'such', 'than', 'that',
  'their', 'them', 'then', 'there', 'these', 'they', 'this', 'those', 'through',
  'under', 'very', 'what', 'when', 'where', 'which', 'while', 'with', 'would',
  'your', 'were', 'been', 'will', 'does', 'not', 'for', 'and', 'the',
]);

// ----- Runtime state --------------------------------------------------------

let buildInfo = {
  buildId: DEFAULT_BUILD_ID,
  rows: DEFAULT_TOTAL_ROWS,
  miRows: DEFAULT_MI_ROWS,
  epaRows: DEFAULT_EPA_ROWS,
  epaStartRow: DEFAULT_MI_ROWS,
  vecShardRows: DEFAULT_VEC_SHARD_ROWS,
  hasSuggestedEmbeddings: false,
};

let index = null;        // { rows, epaStartRow, vecShardRows, codes, codes32, centers, dupGroup }
let indexReady = null;
let supportsBatch = true;
let suggestedEmbeddingsPromise = null;
const preloadedScans = new Set();

// In-memory LRU-like session caches (capped at SESSION_CACHE_LIMIT) so
// Back/Forward and scope switches replay with zero extra HF calls.
const embeddingCache = new Map();  // query -> Float32Array
const searchCache = new Map();     // `${scope}::${query}` -> ranked[]

let activeSearch = null;           // { query, scope, ranked, shownCount, generation }
let pendingSearchQuery = null;     // non-null while a runSearch() is in flight
let pendingSharedSearch = null;    // { q, scope, limit, autoRun }
let searchGeneration = 0;
let navGeneration = 0;
let lastHandledNavKey = '';

// ----- DOM elements ---------------------------------------------------------

const elements = {
  skipLink: document.querySelector('.skip-link'),
  form: document.getElementById('search-form'),
  query: document.getElementById('query'),
  submit: document.querySelector('#search-form button[type="submit"]'),
  scopeRadios: [...document.querySelectorAll('input[name="scope"]')],
  scopeAllLabel: document.querySelector('label[for="scope-all"]'),
  scopeMiLabel: document.querySelector('label[for="scope-mi"]'),
  scopeEpaLabel: document.querySelector('label[for="scope-epa"]'),
  recordBanner: document.getElementById('record-banner'),
  recordBannerCopy: document.getElementById('record-banner-copy'),
  openFullSearch: document.getElementById('open-full-search'),
  indexGate: document.getElementById('index-gate'),
  indexGateTitle: document.getElementById('index-gate-title'),
  indexGateCopy: document.getElementById('index-gate-copy'),
  startSearch: document.getElementById('start-search'),
  sharedBanner: document.getElementById('shared-search-banner'),
  sharedBannerCopy: document.getElementById('shared-banner-copy'),
  runSharedSearch: document.getElementById('run-shared-search'),
  downloadProgress: document.getElementById('download-progress'),
  status: document.getElementById('status'),
  statusActions: document.getElementById('status-actions'),
  results: document.getElementById('results'),
  showMoreWrap: document.getElementById('show-more-wrap'),
  showMoreBtn: document.getElementById('show-more-btn'),
  buildId: document.getElementById('build-id'),
  lightbox: document.getElementById('scan-lightbox'),
  lightboxImg: document.getElementById('lightbox-img'),
  lightboxCaption: document.getElementById('lightbox-caption'),
  lightboxPrev: document.getElementById('lightbox-prev'),
  lightboxNext: document.getElementById('lightbox-next'),
  lightboxZoom: document.getElementById('lightbox-zoom'),
  lightboxRotate: document.getElementById('lightbox-rotate'),
  lightboxOpenRaw: document.getElementById('lightbox-open-raw'),
  lightboxClose: document.getElementById('lightbox-close'),
};
const suggestionButtons = [...document.querySelectorAll('.suggestions button')];

// ----- Helpers --------------------------------------------------------------

function artifactUrl(name) {
  return `${ARTIFACT_BASE}/${name}`;
}

function lruSet(map, key, value, maxSize = SESSION_CACHE_LIMIT) {
  if (map.has(key)) map.delete(key);
  map.set(key, value);
  while (map.size > maxSize) {
    const oldest = map.keys().next().value;
    map.delete(oldest);
  }
}

function updateBuildIdDisplay(id) {
  if (!id) return;
  buildInfo.buildId = String(id);
  if (elements.buildId) elements.buildId.textContent = buildInfo.buildId;
}

function updateScopeLabels() {
  if (elements.scopeAllLabel) {
    elements.scopeAllLabel.textContent = `All (${buildInfo.rows.toLocaleString('en-US')})`;
  }
  if (elements.scopeMiLabel) {
    elements.scopeMiLabel.textContent = `State of Michigan (${buildInfo.miRows.toLocaleString('en-US')})`;
  }
  if (elements.scopeEpaLabel) {
    elements.scopeEpaLabel.textContent = `EPA Region 5 (${buildInfo.epaRows.toLocaleString('en-US')})`;
  }
}

function getSelectedScope() {
  const checked = elements.scopeRadios.find((r) => r.checked);
  return checked ? checked.value : 'all';
}

function setSelectedScope(scope) {
  const target = (scope === 'mi' || scope === 'epa') ? scope : 'all';
  elements.scopeRadios.forEach((r) => { r.checked = (r.value === target); });
}

function scopeDisplayName(scope) {
  if (scope === 'mi') return 'State of Michigan';
  if (scope === 'epa') return 'EPA Region 5';
  return 'all collections';
}

function scopeRowCount(scope) {
  const rows = index ? index.rows : buildInfo.rows;
  const epaStart = index ? index.epaStartRow : buildInfo.epaStartRow;
  if (scope === 'mi') return epaStart;
  if (scope === 'epa') return Math.max(0, rows - epaStart);
  return rows;
}

function setDocumentTitle(prefix) {
  document.title = prefix ? `${prefix} — Flint FOIA Search` : BASE_TITLE;
}

function syncSkipLinkTarget() {
  if (!elements.skipLink) return;
  if (elements.form && !elements.form.hidden) {
    elements.skipLink.setAttribute('href', '#query');
    elements.skipLink.textContent = 'Skip to search';
  } else if (elements.indexGate && !elements.indexGate.hidden) {
    elements.skipLink.setAttribute('href', '#index-gate');
    elements.skipLink.textContent = 'Skip to start search';
  } else if (elements.recordBanner && !elements.recordBanner.hidden) {
    elements.skipLink.setAttribute('href', '#results');
    elements.skipLink.textContent = 'Skip to record';
  } else {
    elements.skipLink.setAttribute('href', '#query');
    elements.skipLink.textContent = 'Skip to search';
  }
}

function setSearchEnabled(enabled) {
  if (elements.submit) elements.submit.disabled = !enabled;
  suggestionButtons.forEach((button) => { button.disabled = !enabled; });
  elements.scopeRadios.forEach((radio) => { radio.disabled = !enabled; });
  if (elements.runSharedSearch) {
    elements.runSharedSearch.disabled = !enabled;
  }
}

function clearStatusActions() {
  if (!elements.statusActions) return;
  elements.statusActions.innerHTML = '';
  elements.statusActions.hidden = true;
}

function setStatus(text, level, actions = []) {
  if (elements.status) {
    elements.status.textContent = text || '';
    if (level) {
      elements.status.setAttribute('data-level', level);
    } else {
      elements.status.removeAttribute('data-level');
    }
  }
  clearStatusActions();
  if (actions.length && elements.statusActions) {
    for (const action of actions) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = action.primary ? 'btn-primary' : 'btn-secondary';
      btn.textContent = action.label;
      if (action.title) btn.title = action.title;
      btn.addEventListener('click', () => action.onClick(btn));
      elements.statusActions.appendChild(btn);
    }
    elements.statusActions.hidden = false;
  }
}

async function copyTextWithFeedback(text, button, doneLabel = 'Copied') {
  const original = button.dataset.origLabel || button.textContent;
  button.dataset.origLabel = original;
  let ok = false;
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      ok = true;
    } catch { /* fall back below */ }
  }
  if (!ok) {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.left = '-9999px';
      document.body.appendChild(ta);
      ta.select();
      ok = document.execCommand('copy');
      ta.remove();
    } catch { /* ignore */ }
  }
  if (!ok) {
    window.prompt('Copy this text:', text);
    return;
  }
  button.textContent = doneLabel;
  clearTimeout(Number(button.dataset.resetTimer || 0));
  const timer = setTimeout(() => {
    button.textContent = button.dataset.origLabel || original;
  }, 2000);
  button.dataset.resetTimer = String(timer);
}

function devQuerySuffix() {
  if (!IS_LOCALHOST) return '';
  const p = new URLSearchParams();
  if (ARTIFACT_BASE !== DEFAULT_ARTIFACT_BASE) p.set('artifacts', ARTIFACT_BASE);
  const devq = new URLSearchParams(location.search).get('devq');
  if (devq !== null) p.set('devq', devq);
  const qs = p.toString();
  return qs ? `?${qs}` : '';
}

function currentNavKey() {
  return `${location.pathname}${location.search}${location.hash}`;
}

function cleanHomeUrl() {
  return `${location.pathname}${devQuerySuffix()}`;
}

// Canonical record permalink: ?uid=<uid>[&scan=<stem>] (no row index).
function permalinkFor(uid, scanStem) {
  const params = new URLSearchParams({ uid: String(uid || '') });
  if (scanStem) params.set('scan', String(scanStem));
  if (IS_LOCALHOST && ARTIFACT_BASE !== DEFAULT_ARTIFACT_BASE) {
    params.set('artifacts', ARTIFACT_BASE);
  }
  return `${location.origin}${location.pathname}?${params.toString()}`;
}

function relativeRecordUrl(uid, scanStem) {
  const params = new URLSearchParams({ uid: String(uid || '') });
  if (scanStem) params.set('scan', String(scanStem));
  if (IS_LOCALHOST && ARTIFACT_BASE !== DEFAULT_ARTIFACT_BASE) {
    params.set('artifacts', ARTIFACT_BASE);
  }
  return `${location.pathname}?${params.toString()}`;
}

// Query share link using #q=... fragment (never sent to server logs or Referer).
function queryShareUrl(query, scope, limit, autoRun) {
  const params = new URLSearchParams();
  params.set('q', query);
  if (limit && limit !== DEFAULT_PAGE_SIZE) params.set('n', String(limit));
  if (scope === 'mi' || scope === 'epa') params.set('scope', scope);
  if (autoRun) params.set('run', '1');
  return `${location.origin}${location.pathname}${devQuerySuffix()}#${params.toString()}`;
}

function parseHashQuery(hashStr) {
  const raw = String(hashStr || '').replace(/^#/, '');
  if (!raw || !raw.includes('=')) return null;
  const params = new URLSearchParams(raw);
  if (!params.has('q')) return null;
  const q = (params.get('q') || '').trim();
  if (!q) return null;
  const nRaw = Number(params.get('n'));
  const limit = Number.isFinite(nRaw) && nRaw >= 1
    ? Math.min(MAX_DISPLAY_RESULTS, Math.floor(nRaw))
    : DEFAULT_PAGE_SIZE;
  const scopeRaw = params.get('scope');
  const scope = (scopeRaw === 'mi' || scopeRaw === 'epa') ? scopeRaw : 'all';
  const autoRun = params.get('run') === '1';
  return { q, scope, limit, autoRun };
}

function friendlyErrorMessage(err) {
  if (err instanceof RateLimitError) return err.message;
  const msg = String(err?.message || err || 'Unknown error');
  if (/\b(502|503|504)\b/.test(msg)) {
    return 'The embedding service is temporarily busy or waking up. Please try again in a few seconds.';
  }
  if (err instanceof TypeError || /Failed to fetch|NetworkError|Load failed/i.test(msg)) {
    return 'Could not reach the search service. Check your connection and try again.';
  }
  return msg;
}

// ----- Strict HTTP 206 Range fetch ------------------------------------------

async function fetchRangeFromBase(base, name, start, length) {
  if (!Number.isSafeInteger(start) || start < 0 || !Number.isSafeInteger(length) || length <= 0) {
    throw new Error(`Invalid range request for ${name}: start=${start}, length=${length}`);
  }
  const end = start + length - 1;
  const res = await fetch(`${base}/${name}`, {
    headers: { Range: `bytes=${start}-${end}` },
  });
  if (res.status !== 206) {
    if (res.body?.cancel) res.body.cancel().catch(() => {});
    throw new Error(`Range fetch of ${name} failed: expected HTTP 206, got HTTP ${res.status}`);
  }
  const buf = await res.arrayBuffer();
  if (buf.byteLength !== length) {
    throw new Error(`Range fetch of ${name} returned ${buf.byteLength} bytes, expected ${length}`);
  }
  return buf;
}

async function fetchRange(name, start, length) {
  return fetchRangeFromBase(ARTIFACT_BASE, name, start, length);
}

// Recover a legacy v3.4 bare ?doc=N link by resolving row N ONLY against the
// retained unversioned v3.4 root artifacts to obtain its uid, never against
// v3.5 row space (where row IDs shifted).
async function resolveLegacyRowToUid(row) {
  if (ARTIFACT_BASE !== DEFAULT_ARTIFACT_BASE) return null;
  if (!Number.isInteger(row) || row < 0 || row >= LEGACY_V34_ROWS) return null;
  try {
    const offBuf = await fetchRangeFromBase(LEGACY_ARTIFACT_BASE, 'meta_offsets.u64', row * 8, 16);
    const dv = new DataView(offBuf);
    const start = Number(dv.getBigUint64(0, true));
    const end = Number(dv.getBigUint64(8, true));
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || end <= start) return null;
    const buf = await fetchRangeFromBase(LEGACY_ARTIFACT_BASE, 'meta.jsonl', start, end - start);
    const legacyDoc = JSON.parse(new TextDecoder().decode(buf));
    const uid = typeof legacyDoc?.uid === 'string' ? legacyDoc.uid.trim() : '';
    if (!uid || uid.length > UID_MAX_LEN || !UID_PATTERN.test(uid)) return null;
    return uid;
  } catch {
    return null;
  }
}

// ----- Lightweight record lookup (zero index download, zero embed call) -----

async function fetchMetaDirect(row) {
  if (!Number.isInteger(row) || row < 0) {
    throw new Error('Invalid record row index.');
  }
  let start;
  let end;
  const offBuf = await fetchRange('meta_offsets.u64', row * 8, 16);
  const dv = new DataView(offBuf);
  start = Number(dv.getBigUint64(0, true));
  end = Number(dv.getBigUint64(8, true));
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || end <= start) {
    throw new Error('Record metadata offset is out of range.');
  }
  const buf = await fetchRange('meta.jsonl', start, end - start);
  return JSON.parse(new TextDecoder().decode(buf));
}

async function fetchDocByUidRange(uid) {
  if (!crypto?.subtle) {
    throw new Error('This browser context does not support SHA-256 record lookups.');
  }
  const uidBytes = new TextEncoder().encode(uid);
  const hashBuf = await crypto.subtle.digest('SHA-256', uidBytes);
  const digest = new Uint8Array(hashBuf);
  const bucket = (digest[0] << 4) | (digest[1] >> 4);
  const targetH64 = new DataView(hashBuf).getBigUint64(0, true);

  // Range 1: 8-byte bucket [startIdx, endIdx] in uid_hash_index.bin header.
  const bucketBuf = await fetchRange('uid_hash_index.bin', bucket * 4, 8);
  const bucketDv = new DataView(bucketBuf);
  const startIdx = bucketDv.getUint32(0, true);
  const endIdx = bucketDv.getUint32(4, true);
  if (endIdx <= startIdx) return null;

  // Range 2: bucket entries (12 bytes each: <u64 h64_le, <u32 row_le).
  const count = endIdx - startIdx;
  const entriesBuf = await fetchRange(
    'uid_hash_index.bin',
    UID_HASH_HEADER_BYTES + startIdx * 12,
    count * 12,
  );
  const entriesDv = new DataView(entriesBuf);

  // Entries are sorted ascending by h64; binary-search first occurrence then scan ties.
  let lo = 0;
  let hi = count - 1;
  let first = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const midH64 = entriesDv.getBigUint64(mid * 12, true);
    if (midH64 === targetH64) {
      first = mid;
      hi = mid - 1;
    } else if (midH64 < targetH64) {
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  if (first === -1) return null;

  for (let i = first; i < count; i++) {
    if (entriesDv.getBigUint64(i * 12, true) !== targetH64) break;
    const row = entriesDv.getUint32(i * 12 + 8, true);
    const doc = await fetchMetaDirect(row);
    if (doc && doc.uid === uid) {
      return { doc, row };
    }
  }
  return null;
}

async function fetchDocByUid(uid) {
  if (typeof uid !== 'string' || !uid.length || uid.length > UID_MAX_LEN || !UID_PATTERN.test(uid)) {
    throw new Error('The record identifier in this link is invalid.');
  }

  // Prefer the 1-RTT Worker route GET /doc/<uid>.
  try {
    const res = await fetch(`${ARTIFACT_BASE}/doc/${encodeURIComponent(uid)}`);
    const buildHeader = res.headers.get('X-Flint-Build');
    if (buildHeader) updateBuildIdDisplay(buildHeader);

    if (res.ok) {
      const doc = await res.json();
      if (!doc || doc.uid !== uid) {
        throw new Error('Record response did not match the requested identifier.');
      }
      const rowHeader = res.headers.get('X-Flint-Row');
      const parsedRow = rowHeader !== null ? Number(rowHeader) : undefined;
      return { doc, row: Number.isInteger(parsedRow) ? parsedRow : undefined };
    }

    if (res.status === 404) {
      // Distinguish a real Worker 404 JSON { error: "not_found" } from a
      // localhost static file server that has no /doc/ route.
      const ct = res.headers.get('content-type') || '';
      if (ct.includes('application/json')) {
        try {
          const errJson = await res.json();
          if (errJson && errJson.error === 'not_found') return null;
        } catch { /* fall through to client range lookup */ }
      }
    }
  } catch (e) {
    // Only fall back to 3-range client lookup when /doc/ is unavailable
    // (e.g. localhost static artifact server); rethrow validation errors.
    if (e.message?.includes('did not match')) throw e;
  }

  return fetchDocByUidRange(uid);
}

// ----- Artifact bootstrap (with streaming progress & byte-length checks) ----

class CacheMissError extends Error {
  constructor(name) {
    super(`Saved search index artifact unavailable: ${name}`);
    this.name = 'CacheMissError';
  }
}

async function fetchBufferWithCache(name, { expectedBytes = null, onProgress = null, cacheOnly = false } = {}) {
  const url = artifactUrl(name);
  let cache = null;

  if ('caches' in window && INDEX_BOOTSTRAP_FILES.includes(name)) {
    try {
      cache = await caches.open(INDEX_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        const cachedBuf = await cached.arrayBuffer();
        if (expectedBytes === null || cachedBuf.byteLength === expectedBytes) {
          return cachedBuf;
        }
        // Evict corrupted or mismatched cached artifact before continuing
        await cache.delete(url);
      }
    } catch (e) {
      console.warn(`Could not read ${name} from browser cache.`, e);
      if (cache) {
        try { await cache.delete(url); } catch { /* ignore */ }
      }
    }
  }

  if (cacheOnly) {
    throw new CacheMissError(name);
  }

  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${name}: HTTP ${res.status}`);

  let buffer;
  if (onProgress && res.body?.getReader) {
    const reader = res.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      onProgress(received, res);
    }
    const combined = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      combined.set(chunk, offset);
      offset += chunk.byteLength;
    }
    buffer = combined.buffer;
  } else {
    buffer = await res.arrayBuffer();
  }

  if (expectedBytes !== null && buffer.byteLength !== expectedBytes) {
    throw new Error(`${name} size mismatch: received ${buffer.byteLength} bytes, expected ${expectedBytes}`);
  }

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(buffer.slice(0), {
          status: 200,
          headers: { 'Content-Type': 'application/octet-stream' },
        }),
      );
    } catch (e) {
      console.warn(`Could not save ${name} in browser cache.`, e);
    }
  }

  return buffer;
}

function expectedBootstrapBytes(name, rows = buildInfo.rows) {
  if (name === 'uint2_codes.bin') return rows * ROW_BYTES;
  if (name === 'uint2_centers.f32') return CENTERS_BYTES;
  if (name === 'dup_group.u32') return rows * 4;
  return null;
}

async function cachedIndexAvailable() {
  if (!('caches' in window)) return false;
  try {
    const cache = await caches.open(INDEX_CACHE_NAME);
    let allValid = true;
    await Promise.all(
      INDEX_BOOTSTRAP_FILES.map(async (name) => {
        const url = artifactUrl(name);
        const match = await cache.match(url);
        if (!match) {
          allValid = false;
          return;
        }
        const expected = expectedBootstrapBytes(name);
        try {
          const buf = await match.arrayBuffer();
          if (expected !== null && buf.byteLength !== expected) {
            await cache.delete(url);
            allValid = false;
          }
        } catch {
          await cache.delete(url);
          allValid = false;
        }
      }),
    );
    return allValid;
  } catch (e) {
    console.warn('Could not inspect saved search index.', e);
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
    console.warn('Could not remove outdated saved search index.', e);
  }
}

async function initIndex(opts = {}) {
  const fromCache = typeof opts === 'boolean' ? opts : Boolean(opts.fromCache);
  const cacheOnly = typeof opts === 'object' && opts !== null ? Boolean(opts.cacheOnly) : false;

  setStatus(
    fromCache
      ? 'Loading the saved search index…'
      : 'Downloading search index (~24 MB, one-time)…',
    'info',
  );

  const manifestRes = await fetch(artifactUrl('manifest.json'));
  if (!manifestRes.ok) {
    throw new Error(`Failed to fetch manifest: HTTP ${manifestRes.status}`);
  }
  const manifest = await manifestRes.json();

  const rows = Number(manifest.rows) || DEFAULT_TOTAL_ROWS;
  const miRows = Number(manifest.mi_rows ?? manifest.epa_start_row ?? DEFAULT_MI_ROWS);
  const epaStartRow = Number(manifest.epa_start_row ?? miRows);
  const epaRows = Number(manifest.epa_rows ?? Math.max(0, rows - epaStartRow));
  const vecShardRows = Number(manifest.vec_shard_rows) || DEFAULT_VEC_SHARD_ROWS;

  buildInfo = {
    buildId: manifest.build_id || DEFAULT_BUILD_ID,
    rows,
    miRows,
    epaRows,
    epaStartRow,
    vecShardRows,
    hasSuggestedEmbeddings: Boolean(manifest.sizes_bytes?.suggested_queries_bytes),
  };
  updateBuildIdDisplay(buildInfo.buildId);
  updateScopeLabels();

  const expectedRawBytes = rows * ROW_BYTES;
  const wireBytes = Number(manifest.sizes_bytes?.uint2_codes_br_bytes) || expectedRawBytes;
  const wireMb = wireBytes / 1e6;

  if (!fromCache && !cacheOnly && elements.downloadProgress) {
    elements.downloadProgress.value = 0;
    elements.downloadProgress.hidden = false;
  }

  let lastProgressAt = 0;
  const onCodesProgress = (fromCache || cacheOnly) ? null : (received, res) => {
    const now = performance.now();
    if (now - lastProgressAt < 80 && received < expectedRawBytes) return;
    lastProgressAt = now;
    const pct = Math.min(100, Math.round((received / expectedRawBytes) * 100));
    if (elements.downloadProgress) elements.downloadProgress.value = pct;
    const cl = Number(res.headers.get('content-length')) || 0;
    const totalMb = (manifest.sizes_bytes?.uint2_codes_br_bytes ? wireMb : (cl ? cl / 1e6 : wireMb));
    const estMb = (pct / 100) * totalMb;
    setStatus(`Downloading search index… ${estMb.toFixed(1)} / ${totalMb.toFixed(1)} MB (${pct}%)`, 'info');
  };

  try {
    const [codesBuf, centersBuf, dupBuf] = await Promise.all([
      fetchBufferWithCache('uint2_codes.bin', { expectedBytes: expectedRawBytes, onProgress: onCodesProgress, cacheOnly }),
      fetchBufferWithCache('uint2_centers.f32', { expectedBytes: CENTERS_BYTES, cacheOnly }),
      fetchBufferWithCache('dup_group.u32', { expectedBytes: rows * 4, cacheOnly }),
    ]);

    const codes = new Uint8Array(codesBuf);

    index = {
      rows,
      epaStartRow,
      vecShardRows,
      codes,
      codes32: IS_LE && (codesBuf.byteLength % 4 === 0) ? new Uint32Array(codesBuf) : null,
      centers: new Float32Array(centersBuf),
      dupGroup: new Uint32Array(dupBuf),
    };
  } finally {
    if (elements.downloadProgress) {
      elements.downloadProgress.hidden = true;
      elements.downloadProgress.value = 0;
    }
  }

  setStatus('', null);
}

// ----- Embedding (calls Worker; session-cached) -----------------------------

class RateLimitError extends Error {
  constructor(retryAfter) {
    super(`Too many searches in a short time. Please wait ~${retryAfter}s before searching again.`);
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

function decodeBase64Float32(b64) {
  const bin = atob(b64);
  if (bin.length !== VEC_BYTES) return null;
  const bytes = new Uint8Array(VEC_BYTES);
  for (let i = 0; i < VEC_BYTES; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

function readSessionEmbedding(key) {
  if (embeddingCache.has(key)) return embeddingCache.get(key);
  try {
    const raw = sessionStorage.getItem(SESSION_EMBED_STORAGE_PREFIX + key);
    if (!raw) return null;
    const vec = decodeBase64Float32(raw);
    if (!vec) return null;
    lruSet(embeddingCache, key, vec);
    return vec;
  } catch {
    return null;
  }
}

function writeSessionEmbedding(key, vec) {
  lruSet(embeddingCache, key, vec);
  try {
    const bytes = new Uint8Array(vec.buffer, vec.byteOffset, vec.byteLength);
    let bin = '';
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    sessionStorage.setItem(SESSION_EMBED_STORAGE_PREFIX + key, btoa(bin));
    const rawKeys = sessionStorage.getItem(SESSION_EMBED_INDEX_KEY);
    const keys = rawKeys ? JSON.parse(rawKeys) : [];
    const filtered = keys.filter((k) => k !== key);
    filtered.push(key);
    while (filtered.length > SESSION_CACHE_LIMIT) {
      const evict = filtered.shift();
      sessionStorage.removeItem(SESSION_EMBED_STORAGE_PREFIX + evict);
    }
    sessionStorage.setItem(SESSION_EMBED_INDEX_KEY, JSON.stringify(filtered));
  } catch { /* sessionStorage unavailable or full */ }
}

const suggestedQuerySet = new Set(suggestionButtons.map((b) => (b.dataset.q || '').trim()).filter(Boolean));

async function trySuggestedEmbedding(userQuery) {
  if (!buildInfo.hasSuggestedEmbeddings || !suggestedQuerySet.has(userQuery)) return null;
  if (!suggestedEmbeddingsPromise) {
    suggestedEmbeddingsPromise = fetch(artifactUrl('suggested_queries.json'))
      .then((res) => (res.ok ? res.json() : null))
      .catch(() => null);
  }
  const map = await suggestedEmbeddingsPromise;
  const b64 = map && typeof map[userQuery] === 'string' ? map[userQuery] : null;
  if (!b64) return null;
  const vec = decodeBase64Float32(b64);
  if (!vec) return null;
  const normalized = l2Normalize(vec);
  writeSessionEmbedding(userQuery, normalized);
  return normalized;
}

async function fetchEmbedding(userQuery) {
  // Localhost-only dev hook: ?devq=N uses row N of canned query embeddings
  // so the local scan/rescore path can be verified without calling the Worker.
  const devq = IS_LOCALHOST ? new URLSearchParams(location.search).get('devq') : null;
  if (devq !== null) {
    const n = Number(devq) | 0;
    const buf = await fetchRange('queries_f32.bin', n * VEC_BYTES, VEC_BYTES);
    return l2Normalize(new Float32Array(buf));
  }

  const cached = readSessionEmbedding(userQuery);
  if (cached) return cached;

  const preEmbedded = await trySuggestedEmbedding(userQuery);
  if (preEmbedded) return preEmbedded;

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
    throw new Error(`Embedding service returned ${res.status}: ${detail.slice(0, 200)}`);
  }
  const { embedding } = await res.json();
  if (!Array.isArray(embedding) || embedding.length !== DIM) {
    throw new Error(`Unexpected embedding shape: length=${embedding?.length}`);
  }
  const normalized = l2Normalize(Float32Array.from(embedding));
  writeSessionEmbedding(userQuery, normalized);
  return normalized;
}

// ----- Scan + exact float32 rescore -----------------------------------------

// Pre-multiplied 256-entry LUT per 4-dim group (4,096 muls total vs 1M;
// reuses one module-level Float32Array(65536) across queries).
function buildLut(query, centers) {
  const lut = sharedLut;
  for (let group = 0; group < GROUPS; group++) {
    const d0 = group * 4;
    const lutBase = group << 8;
    const q0 = query[d0];
    const q1 = query[d0 + 1];
    const q2 = query[d0 + 2];
    const q3 = query[d0 + 3];
    const c0 = d0 * 4;
    const c1 = c0 + 4;
    const c2 = c0 + 8;
    const c3 = c0 + 12;

    const p00 = q0 * centers[c0];
    const p01 = q0 * centers[c0 + 1];
    const p02 = q0 * centers[c0 + 2];
    const p03 = q0 * centers[c0 + 3];

    const p10 = q1 * centers[c1];
    const p11 = q1 * centers[c1 + 1];
    const p12 = q1 * centers[c1 + 2];
    const p13 = q1 * centers[c1 + 3];

    const p20 = q2 * centers[c2];
    const p21 = q2 * centers[c2 + 1];
    const p22 = q2 * centers[c2 + 2];
    const p23 = q2 * centers[c2 + 3];

    const p3 = [
      q3 * centers[c3],
      q3 * centers[c3 + 1],
      q3 * centers[c3 + 2],
      q3 * centers[c3 + 3],
    ];
    const p2 = [p20, p21, p22, p23];
    const p1 = [p10, p11, p12, p13];

    for (let k3 = 0; k3 < 4; k3++) {
      const v3 = p3[k3];
      const o3 = lutBase + (k3 << 6);
      for (let k2 = 0; k2 < 4; k2++) {
        const v23 = v3 + p2[k2];
        const o23 = o3 + (k2 << 4);
        for (let k1 = 0; k1 < 4; k1++) {
          const v123 = v23 + p1[k1];
          const o = o23 + (k1 << 2);
          lut[o] = v123 + p00;
          lut[o + 1] = v123 + p01;
          lut[o + 2] = v123 + p02;
          lut[o + 3] = v123 + p03;
        }
      }
    }
  }
  return lut;
}

// 4-byte Uint32Array 16-byte unrolled scan with 4 accumulators + fused top-K
// (zero Float32Array(rows) allocation; scope-filtered before top-K selection).
function scanCandidates(query, scope = 'all') {
  const { rows, epaStartRow, codes, codes32, centers } = index;
  const startRow = scope === 'epa' ? epaStartRow : 0;
  const endRow = scope === 'mi' ? epaStartRow : rows;
  const span = Math.max(0, endRow - startRow);
  const k = Math.min(CANDIDATES, span);
  if (k === 0) return [];

  const lut = buildLut(query, centers);
  const topIdx = new Int32Array(k);
  const topVal = new Float32Array(k);
  let filled = 0;
  let minAt = 0;
  let minVal = Infinity;

  if (codes32) {
    for (let row = startRow; row < endRow; row++) {
      let s0 = 0;
      let s1 = 0;
      let s2 = 0;
      let s3 = 0;
      let b = row << 6; // 64 uint32s = 256 bytes per row
      for (let lo = 0; lo < 65536; lo += 4096, b += 4) {
        const w0 = codes32[b];
        const w1 = codes32[b + 1];
        const w2 = codes32[b + 2];
        const w3 = codes32[b + 3];
        s0 += lut[lo + (w0 & 255)]
          + lut[lo + 256 + ((w0 >>> 8) & 255)]
          + lut[lo + 512 + ((w0 >>> 16) & 255)]
          + lut[lo + 768 + (w0 >>> 24)];
        s1 += lut[lo + 1024 + (w1 & 255)]
          + lut[lo + 1280 + ((w1 >>> 8) & 255)]
          + lut[lo + 1536 + ((w1 >>> 16) & 255)]
          + lut[lo + 1792 + (w1 >>> 24)];
        s2 += lut[lo + 2048 + (w2 & 255)]
          + lut[lo + 2304 + ((w2 >>> 8) & 255)]
          + lut[lo + 2560 + ((w2 >>> 16) & 255)]
          + lut[lo + 2816 + (w2 >>> 24)];
        s3 += lut[lo + 3072 + (w3 & 255)]
          + lut[lo + 3328 + ((w3 >>> 8) & 255)]
          + lut[lo + 3584 + ((w3 >>> 16) & 255)]
          + lut[lo + 3840 + (w3 >>> 24)];
      }
      const sum = (s0 + s1) + (s2 + s3);

      if (filled < k) {
        topIdx[filled] = row;
        topVal[filled] = sum;
        if (sum < minVal) {
          minVal = sum;
          minAt = filled;
        }
        filled += 1;
      } else if (sum > minVal) {
        topIdx[minAt] = row;
        topVal[minAt] = sum;
        let nextMinVal = topVal[0];
        let nextMinAt = 0;
        for (let j = 1; j < k; j++) {
          if (topVal[j] < nextMinVal) {
            nextMinVal = topVal[j];
            nextMinAt = j;
          }
        }
        minVal = nextMinVal;
        minAt = nextMinAt;
      }
    }
  } else {
    for (let row = startRow; row < endRow; row++) {
      let sum = 0;
      const base = row * GROUPS;
      for (let g = 0; g < GROUPS; g += 8) {
        const lg = g << 8;
        sum += lut[lg + codes[base + g]]
          + lut[lg + 256 + codes[base + g + 1]]
          + lut[lg + 512 + codes[base + g + 2]]
          + lut[lg + 768 + codes[base + g + 3]]
          + lut[lg + 1024 + codes[base + g + 4]]
          + lut[lg + 1280 + codes[base + g + 5]]
          + lut[lg + 1536 + codes[base + g + 6]]
          + lut[lg + 1792 + codes[base + g + 7]];
      }
      if (filled < k) {
        topIdx[filled] = row;
        topVal[filled] = sum;
        if (sum < minVal) {
          minVal = sum;
          minAt = filled;
        }
        filled += 1;
      } else if (sum > minVal) {
        topIdx[minAt] = row;
        topVal[minAt] = sum;
        let nextMinVal = topVal[0];
        let nextMinAt = 0;
        for (let j = 1; j < k; j++) {
          if (topVal[j] < nextMinVal) {
            nextMinVal = topVal[j];
            nextMinAt = j;
          }
        }
        minVal = nextMinVal;
        minAt = nextMinAt;
      }
    }
  }

  const order = Array.from({ length: filled }, (_, i) => i);
  order.sort((a, b) => topVal[b] - topVal[a]);
  return order.map((i) => topIdx[i]);
}

async function rescorePerRow(query, pool) {
  const shardRows = index.vecShardRows || DEFAULT_VEC_SHARD_ROWS;
  const scored = await Promise.all(pool.map(async (row) => {
    const shard = Math.floor(row / shardRows);
    const localRow = row % shardRows;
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

// Batch-rescore via GET /batch-vectors?r=... in sorted chunks of <=40 rows
// (keeps R2 subrequests <=40 on Cloudflare Workers Free tier), with automatic
// fallback to per-row HTTP 206 range fetches on localhost static servers.
async function rescore(query, pool) {
  if (!supportsBatch || !pool.length) {
    return rescorePerRow(query, pool);
  }

  const sortedRows = [...pool].sort((a, b) => a - b);
  const chunks = [];
  for (let i = 0; i < sortedRows.length; i += BATCH_VECTORS_MAX) {
    chunks.push(sortedRows.slice(i, i + BATCH_VECTORS_MAX));
  }

  try {
    const chunkResults = await Promise.all(chunks.map(async (chunk) => {
      const res = await fetch(`${ARTIFACT_BASE}/batch-vectors?r=${chunk.join(',')}`);
      if (res.status === 404 || res.status === 405) {
        const err = new Error('batch_unavailable');
        err.code = 'BATCH_UNAVAILABLE';
        throw err;
      }
      if (!res.ok) throw new Error(`Batch vector fetch failed: HTTP ${res.status}`);
      const buf = await res.arrayBuffer();
      if (buf.byteLength !== chunk.length * VEC_BYTES) {
        throw new Error(`Batch vector size mismatch: got ${buf.byteLength} bytes for ${chunk.length} rows`);
      }
      const out = [];
      for (let i = 0; i < chunk.length; i++) {
        const vec = new Float32Array(buf, i * VEC_BYTES, DIM);
        let dot = 0;
        for (let d = 0; d < DIM; d++) dot += vec[d] * query[d];
        out.push({ row: chunk[i], score: dot });
      }
      return out;
    }));

    const scored = chunkResults.flat();
    scored.sort((a, b) => b.score - a.score);
    return scored;
  } catch (e) {
    if (e.code === 'BATCH_UNAVAILABLE') {
      supportsBatch = false;
      return rescorePerRow(query, pool);
    }
    throw e;
  }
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

async function fetchMetaBatch(rows) {
  if (!rows.length) return [];
  if (!supportsBatch) {
    return Promise.all(rows.map((row) => fetchMetaDirect(row)));
  }

  const chunks = [];
  for (let i = 0; i < rows.length; i += BATCH_META_MAX) {
    chunks.push(rows.slice(i, i + BATCH_META_MAX));
  }

  try {
    const chunkDocs = await Promise.all(chunks.map(async (chunk) => {
      const res = await fetch(`${ARTIFACT_BASE}/batch-meta?r=${chunk.join(',')}`);
      if (res.status === 404 || res.status === 405) {
        const err = new Error('batch_unavailable');
        err.code = 'BATCH_UNAVAILABLE';
        throw err;
      }
      if (!res.ok) throw new Error(`Batch metadata fetch failed: HTTP ${res.status}`);
      const docs = await res.json();
      if (!Array.isArray(docs) || docs.length !== chunk.length) {
        throw new Error(`Batch metadata count mismatch: expected ${chunk.length}`);
      }
      return docs;
    }));
    return chunkDocs.flat();
  } catch (e) {
    if (e.code === 'BATCH_UNAVAILABLE') {
      supportsBatch = false;
      return Promise.all(rows.map((row) => fetchMetaDirect(row)));
    }
    throw e;
  }
}

async function executeSearchPipeline(userQuery, scope, generation) {
  const cacheKey = `${scope}::${userQuery}`;
  if (searchCache.has(cacheKey)) {
    return searchCache.get(cacheKey);
  }

  await indexReady;
  if (!index) {
    throw new Error('The search index failed to load — reload or retry to continue.');
  }
  if (generation !== searchGeneration) return null;

  const hasCachedEmbed = !IS_LOCALHOST || !new URLSearchParams(location.search).has('devq')
    ? Boolean(readSessionEmbedding(userQuery))
    : false;
  if (!hasCachedEmbed) {
    setStatus('Embedding query…', 'info');
  }
  const embedding = await fetchEmbedding(userQuery);
  if (generation !== searchGeneration) return null;

  setStatus(`Scanning ${scopeRowCount(scope).toLocaleString('en-US')} emails…`, 'info');
  // Let the browser paint the stage update before the synchronous scan loop.
  await new Promise((r) => setTimeout(r, 0));
  if (generation !== searchGeneration) return null;

  const pool = scanCandidates(embedding, scope);
  if (!pool.length) return [];

  setStatus('Rescoring top matches…', 'info');
  const ranked = await rescore(embedding, pool);
  if (generation !== searchGeneration) return null;

  const deduped = collapseDuplicates(ranked);
  lruSet(searchCache, cacheKey, deduped);
  return deduped;
}

// ----- Parsing, provenance & citation helpers -------------------------------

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

function repoNameFromDirectory(directory) {
  const match = String(directory || '').match(/^(.+)_jp2$/);
  return match ? match[1] : null;
}

function agencyBatchLabel(doc) {
  if (isEpa(doc.uid)) return 'EPA Interim Release';
  const repo = repoNameFromDirectory(doc.directory);
  if (!repo) return null;
  if (/^Staff_/i.test(repo)) return `Governor’s Staff · ${repo}`;
  if (/^GOV/i.test(repo) || /^snyder-/i.test(repo)) return `Governor’s Office · ${repo}`;
  if (/^deq/i.test(repo)) return `MDEQ · ${repo}`;
  if (/^MSP/i.test(repo)) return `MSP · ${repo}`;
  if (/^DTMB/i.test(repo)) return `DTMB · ${repo}`;
  if (/^DHHS/i.test(repo)) return `DHHS · ${repo}`;
  if (/^Treasury/i.test(repo)) return `Treasury · ${repo}`;
  if (/^TED/i.test(repo)) return `TED · ${repo}`;
  if (/^TIA/i.test(repo)) return `TIA · ${repo}`;
  return repo;
}

function pageImageUrl(directory, stem) {
  return `${S3_PREFIX}/${encodeURIComponent(directory)}/${encodeURIComponent(stem)}.png`;
}

// Archive.org BookReader leaf index: image stem suffix is 0-based leaf index.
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
        : `View source PDF page ${pdfPage.toLocaleString('en-US')} on Archive.org`,
    };
  }

  const repo = repoNameFromDirectory(doc.directory);
  if (!repo) return null;
  if (VALID_ARCHIVE.has(repo) && pageIndex !== null) {
    return {
      href: `https://archive.org/details/snyder_flint_emails/${repo}/page/n${pageIndex}/mode/2up`,
      label: pdfPage === null
        ? 'View this source page on Archive.org'
        : `View source PDF page ${pdfPage.toLocaleString('en-US')} on Archive.org`,
    };
  }
  return {
    href: `https://archive.org/download/snyder_flint_emails/${repo}.pdf`,
    label: archivePdfDownloadLabel(repo, pdfPage),
  };
}

// Best-effort Archive.org hint when a retired/missing UID is opened.
function archiveFallbackFromUid(uid) {
  const s = String(uid || '');
  if (s.startsWith('epa_')) {
    return {
      href: 'https://archive.org/details/epa-flint-documents',
      label: 'Browse EPA Region 5 release on Archive.org',
    };
  }
  const m = s.match(/^([A-Za-z0-9\-]+(?:_\d+)?)_(\d+)_\d+$/);
  if (m) {
    const repo = m[1];
    const pageIdx = Number(m[2]);
    if (VALID_ARCHIVE.has(repo) && Number.isInteger(pageIdx)) {
      return {
        href: `https://archive.org/details/snyder_flint_emails/${repo}/page/n${pageIdx}/mode/2up`,
        label: `View ${repo} page ${pageIdx + 1} on Archive.org`,
      };
    }
    if (ARCHIVE_PDF_SIZE_MB.has(repo)) {
      return {
        href: `https://archive.org/download/snyder_flint_emails/${repo}.pdf`,
        label: `Download ${repo}.pdf on Archive.org`,
      };
    }
  }
  return null;
}

function buildCitationText(doc, stems, selectedIdx, permalink) {
  const subject = parsePgTextArray(doc.Subject).join(', ');
  const from = parsePgTextArray(doc.From).join(', ');
  const to = parsePgTextArray(doc.To).join(', ');
  const sent = parsePgTextArray(doc.Sent).join(', ');

  const headerParts = [];
  if (subject) headerParts.push(`Subject: "${subject}"`);
  const people = [];
  if (from) people.push(`from ${from}`);
  if (to) people.push(`to ${to}`);
  if (people.length) headerParts.push(`Email ${people.join(' ')}`);
  if (sent) headerParts.push(sent);

  const repo = repoNameFromDirectory(doc.directory);
  const collection = isEpa(doc.uid)
    ? 'U.S. EPA Region 5 Flint Water Documents Interim Release'
    : `State of Michigan Flint Water Crisis FOIA Release${repo ? ` (${repo}.pdf)` : ''}`;

  const pdfPages = stems.map((stem) => sourcePdfPageNumber(stem));
  const allValidPages = pdfPages.length > 0 && pdfPages.every((p) => p !== null);
  const isStrictlyConsecutive = allValidPages
    && pdfPages.every((p, i) => i === 0 || p === pdfPages[i - 1] + 1);

  let pagePart = '';
  if (stems.length === 1) {
    pagePart = pdfPages[0] !== null
      ? `PDF p. ${pdfPages[0].toLocaleString('en-US')}`
      : `scan ${stems[0]}.png`;
  } else if (stems.length > 1) {
    const selectedP = pdfPages[selectedIdx] ?? null;
    if (isStrictlyConsecutive) {
      const firstP = pdfPages[0].toLocaleString('en-US');
      const lastP = pdfPages[pdfPages.length - 1].toLocaleString('en-US');
      if (selectedIdx > 0 && selectedP !== null) {
        pagePart = `PDF p. ${selectedP.toLocaleString('en-US')} (in thread scans pp. ${firstP}–${lastP})`;
      } else {
        pagePart = `thread scans PDF pp. ${firstP}–${lastP}`;
      }
    } else if (selectedP !== null) {
      pagePart = `PDF p. ${selectedP.toLocaleString('en-US')} (from a nonconsecutive ${stems.length}-page scan set; verify scan order)`;
    } else if (stems[selectedIdx]) {
      pagePart = `scan ${stems[selectedIdx]}.png (from a nonconsecutive ${stems.length}-page scan set; verify scan order)`;
    }
  }

  const today = new Date().toISOString().slice(0, 10);
  const lead = headerParts.length ? `${headerParts.join('. ')}. ` : '';
  const sourceDetail = [collection, pagePart, `record ${doc.uid}`].filter(Boolean).join(', ');
  return `${lead}${sourceDetail}. Accessed via Flint FOIA Response Search Engine (${buildInfo.buildId}), ${permalink} (retrieved ${today}).`;
}

// Extract query highlight terms (safe, textNode + <mark> only — never innerHTML).
function extractHighlightTerms(query) {
  if (!query) return [];
  const words = String(query)
    .toLowerCase()
    .match(/[a-z0-9]{3,}/g);
  if (!words) return [];
  const uniq = [];
  for (const w of words) {
    if (STOPWORDS.has(w)) continue;
    if (!uniq.includes(w)) uniq.push(w);
    if (uniq.length >= 8) break;
  }
  return uniq;
}

function appendHighlightedText(container, text, terms) {
  const str = String(text || '');
  if (!str) return;
  if (!terms || !terms.length) {
    container.appendChild(document.createTextNode(str));
    return;
  }
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const re = new RegExp(`(${escaped.join('|')})`, 'gi');
  let lastIndex = 0;
  let match;
  while ((match = re.exec(str)) !== null) {
    if (match.index > lastIndex) {
      container.appendChild(document.createTextNode(str.slice(lastIndex, match.index)));
    }
    const mark = document.createElement('mark');
    mark.textContent = match[0];
    container.appendChild(mark);
    lastIndex = match.index + match[0].length;
    if (re.lastIndex === match.index) re.lastIndex++;
  }
  if (lastIndex < str.length) {
    container.appendChild(document.createTextNode(str.slice(lastIndex)));
  }
}

function makeExcerpt(content) {
  const cleaned = String(content || '').replace(/\s+/g, ' ').trim();
  if (!cleaned) return '';
  if (cleaned.length <= 280) return cleaned;
  const slice = cleaned.slice(0, 280);
  const lastSpace = slice.lastIndexOf(' ');
  return `${(lastSpace > 180 ? slice.slice(0, lastSpace) : slice).trimEnd()}…`;
}

// ----- Scan Lightbox (<dialog>) ---------------------------------------------

const lightboxState = {
  stems: [],
  imagePaths: [],
  captions: [],
  index: 0,
  zoomed: false,
  rotation: 0,
  onSelect: null,
};

function renderLightbox() {
  const { imagePaths, captions, index: idx, zoomed, rotation } = lightboxState;
  if (!imagePaths.length) return;
  const img = elements.lightboxImg;
  img.src = imagePaths[idx];
  img.alt = captions[idx] || 'Scanned FOIA page image';
  img.classList.toggle('is-zoomed', zoomed);
  img.classList.remove('rot-90', 'rot-180', 'rot-270');
  if (rotation === 90) img.classList.add('rot-90');
  else if (rotation === 180) img.classList.add('rot-180');
  else if (rotation === 270) img.classList.add('rot-270');

  elements.lightboxCaption.textContent = captions[idx] || '';
  elements.lightboxOpenRaw.href = imagePaths[idx];
  elements.lightboxZoom.textContent = zoomed ? 'Fit width' : 'Zoom 2×';
  elements.lightboxRotate.textContent = rotation ? `Rotate (${rotation}°)` : 'Rotate 90°';

  const multi = imagePaths.length > 1;
  elements.lightboxPrev.hidden = !multi;
  elements.lightboxNext.hidden = !multi;
  elements.lightboxPrev.disabled = idx <= 0;
  elements.lightboxNext.disabled = idx >= imagePaths.length - 1;
}

function stepLightbox(delta) {
  const next = lightboxState.index + delta;
  if (next < 0 || next >= lightboxState.imagePaths.length) return;
  lightboxState.index = next;
  lightboxState.zoomed = false;
  lightboxState.rotation = 0;
  renderLightbox();
  if (lightboxState.onSelect) lightboxState.onSelect(next);
}

function openLightbox({ stems, imagePaths, captions, startIndex, onSelect }) {
  if (!elements.lightbox || typeof elements.lightbox.showModal !== 'function') {
    window.open(imagePaths[startIndex], '_blank', 'noopener');
    return;
  }
  lightboxState.stems = stems;
  lightboxState.imagePaths = imagePaths;
  lightboxState.captions = captions;
  lightboxState.index = startIndex;
  lightboxState.zoomed = false;
  lightboxState.rotation = 0;
  lightboxState.onSelect = onSelect || null;
  renderLightbox();
  if (!elements.lightbox.open) elements.lightbox.showModal();
  elements.lightboxClose.focus();
}

if (elements.lightbox && elements.lightboxImg && elements.lightboxClose) {
  elements.lightboxPrev?.addEventListener('click', () => stepLightbox(-1));
  elements.lightboxNext?.addEventListener('click', () => stepLightbox(1));
  elements.lightboxZoom?.addEventListener('click', () => {
    lightboxState.zoomed = !lightboxState.zoomed;
    renderLightbox();
  });
  elements.lightboxImg.addEventListener('click', () => {
    lightboxState.zoomed = !lightboxState.zoomed;
    renderLightbox();
  });
  elements.lightboxRotate?.addEventListener('click', () => {
    lightboxState.rotation = (lightboxState.rotation + 90) % 360;
    renderLightbox();
  });
  elements.lightboxClose.addEventListener('click', () => elements.lightbox.close());
  elements.lightbox.addEventListener('click', (e) => {
    if (e.target === elements.lightbox) elements.lightbox.close();
  });
  elements.lightbox.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      stepLightbox(-1);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      stepLightbox(1);
    } else if (e.key === 'r' || e.key === 'R') {
      e.preventDefault();
      lightboxState.rotation = (lightboxState.rotation + 90) % 360;
      renderLightbox();
    } else if (e.key === 'z' || e.key === 'Z' || e.key === '+' || e.key === '-') {
      e.preventDefault();
      lightboxState.zoomed = !lightboxState.zoomed;
      renderLightbox();
    }
  });
}

// ----- Result card rendering ------------------------------------------------

function renderResult(doc, extraCopies = 0, options = {}) {
  const {
    initialScan = null,
    initialPage = undefined,
    highlightTerms = [],
    isRecordView = false,
    eagerImage = false,
  } = options;

  const el = document.createElement('article');
  el.className = 'result';

  const stems = parsePgTextArray(doc.image_lookup);
  let startPage = 0;
  if (stems.length) {
    if (initialScan) {
      const matchIdx = stems.indexOf(initialScan);
      if (matchIdx >= 0) startPage = matchIdx;
    } else if (Number.isInteger(initialPage)) {
      startPage = Math.max(0, Math.min(stems.length - 1, initialPage));
    }
  }

  let currentPage = startPage;
  const currentPermalink = () => permalinkFor(doc.uid, currentPage > 0 ? stems[currentPage] : null);

  // Header row: badges + Copy link + Permalink anchor
  const header = document.createElement('div');
  header.className = 'card-header';

  const badges = document.createElement('div');
  badges.className = 'source-badges';

  const sourceBadge = document.createElement('span');
  sourceBadge.className = isEpa(doc.uid) ? 'badge badge-epa' : 'badge badge-mi';
  sourceBadge.textContent = isEpa(doc.uid) ? 'EPA Region 5' : 'State of Michigan';
  badges.appendChild(sourceBadge);

  const batch = agencyBatchLabel(doc);
  if (batch && !isEpa(doc.uid)) {
    const batchBadge = document.createElement('span');
    batchBadge.className = 'badge badge-batch';
    batchBadge.textContent = batch;
    badges.appendChild(batchBadge);
  }

  if (extraCopies > 0) {
    const dup = document.createElement('span');
    dup.className = 'badge badge-dup';
    dup.textContent = `+${extraCopies} near-duplicate cop${extraCopies === 1 ? 'y' : 'ies'} collapsed`;
    badges.appendChild(dup);
  }
  header.appendChild(badges);

  const actions = document.createElement('div');
  actions.className = 'card-actions';

  const copyLinkBtn = document.createElement('button');
  copyLinkBtn.type = 'button';
  copyLinkBtn.className = 'copy-link-btn';
  const copyLabelForPage = (idx) => {
    if (idx > 0 && stems[idx]) {
      const pdfP = sourcePdfPageNumber(stems[idx]);
      return pdfP !== null
        ? `Copy link (PDF p. ${pdfP.toLocaleString('en-US')})`
        : `Copy link (Page ${idx + 1})`;
    }
    return 'Copy link';
  };
  copyLinkBtn.textContent = copyLabelForPage(startPage);
  copyLinkBtn.addEventListener('click', () => {
    copyLinkBtn.dataset.origLabel = copyLabelForPage(currentPage);
    copyTextWithFeedback(currentPermalink(), copyLinkBtn, 'Copied');
  });
  actions.appendChild(copyLinkBtn);

  const permalink = document.createElement('a');
  permalink.className = 'permalink';
  permalink.href = currentPermalink();
  permalink.textContent = 'Permalink';
  actions.appendChild(permalink);

  header.appendChild(actions);
  el.appendChild(header);

  // Subject promoted to <h2> for screen-reader landmark navigation
  const subjectParts = parsePgTextArray(doc.Subject);
  const h2 = document.createElement('h2');
  h2.className = 'result-subject';
  appendHighlightedText(h2, subjectParts.length ? subjectParts.join(', ') : '(No subject)', highlightTerms);
  el.appendChild(h2);

  // Left-aligned <dl> metadata grid
  const dl = document.createElement('dl');
  dl.className = 'meta-grid';
  for (const key of METADATA_KEYS) {
    const dbKey = key === 'Date' ? 'Sent' : key;
    const parts = parsePgTextArray(doc[dbKey]);
    if (!parts.length) continue;
    const dt = document.createElement('dt');
    dt.textContent = key;
    const dd = document.createElement('dd');
    dd.textContent = parts.join(', ');
    dl.appendChild(dt);
    dl.appendChild(dd);
  }
  if (dl.children.length) el.appendChild(dl);

  // 2–3 line parsed-text excerpt visible before expanding
  const excerptText = makeExcerpt(doc.content);
  if (excerptText) {
    const excerpt = document.createElement('p');
    excerpt.className = 'excerpt';
    appendHighlightedText(excerpt, excerptText, highlightTerms);
    el.appendChild(excerpt);
  }

  // Machine-read parsed text expander
  const det = document.createElement('details');
  const sum = document.createElement('summary');
  sum.textContent = 'Machine-read text (may contain OCR errors; verify against the scan)';
  det.appendChild(sum);
  const pre = document.createElement('pre');
  appendHighlightedText(pre, doc.content || '', highlightTerms);
  pre.tabIndex = 0;
  pre.setAttribute('role', 'region');
  pre.setAttribute('aria-label', 'Machine-read email text');
  det.appendChild(pre);
  el.appendChild(det);

  // Citation <details> reference (updated whenever scan page changes)
  const citeDetails = document.createElement('details');
  citeDetails.className = 'cite-box';
  const citeSummary = document.createElement('summary');
  citeSummary.textContent = 'Cite this record';
  citeDetails.appendChild(citeSummary);

  const citeTextEl = document.createElement('p');
  citeTextEl.className = 'cite-text';
  citeTextEl.textContent = buildCitationText(doc, stems, startPage, currentPermalink());
  citeDetails.appendChild(citeTextEl);

  const citeNote = document.createElement('p');
  citeNote.className = 'cite-note';
  citeNote.textContent = 'Verify names, dates, and exact wording against the scanned page image before quoting — text was extracted via automated OCR.';
  citeDetails.appendChild(citeNote);

  const copyCiteBtn = document.createElement('button');
  copyCiteBtn.type = 'button';
  copyCiteBtn.className = 'btn-secondary copy-cite-btn';
  copyCiteBtn.textContent = 'Copy citation';
  copyCiteBtn.addEventListener('click', () => {
    copyTextWithFeedback(citeTextEl.textContent, copyCiteBtn, 'Copied');
  });
  citeDetails.appendChild(copyCiteBtn);

  // Page scans
  let archiveAnchor = null;
  if (stems.length) {
    const imagePaths = stems.map((stem) => pageImageUrl(doc.directory, stem));
    const captions = stems.map((stem, i) => {
      const pdfPage = sourcePdfPageNumber(stem);
      const base = pdfPage === null
        ? `${stem}.png`
        : `${stem}.png — source PDF page ${pdfPage.toLocaleString('en-US')}`;
      return stems.length > 1
        ? `${base} (page ${i + 1} of ${stems.length} in this thread)`
        : base;
    });
    const altTexts = stems.map((stem) => {
      const pdfPage = sourcePdfPageNumber(stem);
      return `Scanned page image of this email${pdfPage === null ? '' : ` (source PDF page ${pdfPage})`}; machine-read text available above`;
    });

    const tabsContainer = document.createElement('div');
    tabsContainer.className = 'image-tabs';

    const figure = document.createElement('figure');
    const frame = document.createElement('div');
    frame.className = 'image-frame';
    const img = document.createElement('img');
    img.loading = eagerImage ? 'eager' : 'lazy';
    img.decoding = 'async';
    img.fetchPriority = eagerImage ? 'high' : 'low';

    const fallback = document.createElement('p');
    fallback.className = 'scan-fallback';
    fallback.hidden = true;
    fallback.textContent = 'Page scan could not be loaded right now. Use the machine-read text above or open the source document on Archive.org below.';

    img.addEventListener('error', () => {
      img.hidden = true;
      img.classList.remove('is-loaded');
      fallback.hidden = false;
    });
    img.addEventListener('load', () => {
      img.hidden = false;
      img.classList.add('is-loaded');
      fallback.hidden = true;
      // Gently warm only the next carousel page after the active scan loads
      if (!connection?.saveData && currentPage + 1 < imagePaths.length) {
        const nextUrl = imagePaths[currentPage + 1];
        if (!preloadedScans.has(nextUrl)) {
          preloadedScans.add(nextUrl);
          const preload = new Image();
          preload.decoding = 'async';
          preload.src = nextUrl;
        }
      }
    });

    frame.appendChild(img);
    frame.appendChild(fallback);

    const caption = document.createElement('figcaption');
    const captionText = document.createElement('span');
    const zoomBtn = document.createElement('button');
    zoomBtn.type = 'button';
    zoomBtn.className = 'zoom-trigger';
    zoomBtn.textContent = 'Zoom / rotate';
    caption.appendChild(captionText);
    caption.appendChild(zoomBtn);

    figure.appendChild(frame);
    figure.appendChild(caption);

    let tabBtnEls = [];
    let pageSelect = null;
    let prev = null;
    let next = null;

    const selectImage = (i) => {
      currentPage = i;
      for (let j = 0; j < tabBtnEls.length; j++) {
        tabBtnEls[j].setAttribute('aria-pressed', j === i ? 'true' : 'false');
      }
      if (pageSelect) pageSelect.value = String(i);
      img.hidden = false;
      img.classList.remove('is-loaded');
      fallback.hidden = true;
      img.src = imagePaths[i];
      if (img.complete && img.naturalWidth > 0) img.classList.add('is-loaded');
      img.alt = altTexts[i];
      captionText.textContent = captions[i];

      if (prev) prev.disabled = i === 0;
      if (next) next.disabled = i === imagePaths.length - 1;

      const updatedLink = currentPermalink();
      permalink.href = updatedLink;
      const lbl = copyLabelForPage(i);
      copyLinkBtn.dataset.origLabel = lbl;
      copyLinkBtn.textContent = lbl;
      citeTextEl.textContent = buildCitationText(doc, stems, i, updatedLink);

      // Update Archive.org anchor for the newly selected scan page
      const archiveTarget = archiveTargetForPage(doc, stems[i]);
      if (archiveAnchor && archiveTarget) {
        archiveAnchor.href = archiveTarget.href;
        archiveAnchor.textContent = archiveTarget.label;
        archiveAnchor.setAttribute('aria-label', `${archiveTarget.label} (opens in new tab)`);
      }

      // Update URL cleanly without polluting Back history when in single-record view
      if (isRecordView) {
        const nextUrl = relativeRecordUrl(doc.uid, i > 0 ? stems[i] : null);
        history.replaceState(
          { kind: 'record', uid: doc.uid, scan: i > 0 ? stems[i] : null },
          '',
          nextUrl,
        );
      }
    };

    const triggerLightbox = () => openLightbox({
      stems,
      imagePaths,
      captions,
      startIndex: currentPage,
      onSelect: stems.length > 1 ? selectImage : null,
    });
    img.addEventListener('click', triggerLightbox);
    zoomBtn.addEventListener('click', triggerLightbox);

    if (stems.length > 1) {
      const tabsHeader = document.createElement('div');
      tabsHeader.className = 'tabs-header';
      const note = document.createElement('p');
      note.className = 'tabs-note';
      note.textContent = `Scanned pages for this email’s full thread (${stems.length} pages):`;
      tabsHeader.appendChild(note);

      if (stems.length > 8) {
        pageSelect = document.createElement('select');
        pageSelect.className = 'page-select';
        pageSelect.setAttribute('aria-label', 'Jump to thread scan page');
        stems.forEach((stem, i) => {
          const opt = document.createElement('option');
          opt.value = String(i);
          const pdfP = sourcePdfPageNumber(stem);
          opt.textContent = pdfP !== null
            ? `Page ${i + 1} (PDF p. ${pdfP.toLocaleString('en-US')})`
            : `Page ${i + 1}`;
          pageSelect.appendChild(opt);
        });
        pageSelect.addEventListener('change', () => selectImage(Number(pageSelect.value)));
        tabsHeader.appendChild(pageSelect);
      }
      tabsContainer.appendChild(tabsHeader);

      const tabButtons = document.createElement('div');
      tabButtons.className = stems.length > 10 ? 'tab-buttons is-scrollable' : 'tab-buttons';
      tabBtnEls = stems.map((stem, i) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        const pdfP = sourcePdfPageNumber(stem);
        btn.textContent = `Page ${i + 1}`;
        btn.title = pdfP !== null ? `${stem}.png — PDF p. ${pdfP}` : `${stem}.png`;
        btn.setAttribute(
          'aria-label',
          pdfP !== null ? `Page ${i + 1} of ${stems.length}, source PDF page ${pdfP}` : `Page ${i + 1} of ${stems.length}`,
        );
        btn.setAttribute('aria-pressed', i === startPage ? 'true' : 'false');
        btn.addEventListener('click', () => selectImage(i));
        tabButtons.appendChild(btn);
        return btn;
      });
      tabsContainer.appendChild(tabButtons);

      const makeEdge = (side, delta, label) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = `edge-nav edge-${side}`;
        b.setAttribute('aria-label', label);
        const chev = document.createElement('span');
        chev.setAttribute('aria-hidden', 'true');
        chev.textContent = side === 'prev' ? '‹' : '›';
        b.appendChild(chev);
        b.addEventListener('click', () => {
          const nextIdx = currentPage + delta;
          if (nextIdx >= 0 && nextIdx < imagePaths.length) selectImage(nextIdx);
        });
        return b;
      };
      prev = makeEdge('prev', -1, 'Previous page in thread');
      next = makeEdge('next', 1, 'Next page in thread');
      frame.appendChild(prev);
      frame.appendChild(next);
    }

    tabsContainer.appendChild(figure);
    el.appendChild(tabsContainer);

    // Initialize .archive-link directly from stems[startPage] (fixes preselected page bug!)
    const initialArchiveTarget = archiveTargetForPage(doc, stems[startPage]);
    if (initialArchiveTarget) {
      const link = document.createElement('p');
      link.className = 'archive-link';
      archiveAnchor = document.createElement('a');
      archiveAnchor.href = initialArchiveTarget.href;
      archiveAnchor.target = '_blank';
      archiveAnchor.rel = 'noopener';
      archiveAnchor.textContent = initialArchiveTarget.label;
      archiveAnchor.setAttribute('aria-label', `${initialArchiveTarget.label} (opens in new tab)`);
      link.appendChild(archiveAnchor);
      el.appendChild(link);
    }

    selectImage(startPage);
  }

  el.appendChild(citeDetails);
  return el;
}

// ----- Search execution & pagination ("Show 10 more") -----------------------

function updateShowMoreButton() {
  if (!elements.showMoreWrap || !elements.showMoreBtn) return;
  if (!activeSearch) {
    elements.showMoreWrap.hidden = true;
    return;
  }
  const { ranked, shownCount } = activeSearch;
  const remaining = ranked.length - shownCount;
  if (remaining <= 0) {
    elements.showMoreWrap.hidden = true;
    return;
  }
  const step = Math.min(DEFAULT_PAGE_SIZE, remaining);
  elements.showMoreBtn.textContent = `Show ${step} more (showing ${shownCount} of ${ranked.length})`;
  elements.showMoreBtn.disabled = false;
  elements.showMoreWrap.hidden = false;
}

function updateSearchResultStatus() {
  if (!activeSearch) return;
  const { query, scope, ranked, shownCount } = activeSearch;
  const scopeNote = scope === 'all' ? '' : ` in ${scopeDisplayName(scope)}`;
  const text = ranked.length === shownCount
    ? `${ranked.length} result${ranked.length === 1 ? '' : 's'}${scopeNote}.`
    : `Showing ${shownCount} of ${ranked.length} results${scopeNote}.`;

  setStatus(text, null, [
    {
      label: 'Copy search link',
      title: 'Share a link that pre-fills this search and asks the recipient to click Run',
      onClick: (btn) => copyTextWithFeedback(queryShareUrl(query, scope, shownCount, false), btn, 'Copied'),
    },
    {
      label: 'Copy auto-run link',
      title: 'Share a link that runs automatically on desktop (mobile still asks before downloading the index)',
      onClick: (btn) => copyTextWithFeedback(queryShareUrl(query, scope, shownCount, true), btn, 'Copied'),
    },
  ]);
}

async function runSearch(opts = {}) {
  const q = (opts.query !== undefined ? opts.query : (elements.query?.value || '')).trim();
  const scope = opts.scope || getSelectedScope();
  const limit = Number.isInteger(opts.limit) && opts.limit >= 1
    ? Math.min(MAX_DISPLAY_RESULTS, opts.limit)
    : DEFAULT_PAGE_SIZE;
  const pushHistory = opts.pushHistory !== false;

  const generation = ++searchGeneration;
  if (opts.bumpNav !== false) navGeneration += 1;
  activeSearch = null;
  pendingSearchQuery = null;
  if (elements.showMoreWrap) elements.showMoreWrap.hidden = true;
  if (elements.sharedBanner) elements.sharedBanner.hidden = true;
  if (elements.recordBanner) elements.recordBanner.hidden = true;

  if (elements.results?.contains(document.activeElement)) {
    elements.query?.focus();
  }
  if (elements.results) elements.results.innerHTML = '';

  if (!q) {
    setDocumentTitle('');
    setStatus('Enter a topic, question, or concern to search the emails.', 'info');
    elements.query?.focus();
    return;
  }
  if (q.length > MAX_QUERY_LEN) {
    setStatus(`Query is too long (${q.length} characters; the limit is ${MAX_QUERY_LEN}).`, 'warning');
    return;
  }

  pendingSearchQuery = q;
  if (elements.query) elements.query.value = q;
  setSelectedScope(scope);
  // Keep ordinary searches out of document.title so queries are not written
  // into browser history titles.
  setDocumentTitle('');

  // Ordinary searches stay out of the URL bar by default (privacy-first),
  // while still pushing clean History state so Back/Forward replays from cache.
  if (pushHistory) {
    const clean = cleanHomeUrl();
    history.pushState({ kind: 'search', query: q, scope, limit }, '', clean);
    lastHandledNavKey = currentNavKey();
  }

  try {
    const rawRanked = await executeSearchPipeline(q, scope, generation);
    if (generation !== searchGeneration || rawRanked === null) return;
    const ranked = rawRanked.slice(0, MAX_DISPLAY_RESULTS);
    if (!ranked.length) {
      pendingSearchQuery = null;
      setStatus(`No results found in ${scopeDisplayName(scope)}.`, 'info');
      return;
    }

    const initialCount = Math.min(limit, ranked.length);
    setStatus('Loading results…', 'info');
    const slice = ranked.slice(0, initialCount);
    const docs = await fetchMetaBatch(slice.map((item) => item.row));
    if (generation !== searchGeneration) return;

    pendingSearchQuery = null;
    activeSearch = { query: q, scope, ranked, shownCount: initialCount, generation };
    const highlightTerms = extractHighlightTerms(q);
    const frag = document.createDocumentFragment();

    if (ranked[0].score < WEAK_MATCH_THRESHOLD) {
      const weak = document.createElement('p');
      weak.className = 'weak-match-banner';
      weak.textContent = 'Weak matches — semantic similarity is relatively low for this query. The topic may have limited coverage in these releases, or try describing it in more concrete everyday language.';
      frag.appendChild(weak);
    }

    docs.forEach((doc, i) => {
      frag.appendChild(renderResult(doc, slice[i].extraCopies, {
        highlightTerms,
        eagerImage: i === 0,
      }));
    });
    elements.results.appendChild(frag);
    updateSearchResultStatus();
    updateShowMoreButton();
  } catch (e) {
    console.error(e);
    if (generation !== searchGeneration) return;
    pendingSearchQuery = null;
    const level = e instanceof RateLimitError ? 'warning' : 'error';
    setStatus(friendlyErrorMessage(e), level, [
      {
        label: 'Retry',
        onClick: () => runSearch({ query: q, scope, limit, pushHistory: false }),
      },
    ]);
  }
}

async function showMoreResults() {
  if (!activeSearch || !elements.showMoreBtn || !elements.results) return;
  const { query, scope, ranked, shownCount, generation } = activeSearch;
  if (shownCount >= ranked.length) return;

  const nextEnd = Math.min(ranked.length, shownCount + DEFAULT_PAGE_SIZE);
  elements.showMoreBtn.disabled = true;
  elements.showMoreBtn.textContent = 'Loading more results…';
  try {
    const slice = ranked.slice(shownCount, nextEnd);
    const docs = await fetchMetaBatch(slice.map((item) => item.row));
    if (generation !== searchGeneration || !activeSearch) return;

    const highlightTerms = extractHighlightTerms(query);
    const frag = document.createDocumentFragment();
    docs.forEach((doc, i) => {
      frag.appendChild(renderResult(doc, slice[i].extraCopies, {
        highlightTerms,
        eagerImage: i === 0,
      }));
    });
    elements.results.appendChild(frag);
    activeSearch.shownCount = nextEnd;

    // Keep current History entry limit in sync for Back/Forward
    if (history.state?.kind === 'search') {
      history.replaceState({ kind: 'search', query, scope, limit: nextEnd }, '', location.href);
    }
    updateSearchResultStatus();
    updateShowMoreButton();
  } catch (e) {
    console.error(e);
    if (generation !== searchGeneration) return;
    elements.showMoreBtn.disabled = false;
    updateShowMoreButton();
    setStatus(friendlyErrorMessage(e), 'error', [
      { label: 'Retry', onClick: () => showMoreResults() },
    ]);
  }
}

// ----- Mobile / slow-connection gate & index lifecycle ----------------------

const DEFAULT_GATE_TITLE = 'Start the full search';
const DEFAULT_GATE_COPY = 'The search index covers all 120,615 emails (118,125 State of Michigan and 2,490 EPA Region 5) and downloads about 24 MB to this browser. Once loaded, your browser reuses its saved copy on future visits when storage is available.';
const DEFAULT_START_LABEL = 'Load search index (~24 MB)';

function currentStartLabel() {
  return pendingSharedSearch ? 'Load index (~24 MB) & run search' : DEFAULT_START_LABEL;
}

function setStartButtonLoading(loading) {
  if (!elements.startSearch) return;
  elements.startSearch.disabled = loading;
  elements.startSearch.textContent = loading ? 'Downloading index…' : currentStartLabel();
  elements.startSearch.classList.toggle('is-loading', loading);
  if (loading) {
    elements.startSearch.setAttribute('aria-busy', 'true');
  } else {
    elements.startSearch.removeAttribute('aria-busy');
  }
}

function configureGateForSharedSearch(shared) {
  if (!shared) {
    if (elements.indexGateTitle) elements.indexGateTitle.textContent = DEFAULT_GATE_TITLE;
    if (elements.indexGateCopy) elements.indexGateCopy.textContent = DEFAULT_GATE_COPY;
    if (elements.startSearch) elements.startSearch.textContent = DEFAULT_START_LABEL;
    return;
  }
  const scopePart = shared.scope === 'all' ? '' : ` in ${scopeDisplayName(shared.scope)}`;
  if (elements.indexGateTitle) elements.indexGateTitle.textContent = 'Run shared search';
  if (elements.indexGateCopy) {
    elements.indexGateCopy.textContent = `Shared query: “${shared.q}”${scopePart}. Loading the full search index downloads about 24 MB to this browser (reused on future visits).`;
  }
  if (elements.startSearch) elements.startSearch.textContent = 'Load index (~24 MB) & run search';
}

function startIndex(opts = {}) {
  const fromCache = typeof opts === 'boolean' ? opts : Boolean(opts.fromCache);
  const cacheOnly = typeof opts === 'object' && opts !== null ? Boolean(opts.cacheOnly) : false;
  if (indexReady) return indexReady;
  setStartButtonLoading(true);
  indexReady = initIndex({ fromCache, cacheOnly })
    .then(() => {
      setSearchEnabled(true);
      setStartButtonLoading(false);
      if (elements.indexGate) elements.indexGate.hidden = true;
      if (elements.form) elements.form.hidden = false;
      syncSkipLinkTarget();
    })
    .catch((e) => {
      indexReady = null;
      setStartButtonLoading(false);
      if (e instanceof CacheMissError) {
        configureGateForSharedSearch(pendingSharedSearch);
        if (elements.indexGate) elements.indexGate.hidden = false;
        if (elements.form) elements.form.hidden = true;
        if (elements.sharedBanner) elements.sharedBanner.hidden = true;
        syncSkipLinkTarget();
        setStatus(
          pendingSharedSearch
            ? 'Shared search ready — choose when to download the ~24 MB index.'
            : 'The full search is ready to download when you choose.',
          'info',
        );
        throw e;
      }
      console.error(e);
      if (elements.indexGate) elements.indexGate.hidden = false;
      if (elements.form) elements.form.hidden = true;
      syncSkipLinkTarget();
      setStatus(`Failed to initialize search engine: ${friendlyErrorMessage(e)}`, 'error', [
        { label: 'Retry', onClick: () => startIndex({ fromCache: false, cacheOnly: false }).catch(() => {}) },
      ]);
      throw e;
    });
  return indexReady;
}

const connection = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
const effectiveType = String(connection?.effectiveType || '');
const shouldAskBeforeDownload = (
  window.matchMedia('(max-width: 720px)').matches
  || connection?.saveData === true
  || effectiveType === 'slow-2g'
  || effectiveType === '2g'
  || effectiveType === '3g'
);

// ----- Lightweight record permalink view ------------------------------------

async function loadRecordPermalink(params, pushHistory = false) {
  const generation = ++searchGeneration;
  const myNavGen = ++navGeneration;
  activeSearch = null;
  pendingSearchQuery = null;
  pendingSharedSearch = null;
  if (elements.showMoreWrap) elements.showMoreWrap.hidden = true;
  if (elements.sharedBanner) elements.sharedBanner.hidden = true;
  if (elements.indexGate) elements.indexGate.hidden = true;
  if (elements.form) elements.form.hidden = true;
  if (elements.results) elements.results.innerHTML = '';
  syncSkipLinkTarget();

  const uid = (params.get('uid') || '').trim();
  const rawDoc = params.get('doc');
  const scanParam = params.get('scan');
  const rawPage = params.get('p');
  const legacyPage = rawPage !== null && /^\d+$/.test(rawPage) ? Number(rawPage) : undefined;

  setStatus('Loading shared FOIA record…', 'info');

  try {
    let resolved = null;
    let effectiveUid = uid;

    if (effectiveUid) {
      resolved = await fetchDocByUid(effectiveUid);
    } else if (rawDoc !== null && /^\d+$/.test(rawDoc)) {
      // Bare ?doc=N without uid MUST NEVER read v3.5 row N (row IDs shifted).
      // Recover uid via legacy v3.4 root artifacts when available, else refuse cleanly.
      const recoveredUid = await resolveLegacyRowToUid(Number(rawDoc));
      if (generation !== searchGeneration || myNavGen !== navGeneration) return;
      if (!recoveredUid) {
        if (elements.recordBanner) elements.recordBanner.hidden = false;
        if (elements.recordBannerCopy) {
          elements.recordBannerCopy.textContent = 'This legacy link is missing a record ID (?uid=) and cannot be safely resolved in the current index.';
        }
        syncSkipLinkTarget();
        setStatus('Legacy link is missing a record ID (?uid=). Please request a current permalink or search the collection below.', 'warning');
        setDocumentTitle('Legacy link unavailable');
        return;
      }
      effectiveUid = recoveredUid;
      resolved = await fetchDocByUid(effectiveUid);
    } else {
      throw new Error('This link is missing a valid record identifier.');
    }

    if (generation !== searchGeneration || myNavGen !== navGeneration) return;

    if (!resolved) {
      if (elements.recordBanner) elements.recordBanner.hidden = false;
      if (elements.recordBannerCopy) {
        elements.recordBannerCopy.textContent = 'This record was not found in the current email-only index (v3.5 removed non-email placeholder rows from earlier links).';
      }
      syncSkipLinkTarget();
      const fallback = effectiveUid ? archiveFallbackFromUid(effectiveUid) : null;
      const actions = [];
      if (fallback) {
        actions.push({
          label: fallback.label,
          onClick: () => window.open(fallback.href, '_blank', 'noopener'),
        });
      }
      setStatus('Could not find this record in the current index.', 'warning', actions);
      setDocumentTitle('Record not found');
      return;
    }

    const { doc } = resolved;
    const stems = parsePgTextArray(doc.image_lookup);
    let selectedScan = null;
    if (scanParam && stems.includes(scanParam)) {
      selectedScan = scanParam;
    } else if (Number.isInteger(legacyPage) && legacyPage > 0 && legacyPage < stems.length) {
      selectedScan = stems[legacyPage];
    }

    const canonicalRel = relativeRecordUrl(doc.uid, selectedScan);
    const stateObj = { kind: 'record', uid: doc.uid, scan: selectedScan };
    lastHandledNavKey = `${location.pathname}${canonicalRel.slice(location.pathname.length)}`;
    if (pushHistory) {
      history.pushState(stateObj, '', canonicalRel);
    } else {
      history.replaceState(stateObj, '', canonicalRel);
    }

    const subject = parsePgTextArray(doc.Subject).join(', ');
    setDocumentTitle(subject || doc.uid);

    // Prepare the "Search all 120,615 emails" banner while respecting the mobile gate
    const cached = await cachedIndexAvailable();
    if (generation !== searchGeneration || myNavGen !== navGeneration) return;
    if (elements.openFullSearch) {
      if (shouldAskBeforeDownload && !cached) {
        elements.openFullSearch.textContent = 'Load search index (~24 MB) to search all emails';
      } else {
        elements.openFullSearch.textContent = `Search all ${buildInfo.rows.toLocaleString('en-US')} emails`;
      }
    }
    if (elements.recordBannerCopy) {
      elements.recordBannerCopy.textContent = 'This record loaded directly without downloading the full search index. Want to search the full collection?';
    }
    if (elements.recordBanner) elements.recordBanner.hidden = false;
    syncSkipLinkTarget();

    setStatus('Showing a shared FOIA email record.', 'info');
    if (elements.results) {
      elements.results.appendChild(
        renderResult(doc, 0, {
          initialScan: selectedScan,
          initialPage: legacyPage,
          isRecordView: true,
          eagerImage: true,
        }),
      );
    }
  } catch (e) {
    console.error(e);
    if (generation !== searchGeneration || myNavGen !== navGeneration) return;
    if (elements.recordBanner) elements.recordBanner.hidden = false;
    syncSkipLinkTarget();
    setStatus(`Could not open the shared record: ${friendlyErrorMessage(e)}`, 'error', [
      { label: 'Retry', onClick: () => loadRecordPermalink(params, false) },
    ]);
  }
}

async function openFullSearchFromRecord() {
  navGeneration += 1;
  if (elements.recordBanner) elements.recordBanner.hidden = true;
  if (index) {
    if (elements.form) elements.form.hidden = false;
    setSearchEnabled(true);
    syncSkipLinkTarget();
    elements.query?.focus();
    return;
  }
  const cached = await cachedIndexAvailable();
  if (shouldAskBeforeDownload && !cached) {
    configureGateForSharedSearch(null);
    if (elements.indexGate) elements.indexGate.hidden = false;
    if (elements.form) elements.form.hidden = true;
    syncSkipLinkTarget();
    setStatus('The full search index is ready to download when you choose.', 'info');
    elements.startSearch?.focus();
    return;
  }
  if (elements.form) elements.form.hidden = false;
  syncSkipLinkTarget();
  try {
    await startIndex({ fromCache: cached, cacheOnly: shouldAskBeforeDownload });
    elements.query?.focus();
  } catch { /* startIndex already reported the error or displayed the mobile gate */ }
}

// ----- Shared query hash handling (#q=... & #q=...&run=1) -------------------

function isAutoRunEnvironmentAllowed() {
  return (
    window.self === window.top
    && !document.prerendering
    && document.visibilityState === 'visible'
  );
}

function showClickToRunBanner(shared) {
  const scopePart = shared.scope === 'all' ? '' : ` in ${scopeDisplayName(shared.scope)}`;
  if (elements.sharedBannerCopy) {
    elements.sharedBannerCopy.textContent = `Query: “${shared.q}”${scopePart}. Click below to run this search.`;
  }
  if (elements.sharedBanner) elements.sharedBanner.hidden = false;
  if (elements.runSharedSearch) elements.runSharedSearch.disabled = !index;
  if (index) {
    setStatus('Shared search ready. Click “Run shared search” to run it.', 'info');
  }
}

async function handleSharedQuery(shared) {
  const myNavGen = ++navGeneration;
  // Clear prior results/activeSearch immediately so scope changes during
  // preview never trigger an unintended search.
  searchGeneration += 1;
  activeSearch = null;
  pendingSearchQuery = null;
  pendingSharedSearch = shared;

  if (elements.results) elements.results.innerHTML = '';
  if (elements.showMoreWrap) elements.showMoreWrap.hidden = true;
  if (elements.recordBanner) elements.recordBanner.hidden = true;
  if (elements.query) elements.query.value = shared.q;
  setSelectedScope(shared.scope);
  setDocumentTitle('');

  const cached = await cachedIndexAvailable();
  if (myNavGen !== navGeneration) return;

  // Mobile / slow connection without cached index: never auto-download!
  if (shouldAskBeforeDownload && !cached) {
    history.replaceState(
      { kind: 'shared', q: shared.q, scope: shared.scope, limit: shared.limit, autoRun: false },
      '',
      location.href,
    );
    lastHandledNavKey = currentNavKey();
    configureGateForSharedSearch(shared);
    if (elements.indexGate) elements.indexGate.hidden = false;
    if (elements.form) elements.form.hidden = true;
    if (elements.sharedBanner) elements.sharedBanner.hidden = true;
    syncSkipLinkTarget();
    setStatus('Shared search ready — choose when to download the ~24 MB index.', 'info');
    return;
  }

  // Desktop (or cached mobile): prepare the index.
  if (elements.form) elements.form.hidden = false;
  syncSkipLinkTarget();

  if (shared.autoRun && isAutoRunEnvironmentAllowed()) {
    if (elements.sharedBanner) elements.sharedBanner.hidden = true;
    try {
      await startIndex({ fromCache: cached, cacheOnly: shouldAskBeforeDownload });
      // Re-verify navigation & visibility guards AFTER async index load!
      if (myNavGen !== navGeneration) return;
      if (!isAutoRunEnvironmentAllowed()) {
        showClickToRunBanner(shared);
        return;
      }
      pendingSharedSearch = null;
      history.replaceState(
        { kind: 'search', query: shared.q, scope: shared.scope, limit: shared.limit },
        '',
        location.href,
      );
      lastHandledNavKey = currentNavKey();
      await runSearch({
        query: shared.q,
        scope: shared.scope,
        limit: shared.limit,
        pushHistory: false,
        bumpNav: false,
      });
    } catch { /* startIndex already reported the error or displayed the mobile gate */ }
    return;
  }

  // Click-to-run mode (#q=... without &run=1, or &run=1 blocked by iframe/visibility)
  history.replaceState(
    { kind: 'shared', q: shared.q, scope: shared.scope, limit: shared.limit, autoRun: false },
    '',
    location.href,
  );
  lastHandledNavKey = currentNavKey();
  showClickToRunBanner(shared);
  try {
    await startIndex({ fromCache: cached, cacheOnly: shouldAskBeforeDownload });
    if (myNavGen !== navGeneration) return;
    if (elements.runSharedSearch) elements.runSharedSearch.disabled = false;
    setStatus('Shared search ready. Click “Run shared search” to run it.', 'info');
  } catch { /* startIndex already reported the error or displayed the mobile gate */ }
}

// ----- Event listeners ------------------------------------------------------

elements.form?.addEventListener('submit', (e) => {
  e.preventDefault();
  pendingSharedSearch = null;
  runSearch();
});

suggestionButtons.forEach((btn) => {
  btn.addEventListener('click', () => {
    pendingSharedSearch = null;
    if (elements.query) elements.query.value = btn.dataset.q;
    runSearch();
  });
});

elements.scopeRadios.forEach((radio) => {
  radio.addEventListener('change', () => {
    // During a click-to-run shared preview or gated shared search, keep the
    // banner/gate scope text in sync without firing an unintended search.
    if (pendingSharedSearch) {
      pendingSharedSearch = { ...pendingSharedSearch, scope: getSelectedScope() };
      if (elements.sharedBanner && !elements.sharedBanner.hidden) {
        showClickToRunBanner(pendingSharedSearch);
      }
      if (elements.indexGate && !elements.indexGate.hidden) {
        configureGateForSharedSearch(pendingSharedSearch);
      }
      return;
    }
    const activeQ = activeSearch?.query || pendingSearchQuery;
    if (activeQ && index) {
      runSearch({
        query: activeQ,
        scope: getSelectedScope(),
        limit: DEFAULT_PAGE_SIZE,
      });
    }
  });
});

elements.startSearch?.addEventListener('click', async () => {
  const shared = pendingSharedSearch;
  const myNavGen = ++navGeneration;
  try {
    await startIndex(false);
    if (myNavGen !== navGeneration) return;
    if (shared) {
      pendingSharedSearch = null;
      configureGateForSharedSearch(null);
      await runSearch({
        query: shared.q,
        scope: shared.scope,
        limit: shared.limit,
        pushHistory: false,
        bumpNav: false,
      });
    } else {
      elements.query?.focus();
    }
  } catch { /* startIndex already reported the error */ }
});

elements.runSharedSearch?.addEventListener('click', () => {
  const limit = pendingSharedSearch?.limit || DEFAULT_PAGE_SIZE;
  const query = (elements.query?.value || '').trim() || pendingSharedSearch?.q || '';
  const scope = getSelectedScope();
  pendingSharedSearch = null;
  if (elements.sharedBanner) elements.sharedBanner.hidden = true;
  runSearch({
    query,
    scope,
    limit,
    pushHistory: true,
  });
});

elements.openFullSearch?.addEventListener('click', () => {
  openFullSearchFromRecord();
});

elements.showMoreBtn?.addEventListener('click', () => {
  showMoreResults();
});

// Single deduplicated route handler for popstate + hashchange so a hash
// navigation never triggers handleSharedQuery twice and pure DOM skip-link
// anchor hashes (#query, #index-gate, #results) never wipe search state.
function handleRouteEvent(source, state) {
  const hashStr = location.hash || '';
  if (hashStr && !parseHashQuery(hashStr)) {
    return;
  }

  if (source === 'popstate' && state?.kind === 'search') {
    lastHandledNavKey = currentNavKey();
    navGeneration += 1;
    pendingSharedSearch = null;
    if (elements.recordBanner) elements.recordBanner.hidden = true;
    if (elements.sharedBanner) elements.sharedBanner.hidden = true;
    if (elements.form) elements.form.hidden = false;
    syncSkipLinkTarget();

    // Guard against hidden-tab popstate firing unsolicited network fetches.
    if (document.visibilityState !== 'visible') {
      searchGeneration += 1;
      activeSearch = null;
      pendingSearchQuery = null;
      if (elements.results) elements.results.innerHTML = '';
      if (elements.showMoreWrap) elements.showMoreWrap.hidden = true;
      const deferred = {
        q: state.query,
        scope: state.scope || 'all',
        limit: state.limit || DEFAULT_PAGE_SIZE,
        autoRun: false,
      };
      pendingSharedSearch = deferred;
      if (elements.query) elements.query.value = deferred.q;
      setSelectedScope(deferred.scope);
      showClickToRunBanner(deferred);
      return;
    }

    runSearch({
      query: state.query,
      scope: state.scope || 'all',
      limit: state.limit || DEFAULT_PAGE_SIZE,
      pushHistory: false,
      bumpNav: false,
    });
    return;
  }

  if (source === 'popstate' && state?.kind === 'shared') {
    lastHandledNavKey = currentNavKey();
    handleSharedQuery({
      q: state.q,
      scope: state.scope || 'all',
      limit: state.limit || DEFAULT_PAGE_SIZE,
      autoRun: false,
    });
    return;
  }

  const navKey = currentNavKey();
  if (navKey === lastHandledNavKey) return;
  lastHandledNavKey = navKey;

  const params = new URLSearchParams(location.search);
  if (params.has('uid') || params.has('doc')) {
    loadRecordPermalink(params, false);
    return;
  }

  const hashShared = parseHashQuery(location.hash);
  if (hashShared) {
    handleSharedQuery(hashShared);
    return;
  }

  // Returned to blank home state
  navGeneration += 1;
  searchGeneration += 1;
  activeSearch = null;
  pendingSearchQuery = null;
  pendingSharedSearch = null;
  if (elements.results) elements.results.innerHTML = '';
  if (elements.showMoreWrap) elements.showMoreWrap.hidden = true;
  if (elements.sharedBanner) elements.sharedBanner.hidden = true;
  if (elements.recordBanner) elements.recordBanner.hidden = true;
  setDocumentTitle('');
  if (index) {
    if (elements.form) elements.form.hidden = false;
    setStatus('', null);
  }
  syncSkipLinkTarget();
}

window.addEventListener('popstate', (e) => handleRouteEvent('popstate', e.state));
window.addEventListener('hashchange', () => handleRouteEvent('hashchange', null));

// ----- Initial boot sequence ------------------------------------------------

setSearchEnabled(false);

async function bootstrap() {
  lastHandledNavKey = `${location.pathname}${location.search}${location.hash}`;
  await removeOutdatedIndexCaches();

  // 1. Lightweight record permalinks (?uid= or legacy ?doc=&uid=) MUST run
  //    BEFORE startIndex() so they download ~1–3 KB and zero index/embed!
  const params = new URLSearchParams(location.search);
  if (params.has('uid') || params.has('doc')) {
    await loadRecordPermalink(params, false);
    return;
  }

  // 2. Shared query fragments (#q=… or #q=…&run=1)
  const hashShared = parseHashQuery(location.hash);
  if (hashShared) {
    await handleSharedQuery(hashShared);
    return;
  }

  // 3. Normal landing page: desktop auto-loads index; mobile/Save-Data/slow
  //    connections reuse Cache Storage if present (strictly cache-only!) or show opt-in gate.
  if (!shouldAskBeforeDownload) {
    if (elements.form) elements.form.hidden = false;
    syncSkipLinkTarget();
    await startIndex({ fromCache: false, cacheOnly: false });
    return;
  }

  if (await cachedIndexAvailable()) {
    await startIndex({ fromCache: true, cacheOnly: true });
    return;
  }

  configureGateForSharedSearch(null);
  if (elements.indexGate) elements.indexGate.hidden = false;
  if (elements.form) elements.form.hidden = true;
  syncSkipLinkTarget();
  setStatus('The full search is ready to download when you choose.', 'info');
}

bootstrap().catch(() => { /* individual handlers already reported errors */ });
