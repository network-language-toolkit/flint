// flint-artifacts — read-only R2 proxy for Flint Search artifacts (v3.4 + v3.5).
//
// Serves GET/HEAD (with Range support) for an allowlisted set of artifact
// objects from the flint-v3-artifacts bucket, plus v3.5 helper routes:
//   - /v3.5-120615/doc/<uid>              — 1-RTT single-record lookup
//   - /v3.5-120615/batch-vectors?r=a,b,…  — coalesced float32 vector batch (<=40 rows)
//   - /v3.5-120615/batch-meta?r=a,b,…     — coalesced metadata JSON batch (<=20 rows)
// Exists because the artifacts need a public HTTPS origin with CORS + ranged
// GETs; a Worker with an R2 binding provides that without r2.dev rate limits
// and with in-datacenter (free-egress) reads.

// Legacy unversioned v3.4 artifact keys (kept so cached v3.4 browsers and
// legacy links continue to work seamlessly).
const ALLOWED_KEYS = new Set([
  "manifest.json",
  "uint2_codes.bin",
  "uint2_centers.f32",
  "dup_group.u32",
  "meta_offsets.u64",
  "meta.jsonl",
  "queries_f32.bin",
  "vectors_f32_00.bin",
  "vectors_f32_01.bin",
  "vectors_f32_02.bin",
  "vectors_f32_03.bin",
  "vectors_f32_04.bin",
]);

const V35_BUILD = "v3.5-120615";
const V35_PREFIX = `${V35_BUILD}/`;
const V35_DOC_PREFIX = `${V35_PREFIX}doc/`;
const V35_BATCH_VECTORS_PATH = `${V35_PREFIX}batch-vectors`;
const V35_BATCH_META_PATH = `${V35_PREFIX}batch-meta`;
const V35_ALLOWED_KEYS = new Set([
  "manifest.json",
  "uint2_codes.bin",
  "uint2_centers.f32",
  "dup_group.u32",
  "meta_offsets.u64",
  "meta.jsonl",
  "uid_hash_index.bin",
  "queries_f32.bin",
  "suggested_queries.json",
  "vectors_f32_00.bin",
  "vectors_f32_01.bin",
]);

// v3.5-120615 corpus & batch bounds (kept strictly under the Cloudflare Workers
// Free-tier 50 subrequests/invocation limit: <=40 R2 reads per batch call).
const V35_ROWS = 120615;
const V35_VEC_SHARD_ROWS = 65536;
const V35_VEC_BYTES = 4096; // 1024 x float32
const MAX_BATCH_VECTORS = 40;
const MAX_BATCH_META = 20;

// uid_hash_index.bin layout: 4,097 x little-endian uint32 bucket offsets
// (16,388 bytes) followed by 12-byte entries (<u64 h64_le, <u32 row).
const HASH_HEADER_BYTES = 4097 * 4;
const HASH_ENTRY_BYTES = 12;
const UID_PATTERN = /^[A-Za-z0-9._\- ]{1,160}$/;
const ROW_TOKEN_PATTERN = /^(?:0|[1-9][0-9]{0,6})$/;
const IMMUTABLE_CACHE_CONTROL = "public, max-age=31536000, immutable";

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

function corsHeaders(origin) {
  return {
    "Access-Control-Allow-Origin": origin,
    "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
    "Access-Control-Allow-Headers": "Range, Content-Type",
    "Access-Control-Expose-Headers":
      "X-Flint-Build, X-Flint-Row, Content-Range, Content-Length, Content-Encoding, ETag",
    "Access-Control-Max-Age": "86400",
    // ACAO varies with the request Origin; keep intermediaries honest.
    "Vary": "Origin",
  };
}

function docJsonResponse(payload, status, origin, isHead) {
  const bodyBytes = textEncoder.encode(JSON.stringify(payload));
  const headers = new Headers(corsHeaders(origin));
  headers.set("Content-Type", "application/json; charset=utf-8");
  headers.set("Content-Length", String(bodyBytes.byteLength));
  headers.set("X-Flint-Build", V35_BUILD);
  return new Response(isHead ? null : bodyBytes, { status, headers });
}

function isAsciiWhitespace(b) {
  return b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d;
}

function trimAsciiWhitespace(bytes) {
  let start = 0;
  let end = bytes.byteLength;
  while (start < end && isAsciiWhitespace(bytes[start])) start++;
  while (end > start && isAsciiWhitespace(bytes[end - 1])) end--;
  return bytes.subarray(start, end);
}

function parseRowList(rawParam, maxCount) {
  if (typeof rawParam !== "string" || rawParam.length === 0) return null;
  const parts = rawParam.split(",");
  if (parts.length < 1 || parts.length > maxCount) return null;
  const rows = new Array(parts.length);
  for (let i = 0; i < parts.length; i++) {
    const token = parts[i];
    if (!ROW_TOKEN_PATTERN.test(token)) return null;
    const row = Number(token);
    if (!Number.isSafeInteger(row) || row < 0 || row >= V35_ROWS) return null;
    rows[i] = row;
  }
  return rows;
}

async function handleBatchVectors(request, env, origin, url) {
  const isHead = request.method === "HEAD";
  const rows = parseRowList(url.searchParams.get("r"), MAX_BATCH_VECTORS);
  if (rows === null) {
    return docJsonResponse({ error: "invalid_rows" }, 400, origin, isHead);
  }

  const outBytes = rows.length * V35_VEC_BYTES;
  if (isHead) {
    const shards = [...new Set(rows.map((row) => Math.floor(row / V35_VEC_SHARD_ROWS)))];
    const heads = await Promise.all(
      shards.map((shard) =>
        env.ARTIFACTS.head(`${V35_PREFIX}vectors_f32_${String(shard).padStart(2, "0")}.bin`),
      ),
    );
    if (heads.some((h) => h === null)) {
      return docJsonResponse({ error: "index_unavailable" }, 503, origin, true);
    }
    const headers = new Headers(corsHeaders(origin));
    headers.set("Content-Type", "application/octet-stream");
    headers.set("Content-Length", String(outBytes));
    headers.set("X-Flint-Build", V35_BUILD);
    headers.set("Cache-Control", IMMUTABLE_CACHE_CONTROL);
    return new Response(null, { status: 200, headers });
  }

  const items = rows.map((row, origIdx) => ({
    origIdx,
    row,
    shard: Math.floor(row / V35_VEC_SHARD_ROWS),
    local: row % V35_VEC_SHARD_ROWS,
  }));
  items.sort((a, b) => a.row - b.row);

  // Coalesce consecutive rows in the same shard when gap <= 2 rows (8 KB) and
  // total span <= 16 rows (64 KB). Guarantees <= 40 R2 calls even in worst case.
  const runs = [];
  for (const item of items) {
    const prev = runs[runs.length - 1];
    if (
      prev &&
      prev.shard === item.shard &&
      item.local - prev.endLocal <= 3 &&
      item.local - prev.startLocal + 1 <= 16
    ) {
      if (item.local > prev.endLocal) prev.endLocal = item.local;
      prev.items.push(item);
    } else {
      runs.push({
        shard: item.shard,
        startLocal: item.local,
        endLocal: item.local,
        items: [item],
      });
    }
  }

  const runResults = await Promise.all(
    runs.map(async (run) => {
      const length = (run.endLocal - run.startLocal + 1) * V35_VEC_BYTES;
      const key = `${V35_PREFIX}vectors_f32_${String(run.shard).padStart(2, "0")}.bin`;
      const obj = await env.ARTIFACTS.get(key, {
        range: { offset: run.startLocal * V35_VEC_BYTES, length },
      });
      if (obj === null) return null;
      const buf = new Uint8Array(await obj.arrayBuffer());
      if (buf.byteLength !== length) return null;
      return { run, buf };
    }),
  );

  if (runResults.some((res) => res === null)) {
    return docJsonResponse({ error: "index_unavailable" }, 503, origin, false);
  }

  const out = new Uint8Array(outBytes);
  for (const { run, buf } of runResults) {
    for (const item of run.items) {
      const srcStart = (item.local - run.startLocal) * V35_VEC_BYTES;
      out.set(buf.subarray(srcStart, srcStart + V35_VEC_BYTES), item.origIdx * V35_VEC_BYTES);
    }
  }

  const headers = new Headers(corsHeaders(origin));
  headers.set("Content-Type", "application/octet-stream");
  headers.set("Content-Length", String(out.byteLength));
  headers.set("X-Flint-Build", V35_BUILD);
  headers.set("Cache-Control", IMMUTABLE_CACHE_CONTROL);
  return new Response(out, { status: 200, headers });
}

async function handleBatchMeta(request, env, origin, url) {
  const isHead = request.method === "HEAD";
  const rows = parseRowList(url.searchParams.get("r"), MAX_BATCH_META);
  if (rows === null) {
    return docJsonResponse({ error: "invalid_rows" }, 400, origin, isHead);
  }

  // Deduplicate for R2 reads while preserving exact requested order in output.
  // Phase 1 (<=20 R2 reads) + Phase 2 (<=20 R2 reads) = <=40 R2 reads (<50 limit).
  const uniqueRows = [...new Set(rows)].sort((a, b) => a - b);
  const offsetRuns = [];
  for (const row of uniqueRows) {
    const prev = offsetRuns[offsetRuns.length - 1];
    if (prev && row - prev.endRow <= 16 && row - prev.startRow + 1 <= 16) {
      prev.endRow = row;
      prev.rows.push(row);
    } else {
      offsetRuns.push({ startRow: row, endRow: row, rows: [row] });
    }
  }

  const offsetsKey = `${V35_PREFIX}meta_offsets.u64`;
  const offsetResults = await Promise.all(
    offsetRuns.map(async (run) => {
      const length = (run.endRow - run.startRow + 2) * 8;
      const obj = await env.ARTIFACTS.get(offsetsKey, {
        range: { offset: run.startRow * 8, length },
      });
      if (obj === null) return null;
      const buf = await obj.arrayBuffer();
      if (buf.byteLength !== length) return null;
      return { run, view: new DataView(buf) };
    }),
  );

  const rowOffsets = new Map();
  for (const res of offsetResults) {
    if (res === null) {
      return docJsonResponse({ error: "index_unavailable" }, 503, origin, isHead);
    }
    for (const row of res.run.rows) {
      const pos = (row - res.run.startRow) * 8;
      const startOff = Number(res.view.getBigUint64(pos, true));
      const endOff = Number(res.view.getBigUint64(pos + 8, true));
      if (!Number.isSafeInteger(startOff) || !Number.isSafeInteger(endOff) || endOff <= startOff) {
        return docJsonResponse({ error: "corrupt_metadata" }, 500, origin, isHead);
      }
      rowOffsets.set(row, { startOff, length: endOff - startOff });
    }
  }

  const metaKey = `${V35_PREFIX}meta.jsonl`;
  const metaResults = await Promise.all(
    uniqueRows.map(async (row) => {
      const { startOff, length } = rowOffsets.get(row);
      const obj = await env.ARTIFACTS.get(metaKey, {
        range: { offset: startOff, length },
      });
      if (obj === null) return { row, error: 503 };
      const raw = new Uint8Array(await obj.arrayBuffer());
      if (raw.byteLength !== length) return { row, error: 503 };
      const trimmed = trimAsciiWhitespace(raw);
      if (
        trimmed.byteLength < 2 ||
        trimmed[0] !== 0x7b || // '{'
        trimmed[trimmed.byteLength - 1] !== 0x7d // '}'
      ) {
        return { row, error: 500 };
      }
      return { row, slice: trimmed };
    }),
  );

  const slicesByRow = new Map();
  for (const res of metaResults) {
    if (res.error === 503) {
      return docJsonResponse({ error: "index_unavailable" }, 503, origin, isHead);
    }
    if (res.error === 500) {
      return docJsonResponse({ error: "corrupt_metadata" }, 500, origin, isHead);
    }
    slicesByRow.set(res.row, res.slice);
  }

  // Concatenate valid JSON object slices directly into a JSON array without
  // JSON.parse/JSON.stringify overhead on the Worker.
  let totalBytes = 2 + (rows.length - 1);
  for (const row of rows) {
    totalBytes += slicesByRow.get(row).byteLength;
  }
  const out = new Uint8Array(totalBytes);
  let cursor = 0;
  out[cursor++] = 0x5b; // '['
  for (let i = 0; i < rows.length; i++) {
    if (i > 0) out[cursor++] = 0x2c; // ','
    const slice = slicesByRow.get(rows[i]);
    out.set(slice, cursor);
    cursor += slice.byteLength;
  }
  out[cursor++] = 0x5d; // ']'

  const headers = new Headers(corsHeaders(origin));
  headers.set("Content-Type", "application/json; charset=utf-8");
  headers.set("Content-Length", String(out.byteLength));
  headers.set("X-Flint-Build", V35_BUILD);
  headers.set("Cache-Control", IMMUTABLE_CACHE_CONTROL);
  return new Response(isHead ? null : out, { status: 200, headers });
}

async function handleDocLookup(request, env, origin, encodedUid) {
  const isHead = request.method === "HEAD";
  let uid;
  try {
    uid = decodeURIComponent(encodedUid);
  } catch {
    return docJsonResponse({ error: "invalid_uid" }, 400, origin, isHead);
  }
  if (!UID_PATTERN.test(uid)) {
    return docJsonResponse({ error: "invalid_uid" }, 400, origin, isHead);
  }

  const digestBuf = await crypto.subtle.digest("SHA-256", textEncoder.encode(uid));
  const digest = new Uint8Array(digestBuf);
  const bucket = (digest[0] << 4) | (digest[1] >> 4);
  const h64 = new DataView(digestBuf).getBigUint64(0, true);

  const hashIndexKey = `${V35_PREFIX}uid_hash_index.bin`;
  const hdrObj = await env.ARTIFACTS.get(hashIndexKey, {
    range: { offset: bucket * 4, length: 8 },
  });
  if (hdrObj === null) {
    return docJsonResponse({ error: "index_unavailable" }, 503, origin, isHead);
  }
  const hdrBuf = await hdrObj.arrayBuffer();
  if (hdrBuf.byteLength !== 8) {
    return docJsonResponse({ error: "index_unavailable" }, 503, origin, isHead);
  }
  const hdrView = new DataView(hdrBuf);
  const startIdx = hdrView.getUint32(0, true);
  const endIdx = hdrView.getUint32(4, true);
  if (endIdx <= startIdx) {
    return docJsonResponse({ error: "not_found" }, 404, origin, isHead);
  }

  const count = endIdx - startIdx;
  const bodyLength = count * HASH_ENTRY_BYTES;
  const bodyObj = await env.ARTIFACTS.get(hashIndexKey, {
    range: { offset: HASH_HEADER_BYTES + startIdx * HASH_ENTRY_BYTES, length: bodyLength },
  });
  if (bodyObj === null) {
    return docJsonResponse({ error: "index_unavailable" }, 503, origin, isHead);
  }
  const bodyBuf = await bodyObj.arrayBuffer();
  if (bodyBuf.byteLength !== bodyLength) {
    return docJsonResponse({ error: "index_unavailable" }, 503, origin, isHead);
  }

  // Bucket entries are sorted ascending by h64; binary search to the lower bound
  // and collect every row matching h64 to handle any 64-bit hash collision.
  const bodyView = new DataView(bodyBuf);
  let lo = 0;
  let hi = count;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    const midH64 = bodyView.getBigUint64(mid * HASH_ENTRY_BYTES, true);
    if (midH64 < h64) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  const candidateRows = [];
  for (let i = lo; i < count; i++) {
    if (bodyView.getBigUint64(i * HASH_ENTRY_BYTES, true) !== h64) break;
    candidateRows.push(bodyView.getUint32(i * HASH_ENTRY_BYTES + 8, true));
  }
  if (candidateRows.length === 0) {
    return docJsonResponse({ error: "not_found" }, 404, origin, isHead);
  }

  const offsetsKey = `${V35_PREFIX}meta_offsets.u64`;
  const metaKey = `${V35_PREFIX}meta.jsonl`;

  for (const row of candidateRows) {
    const offObj = await env.ARTIFACTS.get(offsetsKey, {
      range: { offset: row * 8, length: 16 },
    });
    if (offObj === null) {
      return docJsonResponse({ error: "index_unavailable" }, 503, origin, isHead);
    }
    const offBuf = await offObj.arrayBuffer();
    if (offBuf.byteLength !== 16) continue;
    const offView = new DataView(offBuf);
    const startOff = Number(offView.getBigUint64(0, true));
    const endOff = Number(offView.getBigUint64(8, true));
    if (!Number.isSafeInteger(startOff) || !Number.isSafeInteger(endOff) || endOff <= startOff) {
      continue;
    }

    const metaLength = endOff - startOff;
    const metaObj = await env.ARTIFACTS.get(metaKey, {
      range: { offset: startOff, length: metaLength },
    });
    if (metaObj === null) {
      return docJsonResponse({ error: "index_unavailable" }, 503, origin, isHead);
    }
    const rawBytes = new Uint8Array(await metaObj.arrayBuffer());
    if (rawBytes.byteLength !== metaLength) continue;

    const jsonBytes = trimAsciiWhitespace(rawBytes);

    let doc;
    try {
      doc = JSON.parse(textDecoder.decode(jsonBytes));
    } catch {
      continue;
    }

    if (doc && doc.uid === uid) {
      const headers = new Headers(corsHeaders(origin));
      headers.set("Content-Type", "application/json; charset=utf-8");
      headers.set("Content-Length", String(jsonBytes.byteLength));
      headers.set("X-Flint-Build", V35_BUILD);
      headers.set("X-Flint-Row", String(row));
      headers.set("Cache-Control", IMMUTABLE_CACHE_CONTROL);
      return new Response(isHead ? null : jsonBytes, { status: 200, headers });
    }
  }

  return docJsonResponse({ error: "not_found" }, 404, origin, isHead);
}

export default {
  async fetch(request, env) {
    const allowlist = (env.ALLOWED_ORIGIN || "*")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const requestOrigin = request.headers.get("Origin") || "";
    let origin;
    if (allowlist.includes("*")) {
      origin = "*";
    } else if (allowlist.includes(requestOrigin)) {
      origin = requestOrigin;
    } else if (!requestOrigin) {
      // Non-browser client (curl, monitoring): no CORS needed.
      origin = allowlist[0];
    } else {
      return new Response(JSON.stringify({ error: "origin_not_allowed" }), {
        status: 403,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders(origin) });
    }
    if (request.method !== "GET" && request.method !== "HEAD") {
      return new Response("method not allowed", { status: 405, headers: corsHeaders(origin) });
    }

    const url = new URL(request.url);
    const rawPath = url.pathname.replace(/^\/+/, "");
    if (rawPath.startsWith(V35_DOC_PREFIX)) {
      return handleDocLookup(request, env, origin, rawPath.slice(V35_DOC_PREFIX.length));
    }
    if (rawPath === V35_BATCH_VECTORS_PATH) {
      return handleBatchVectors(request, env, origin, url);
    }
    if (rawPath === V35_BATCH_META_PATH) {
      return handleBatchMeta(request, env, origin, url);
    }

    let key;
    try {
      key = decodeURIComponent(rawPath);
    } catch {
      return new Response("bad request", { status: 400, headers: corsHeaders(origin) });
    }

    let buildId = null;
    if (key.startsWith(V35_PREFIX)) {
      buildId = V35_BUILD;
      const subKey = key.slice(V35_PREFIX.length);
      if (!V35_ALLOWED_KEYS.has(subKey)) {
        const notFoundHeaders = new Headers(corsHeaders(origin));
        notFoundHeaders.set("X-Flint-Build", buildId);
        return new Response("not found", { status: 404, headers: notFoundHeaders });
      }
    } else if (!ALLOWED_KEYS.has(key)) {
      return new Response("not found", { status: 404, headers: corsHeaders(origin) });
    }

    const object = await env.ARTIFACTS.get(key, {
      range: request.headers,
      onlyIf: request.headers,
    });
    if (object === null) {
      const notFoundHeaders = new Headers(corsHeaders(origin));
      if (buildId) notFoundHeaders.set("X-Flint-Build", buildId);
      return new Response("not found", { status: 404, headers: notFoundHeaders });
    }

    const headers = new Headers(corsHeaders(origin));
    object.writeHttpMetadata(headers);
    headers.set("Accept-Ranges", "bytes");
    headers.set("ETag", object.httpEtag);
    headers.set("Cache-Control", IMMUTABLE_CACHE_CONTROL);
    if (buildId) headers.set("X-Flint-Build", buildId);

    // A failed onlyIf precondition (e.g. If-None-Match matched) returns an
    // R2Object without a body; answer 304, not a 200 whose Content-Length
    // promises bytes that never come (browsers treat that as a truncated
    // response and can evict the good cache entry).
    if (request.method !== "HEAD" && !("body" in object)) {
      const notModifiedHeaders = new Headers(corsHeaders(origin));
      notModifiedHeaders.set("ETag", object.httpEtag);
      notModifiedHeaders.set("Cache-Control", IMMUTABLE_CACHE_CONTROL);
      if (buildId) notModifiedHeaders.set("X-Flint-Build", buildId);
      return new Response(null, { status: 304, headers: notModifiedHeaders });
    }

    let status = 200;
    if (request.headers.has("Range") && object.range) {
      // Normalize the three R2Range shapes ({offset,length} / {offset} /
      // {suffix}) so Content-Range never emits undefined/NaN.
      let offset = object.range.offset ?? 0;
      let length = object.range.length;
      if (object.range.suffix !== undefined) {
        length = Math.min(object.range.suffix, object.size);
        offset = object.size - length;
      }
      if (length === undefined) length = object.size - offset;
      headers.set("Content-Range", `bytes ${offset}-${offset + length - 1}/${object.size}`);
      headers.set("Content-Length", String(length));
      status = 206;
    } else {
      headers.set("Content-Length", String(object.size));
    }

    if (request.method === "HEAD") {
      return new Response(null, { status, headers });
    }
    // Pre-compressed objects (contentEncoding set at upload) must bypass the
    // runtime's automatic body encoding, or browsers receive raw compressed
    // bytes without a usable Content-Encoding header.
    const init = { status, headers };
    if (headers.has("Content-Encoding")) init.encodeBody = "manual";
    return new Response(object.body, init);
  },
};
