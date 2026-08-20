// flint-artifacts — read-only R2 proxy for the V3.4 search artifacts.
//
// Serves GET/HEAD (with Range support) for an allowlisted set of artifact
// objects from the flint-v3-artifacts bucket. Exists because the artifacts
// need a public HTTPS origin with CORS + ranged GETs; a Worker with an R2
// binding provides that without r2.dev rate limits and with in-datacenter
// (free-egress) reads.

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

function corsHeaders(origin) {
  return {
    "Access-Control-Allow-Origin": origin,
    "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
    "Access-Control-Allow-Headers": "Range, Content-Type",
    "Access-Control-Expose-Headers": "Content-Range, Content-Length, Content-Encoding, ETag",
    "Access-Control-Max-Age": "86400",
    // ACAO varies with the request Origin; keep intermediaries honest.
    "Vary": "Origin",
  };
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

    const key = decodeURIComponent(new URL(request.url).pathname.replace(/^\/+/, ""));
    if (!ALLOWED_KEYS.has(key)) {
      return new Response("not found", { status: 404, headers: corsHeaders(origin) });
    }

    const object = await env.ARTIFACTS.get(key, {
      range: request.headers,
      onlyIf: request.headers,
    });
    if (object === null) {
      return new Response("not found", { status: 404, headers: corsHeaders(origin) });
    }

    const headers = new Headers(corsHeaders(origin));
    object.writeHttpMetadata(headers);
    headers.set("Accept-Ranges", "bytes");
    headers.set("ETag", object.httpEtag);
    headers.set("Cache-Control", "public, max-age=31536000, immutable");

    // A failed onlyIf precondition (e.g. If-None-Match matched) returns an
    // R2Object without a body; answer 304, not a 200 whose Content-Length
    // promises bytes that never come (browsers treat that as a truncated
    // response and can evict the good cache entry).
    if (request.method !== "HEAD" && !("body" in object)) {
      const notModifiedHeaders = new Headers(corsHeaders(origin));
      notModifiedHeaders.set("ETag", object.httpEtag);
      notModifiedHeaders.set("Cache-Control", "public, max-age=31536000, immutable");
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
