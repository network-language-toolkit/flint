// Cloudflare Worker — proxies the HuggingFace Inference Providers API so the
// static page at flint.networklanguagetoolkit.com can request BGE-large
// embeddings without exposing the HF token in client-side code.
//
// Endpoint: POST /embed { "query": "<text>" }   → { "embedding": [<1024 floats>] }
// Errors:   non-200 with { "error": "...", "status": <int>, "body": "..." }
//
// Secrets (set via `wrangler secret put HF_TOKEN`):
//   HF_TOKEN       — the HF API token with inference.serverless.write
// Vars (in wrangler.toml [vars]):
//   BILL_TO        — org name for X-HF-Bill-To header (empty string disables)
//   ALLOWED_ORIGIN — CORS origin (e.g. https://flint.networklanguagetoolkit.com)
// Optional KV binding (see wrangler.toml):
//   EMBED_CACHE    — caches SHA-256(query) → float32 JSON vector for 7 days

const HF_URL = "https://router.huggingface.co/hf-inference/models/BAAI/bge-large-en-v1.5/pipeline/feature-extraction";
// 1,000-char user query + 57-char BGE query instruction prefix.
const MAX_QUERY_LEN = 1057;
const EMBED_CACHE_TTL_SECONDS = 7 * 24 * 60 * 60;

const textEncoder = new TextEncoder();

export default {
  async fetch(request, env, ctx) {
    // ALLOWED_ORIGIN is a comma-separated allowlist. We echo whichever entry
    // matches the request's Origin header — '*' in the list disables the check.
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
    } else {
      // No matching origin — return a CORS-less error response. The browser
      // will block it client-side, but the body still helps with curl debug.
      return new Response(JSON.stringify({ error: "origin_not_allowed", origin: requestOrigin }), {
        status: 403,
        headers: { "Content-Type": "application/json" },
      });
    }

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders(origin) });
    }

    // Validate method, route, JSON, and query length BEFORE consuming a
    // rate-limit token so malformed or oversized requests don't burn quota.
    if (request.method !== "POST") {
      return jsonResponse({ error: "method_not_allowed" }, 405, origin);
    }
    if (new URL(request.url).pathname !== "/embed") {
      return jsonResponse({ error: "not_found" }, 404, origin);
    }

    let body;
    try {
      body = await request.json();
    } catch {
      return jsonResponse({ error: "invalid_json" }, 400, origin);
    }
    const query = body && typeof body === "object" ? body.query : undefined;
    if (typeof query !== "string" || query.length === 0 || query.length > MAX_QUERY_LEN) {
      return jsonResponse({ error: "invalid_query" }, 400, origin);
    }

    // Per-IP rate limit (60 req/min). Runs after origin, preflight, route,
    // and payload validation.
    const clientIp = request.headers.get("CF-Connecting-IP") || "unknown";
    const { success } = await env.RATELIMITER.limit({ key: clientIp });
    if (!success) {
      return new Response(
        JSON.stringify({ error: "rate_limited", retry_after: 60 }),
        {
          status: 429,
          headers: {
            "Content-Type": "application/json",
            "Retry-After": "60",
            ...corsHeaders(origin),
          },
        },
      );
    }

    // Optional KV embedding cache (caches.default is a no-op on *.workers.dev).
    // When EMBED_CACHE is unbound, fall straight through to HuggingFace.
    let cacheKey = null;
    if (env.EMBED_CACHE) {
      try {
        cacheKey = await sha256Hex(query);
        const cached = await env.EMBED_CACHE.get(cacheKey, "json");
        if (Array.isArray(cached) && cached.length > 0) {
          return jsonResponse({ embedding: cached }, 200, origin, { "X-Embed-Cache": "HIT" });
        }
      } catch {
        // Best-effort cache: ignore KV errors and fall through to HuggingFace.
      }
    }

    const hfHeaders = {
      Authorization: `Bearer ${env.HF_TOKEN}`,
      "Content-Type": "application/json",
    };
    if (env.BILL_TO) {
      hfHeaders["X-HF-Bill-To"] = env.BILL_TO;
    }

    let upstream;
    try {
      upstream = await fetch(HF_URL, {
        method: "POST",
        headers: hfHeaders,
        body: JSON.stringify({ inputs: query }),
      });
    } catch (e) {
      return jsonResponse({ error: "upstream_network", detail: String(e) }, 502, origin);
    }

    if (upstream.status !== 200) {
      const text = await upstream.text();
      return jsonResponse(
        { error: "upstream_status", status: upstream.status, body: text.slice(0, 500) },
        upstream.status >= 500 ? 502 : upstream.status,
        origin,
      );
    }

    const embedding = await upstream.json();

    if (env.EMBED_CACHE && cacheKey && Array.isArray(embedding) && embedding.length > 0) {
      const cachePut = env.EMBED_CACHE.put(cacheKey, JSON.stringify(embedding), {
        expirationTtl: EMBED_CACHE_TTL_SECONDS,
      }).catch(() => {});
      if (ctx && typeof ctx.waitUntil === "function") {
        ctx.waitUntil(cachePut);
      } else {
        await cachePut;
      }
    }

    const extraHeaders = env.EMBED_CACHE ? { "X-Embed-Cache": "MISS" } : undefined;
    return jsonResponse({ embedding }, 200, origin, extraHeaders);
  },
};

async function sha256Hex(text) {
  const digest = await crypto.subtle.digest("SHA-256", textEncoder.encode(text));
  const bytes = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < bytes.length; i++) {
    hex += bytes[i].toString(16).padStart(2, "0");
  }
  return hex;
}

function corsHeaders(origin) {
  return {
    "Access-Control-Allow-Origin": origin,
    "Access-Control-Allow-Methods": "POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Expose-Headers": "X-Embed-Cache",
    "Access-Control-Max-Age": "86400",
    Vary: "Origin",
  };
}

function jsonResponse(payload, status, origin, extraHeaders) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json",
      ...corsHeaders(origin),
      ...extraHeaders,
    },
  });
}
