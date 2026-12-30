// Cloudflare Pages Worker for Icepick's public landing page.
// Keeps versioned GitHub Release download links, badge, and JSON-LD synced to the
// latest Ed25519-signed latest.json without weakening the build's SHA-256 CSP.

const CONFIG = __ICEPICK_WORKER_CONFIG__;
const LIST_PREFIX = "Icepick update list 1\n";
const SEMVER = /^([0-9]+)\.([0-9]+)\.([0-9]+)$/;
const REQUIRED_PACKAGES = ["mac-arm64", "mac-x86_64", "linux-x86_64", "windows-x86_64"];
const CACHE_TTL_SECONDS = 300;
const FETCH_TIMEOUT_MS = 2500;

let importedKeyPromise = null;

function decodeBase64(text) {
  if (typeof text !== "string" || !text.length) return null;
  try {
    const bin = atob(text);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  } catch {
    return null;
  }
}

export function compareSemver(a, b) {
  const ma = SEMVER.exec(a);
  const mb = SEMVER.exec(b);
  if (!ma || !mb) return 0;
  for (let i = 1; i <= 3; i++) {
    const diff = Number(ma[i]) - Number(mb[i]);
    if (diff !== 0) return diff;
  }
  return 0;
}

export async function verifyReleaseManifest(manifest, publicKeyB64 = CONFIG.publicKey) {
  if (!manifest || typeof manifest.list !== "string" || typeof manifest.signature !== "string") {
    return null;
  }
  const pubRaw = decodeBase64(publicKeyB64);
  const sigRaw = decodeBase64(manifest.signature);
  if (!pubRaw || pubRaw.length !== 32 || !sigRaw || sigRaw.length !== 64) {
    return null;
  }
  try {
    const keyPromise = publicKeyB64 === CONFIG.publicKey
      ? (importedKeyPromise ||= crypto.subtle.importKey("raw", pubRaw, { name: "Ed25519" }, false, ["verify"]))
      : crypto.subtle.importKey("raw", pubRaw, { name: "Ed25519" }, false, ["verify"]);
    const key = await keyPromise;
    const message = new TextEncoder().encode(LIST_PREFIX + manifest.list);
    const valid = await crypto.subtle.verify("Ed25519", key, sigRaw, message);
    if (!valid) return null;
    const inner = JSON.parse(manifest.list);
    if (!inner || typeof inner.version !== "string" || !SEMVER.test(inner.version)) return null;
    if (inner.tag !== "v" + inner.version) return null;
    if (!inner.packages || typeof inner.packages !== "object") return null;
    for (const target of REQUIRED_PACKAGES) {
      const pkg = inner.packages[target];
      if (!pkg || typeof pkg.name !== "string" || !pkg.name.length) return null;
    }
    return inner.version;
  } catch {
    return null;
  }
}

export function extractBakedVersion(html) {
  const match = /<span class="version">v([0-9]+\.[0-9]+\.[0-9]+)<\/span>/.exec(html);
  return match ? match[1] : null;
}

export function rewriteReleaseHtml(html, latestVersion, repo = CONFIG.repo) {
  const baked = extractBakedVersion(html);
  if (!baked || !latestVersion || compareSemver(latestVersion, baked) <= 0) {
    return { html, version: baked, rewritten: false };
  }
  const prefix = `/${repo}/releases/download/v`;
  let updated = html;
  updated = updated.replaceAll(`"softwareVersion":"${baked}"`, `"softwareVersion":"${latestVersion}"`);
  updated = updated.replaceAll(`<span class="version">v${baked}</span>`, `<span class="version">v${latestVersion}</span>`);
  updated = updated.replaceAll(`${prefix}${baked}/Icepick-${baked}-`, `${prefix}${latestVersion}/Icepick-${latestVersion}-`);
  updated = updated.replaceAll(`${prefix}${baked}/icepick-${baked}-`, `${prefix}${latestVersion}/icepick-${latestVersion}-`);
  updated = updated.replaceAll(`${prefix}${baked}/icepick-cli-${baked}-`, `${prefix}${latestVersion}/icepick-cli-${latestVersion}-`);
  return { html: updated, version: latestVersion, rewritten: updated !== html };
}

async function resolveLatestVersion(canonicalHost, ctx, fetchFn = fetch, config = CONFIG) {
  const edgeCache = typeof caches !== "undefined" && caches.default ? caches.default : null;
  const cacheKey = new Request(`https://${canonicalHost}/__edge/latest-release-v1`, { method: "GET" });
  if (edgeCache) {
    try {
      const cached = await edgeCache.match(cacheKey);
      if (cached) {
        const body = await cached.json();
        if (body && typeof body.version === "string" && SEMVER.test(body.version)) {
          return body.version;
        }
      }
    } catch {
      // Ignore cache read issues and fall through to origin fetch.
    }
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
  try {
    const res = await fetchFn(config.latestUrl, {
      headers: { "User-Agent": "icepick-pages-worker", Accept: "application/json" },
      signal: controller.signal,
      cf: { cacheTtl: CACHE_TTL_SECONDS, cacheEverything: true }
    });
    if (!res.ok) return null;
    const manifest = await res.json();
    const version = await verifyReleaseManifest(manifest, config.publicKey);
    if (version && edgeCache) {
      const cacheRes = new Response(JSON.stringify({ version }), {
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Cache-Control": `public, max-age=${CACHE_TTL_SECONDS}`
        }
      });
      const write = edgeCache.put(cacheKey, cacheRes).catch(() => {});
      if (ctx && typeof ctx.waitUntil === "function") ctx.waitUntil(write);
    }
    return version;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

export async function handleRequest(request, env, ctx, { fetchFn = fetch, config = CONFIG } = {}) {
  const url = new URL(request.url);
  const canonicalHost = new URL(config.siteUrl).hostname;
  if (url.hostname === "www." + canonicalHost) {
    const target = `https://${canonicalHost}${url.pathname}${url.search}`;
    return Response.redirect(target, 301);
  }
  if ((request.method !== "GET" && request.method !== "HEAD") ||
      (url.pathname !== "/" && url.pathname !== "/index.html")) {
    return env.ASSETS.fetch(request);
  }
  const asset = await env.ASSETS.fetch(request);
  const contentType = asset.headers.get("content-type") || "";
  if (!asset.ok || !contentType.toLowerCase().includes("text/html")) {
    return asset;
  }
  const headers = new Headers(asset.headers);
  for (const [name, value] of Object.entries(config.indexHeaders || {})) {
    headers.set(name, value);
  }
  const rawHtml = await asset.text();
  const baked = extractBakedVersion(rawHtml);
  const latest = await resolveLatestVersion(canonicalHost, ctx, fetchFn, config);
  const { html, version, rewritten } = rewriteReleaseHtml(rawHtml, latest, config.repo);
  if (rewritten) headers.delete("content-length");
  if (version) headers.set("X-Icepick-Release", "v" + version);
  return new Response(request.method === "HEAD" ? null : html, {
    status: asset.status,
    statusText: asset.statusText,
    headers
  });
}

export default {
  fetch(request, env, ctx) {
    return handleRequest(request, env, ctx);
  }
};
