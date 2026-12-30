import assert from "node:assert/strict";
import fs from "node:fs";
import { pathToFileURL } from "node:url";

const [workerPath, htmlPath, expectedCsp] = process.argv.slice(2);
const mod = await import(pathToFileURL(workerPath).href);
const bakedHtml = fs.readFileSync(htmlPath, "utf8");

const pair = await crypto.subtle.generateKey({ name: "Ed25519" }, true, ["sign", "verify"]);
const pubRaw = new Uint8Array(await crypto.subtle.exportKey("raw", pair.publicKey));
const pubB64 = Buffer.from(pubRaw).toString("base64");

async function signList(version, extra = {}) {
  const list = JSON.stringify({
    version,
    tag: "v" + version,
    built: 1798700000,
    notes: "test",
    packages: {
      "mac-arm64": { name: `Icepick-${version}-mac-arm64.zip`, size: 1, sha256: "0".repeat(64) },
      "mac-x86_64": { name: `Icepick-${version}-mac-x86_64.zip`, size: 1, sha256: "0".repeat(64) },
      "linux-x86_64": { name: `icepick-${version}-linux-x86_64.tar.gz`, size: 1, sha256: "0".repeat(64) },
      "windows-x86_64": { name: `icepick-${version}-windows-x86_64.zip`, size: 1, sha256: "0".repeat(64) }
    },
    ...extra
  });
  const msg = new TextEncoder().encode("Icepick update list 1\n" + list);
  const sig = new Uint8Array(await crypto.subtle.sign("Ed25519", pair.privateKey, msg));
  return { list, signature: Buffer.from(sig).toString("base64") };
}

const env = {
  ASSETS: {
    fetch: async () => new Response(bakedHtml, { headers: { "Content-Type": "text/html; charset=utf-8" } })
  }
};
const testConfig = {
  repo: "1905/icepick",
  latestUrl: "https://github.com/1905/icepick/releases/latest/download/latest.json",
  publicKey: pubB64,
  siteUrl: "https://geticepick.app/",
  indexHeaders: {
    "Cache-Control": "no-cache",
    "Content-Security-Policy": expectedCsp,
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff"
  }
};

// 1. Valid newer signed release (0.5.9 > 0.5.0) rewrites all links, badge, and JSON-LD while preserving CSP
const signedNew = await signList("0.5.9");
const r1 = await mod.handleRequest(
  new Request("https://geticepick.app/"),
  env,
  { waitUntil() {} },
  { fetchFn: async () => new Response(JSON.stringify(signedNew), { status: 200 }), config: testConfig }
);
assert.equal(r1.status, 200);
assert.equal(r1.headers.get("X-Icepick-Release"), "v0.5.9");
assert.equal(r1.headers.get("Content-Security-Policy"), expectedCsp);
const body1 = await r1.text();
assert.match(body1, /<span class="version">v0\.5\.9<\/span>/);
assert.match(body1, /"softwareVersion":"0\.5\.9"/);
assert.match(body1, /releases\/download\/v0\.5\.9\/Icepick-0\.5\.9-mac-arm64\.dmg/);
assert.match(body1, /releases\/download\/v0\.5\.9\/Icepick-0\.5\.9-mac-x86_64\.dmg/);
assert.match(body1, /releases\/download\/v0\.5\.9\/icepick-0\.5\.9-windows-x86_64\.zip/);
assert.match(body1, /releases\/download\/v0\.5\.9\/icepick-0\.5\.9-linux-x86_64\.tar\.gz/);
assert.match(body1, /releases\/download\/v0\.5\.9\/icepick-cli-0\.5\.9-windows-x86_64\.zip/);
assert.doesNotMatch(body1, /0\.5\.0/);

// 2. Tampered signature is rejected and falls back cleanly to baked 0.5.0
const tampered = { ...signedNew, list: signedNew.list.replace("0.5.9", "9.9.9") };
const r2 = await mod.handleRequest(
  new Request("https://geticepick.app/"),
  env,
  { waitUntil() {} },
  { fetchFn: async () => new Response(JSON.stringify(tampered), { status: 200 }), config: testConfig }
);
assert.equal(r2.headers.get("X-Icepick-Release"), "v0.5.0");
assert.match(await r2.text(), /<span class="version">v0\.5\.0<\/span>/);

// 3. Downgrade (0.4.9 < 0.5.0) is rejected even when properly signed
const signedOld = await signList("0.4.9");
const r3 = await mod.handleRequest(
  new Request("https://geticepick.app/"),
  env,
  { waitUntil() {} },
  { fetchFn: async () => new Response(JSON.stringify(signedOld), { status: 200 }), config: testConfig }
);
assert.equal(r3.headers.get("X-Icepick-Release"), "v0.5.0");
assert.match(await r3.text(), /<span class="version">v0\.5\.0<\/span>/);

// 4. Upstream outage falls back cleanly to baked 0.5.0
const r4 = await mod.handleRequest(
  new Request("https://geticepick.app/"),
  env,
  { waitUntil() {} },
  { fetchFn: async () => new Response("error", { status: 503 }), config: testConfig }
);
assert.equal(r4.status, 200);
assert.equal(r4.headers.get("X-Icepick-Release"), "v0.5.0");

// 5. www host redirects 301 to apex preserving path and query
const r5 = await mod.handleRequest(
  new Request("https://www.geticepick.app/index.html?ref=gh"),
  env,
  { waitUntil() {} },
  { config: testConfig }
);
assert.equal(r5.status, 301);
assert.equal(r5.headers.get("location"), "https://geticepick.app/index.html?ref=gh");

// 6. HEAD returns empty body with headers intact
const r6 = await mod.handleRequest(
  new Request("https://geticepick.app/", { method: "HEAD" }),
  env,
  { waitUntil() {} },
  { fetchFn: async () => new Response(JSON.stringify(signedNew), { status: 200 }), config: testConfig }
);
assert.equal(r6.status, 200);
assert.equal(r6.headers.get("X-Icepick-Release"), "v0.5.9");
assert.equal(await r6.text(), "");
