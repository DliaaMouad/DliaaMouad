"use strict";
// Keeps a copy of the app so it opens without internet. The engine stores the big model itself.
const CACHE = "solenne-1", CDN = "https://cdn.jsdelivr.net/npm/";
const FILES = ["./", "teachers.js", "gpt.js", "gpt.json", "logo.svg", "logo.png", "manifest.webmanifest",
  CDN + "marked@15.0.12/marked.min.js", CDN + "dompurify@3.5.0/dist/purify.min.js", CDN + "@wllama/wllama@4.0.0/esm/index.min.js"];

self.addEventListener("install", e => { self.skipWaiting(); e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES))); });
self.addEventListener("activate", e => e.waitUntil(clients.claim()));
self.addEventListener("fetch", e => {
  const { method, url } = e.request;
  if (method !== "GET") return;
  const fresh = async () => {
    const r = await fetch(e.request);
    if (r.ok) (await caches.open(CACHE)).put(e.request, r.clone());
    return r;
  };
  if (url.startsWith(CDN)) e.respondWith(caches.match(e.request).then(r => r ?? fresh()));  // these versions never change
  else if (url.startsWith(self.registration.scope)) e.respondWith(fresh().catch(() => caches.match(e.request, { ignoreSearch: true })));
});
