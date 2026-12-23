// Run with: node test_app.js [screenshot-folder]   (needs Playwright; uses a stand-in for Claude, so it costs nothing)
const assert = require("assert"), http = require("http"), fs = require("fs"), path = require("path");
const { chromium } = require("playwright");

const standIn = () => {
  const store = {}, watchers = [], asked = window.asked = [];
  window.store = store;
  const snap = c => ({ metadata: { fromCache: false }, docs: Object.entries(store[c] ?? {}).map(([id, d]) => ({ id, data: () => d })) });
  const tell = c => watchers.filter(w => w.c === c).forEach(w => w.f(snap(c)));
  const collection = c => {
    const q = { orderBy: () => q, limit: () => q, onSnapshot: f => { watchers.push({ c, f }); f(snap(c)); },
      doc: (id = "id" + Math.random()) => ({ id, set: async d => { (store[c] ??= {})[id] = d; tell(c); }, delete: async () => { delete store[c][id]; tell(c); } }),
      add: async d => q.doc().set(d) };
    return q;
  };
  const sample = async (input, o) => {
    asked.push({ input, o });
    const last = input.at(-1).content;
    if (last === "fail") throw { code: "rate_limited" };
    if (last === "slow") return new Promise((_, no) => o.signal.addEventListener("abort", () => no({ code: "cancelled", text: "partly" })));
    o.onText({ text: "**Hel" });
    return { text: "**Hello** <img src=x onerror=\"window.hacked=1\">\n\n- one\n- two\n\n```python\nprint('hi')\n```\n[bad](javascript:window.hacked=1)", sources: [{ url: "https://example.com", title: "Example" }, { url: "javascript:alert(1)", title: "bad" }] };
  };
  sample.json = async () => ({ lesson: "Keep answers short", why: "They asked for shorter answers." });
  sample.limits = async () => ({ webSearch: true });
  window.claude = { use: async n => ({ sample, db: { collection }, user: { id: async () => "u_1" } })[n] ?? null };
};

(async () => {
  const types = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".svg": "image/svg+xml" };
  const server = http.createServer((q, r) => {
    const f = path.join(__dirname, q.url === "/" ? "index.html" : q.url.slice(1));
    if (!fs.existsSync(f)) return r.writeHead(404).end();
    r.writeHead(200, { "content-type": types[path.extname(f)] ?? "" }).end(fs.readFileSync(f));
  }).listen(0);
  const browser = await chromium.launch(), shots = process.argv[2];
  const page = await browser.newPage({ viewport: { width: 390, height: 780 }, deviceScaleFactor: 1 });
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  const shot = n => shots && page.screenshot({ path: path.join(shots, n + ".png") });
  await page.addInitScript(standIn);
  await page.goto(`http://localhost:${server.address().port}/`, { waitUntil: "domcontentloaded" });
  const ask = async t => { await page.fill("#say", t); await page.click("#go"); };
  const idle = () => page.waitForFunction(() => document.getElementById("go").ariaLabel === "Send");
  assert(await page.locator("#empty img").evaluate(i => i.decode().then(() => i.naturalWidth)));  // the logo loads
  await shot("1-start");

  await ask("Hi");
  await idle();
  const count = selector => page.locator("#log " + selector).count();
  assert.deepEqual([await count("strong"), await count("li"), await count("pre"), await count("img")], [1, 2, 1, 0]);  // formatted, with raw HTML
  assert.match(await page.textContent("#log"), /<img src/);  // shown as text, never run
  assert.equal(await page.evaluate(() => window.hacked), undefined);
  assert.equal(await count("a[href]"), 1);  // only the https link works
  const chats = () => page.evaluate(() => Object.values(window.store["data/users/u_1/lists/chats"] ?? {}));
  assert.equal((await chats())[0].messages.length, 2);

  await ask("fail");
  await idle();
  assert.equal(await page.inputValue("#say"), "fail");  // nothing typed is lost
  assert.match(await page.textContent("#status"), /usage limit/);
  await ask("slow");
  await page.click("#go");
  await idle();
  assert.match(await page.textContent("#log"), /partly/);
  await shot("2-chat");

  for (const n of [1, 2, 3]) { await ask(n + "x".repeat(40000)); await idle(); }
  const sent = await page.evaluate(() => window.asked.at(-1).input.map(m => m.role + m.content.length));
  assert.deepEqual(sent.slice(1), ["assistant11", "user40001"]);  // old turns are dropped, the rules stay first

  await ask("Develop yourself");
  await page.click("text=Keep it");
  await page.waitForSelector("text=Learned: Keep answers short");
  await ask("Again");
  await idle();
  assert.match(await page.evaluate(() => window.asked.at(-1).input[0].content), /- Keep answers short/);
  await page.click("#open");
  await shot("3-menu");
  await page.click("text=What I've learned");
  assert.equal(await page.locator("#lessons li").count(), 1);
  await page.click("#lessons button");
  await page.click("#lessons button");
  assert.equal(await page.locator("#lessons li").count(), 0);
  await page.click("#chats .del");
  await page.click("#chats .del");
  assert.deepEqual(await chats(), []);
  await page.click("#close");

  if (fs.existsSync(path.join(__dirname, "gpt.json"))) {
    await page.selectOption("#mind", "gpt");
    await shot("4-gpt-start");
    await ask("The secret of success is");
    await page.waitForFunction(() => document.getElementById("go").ariaLabel === "Stop");
    await idle();
    assert((await page.locator("#log .msg").last().textContent()).length > 100);
    await shot("5-gpt");
  } else console.log("skipped the on-device GPT: gpt.json has not been exported");

  await page.emulateMedia({ colorScheme: "dark" });
  await page.reload();
  await shot("6-dark");
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);  // no sideways scroll
  assert.deepEqual(errors, []);
  await browser.close();
  server.close();
  console.log("ok app");
})().catch(e => { console.error(e); process.exit(1); });
