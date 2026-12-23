// node test_app.js [screenshot-folder]          quick: a stand-in answers, nothing big is downloaded (needs Playwright)
// node test_app.js [screenshot-folder] --real   downloads the real 507 MB model, chats with it, then chats again offline
const assert = require("assert"), http = require("http"), fs = require("fs"), path = require("path");
const { chromium } = require("playwright");
const real = process.argv.includes("--real"), shots = process.argv.slice(2).find(a => a !== "--real");

const standIn = `export class Wllama {
  modelManager = { getModelOrDownload: async (url, { progressCallback }) => {
    if (window.noNetwork) throw new Error("offline");
    progressCallback({ loaded: 250e6, total: 507e6 });
    await new Promise(r => setTimeout(r, 300));
    return "model";
  } };
  async loadModel(model, options) { (window.tries ??= []).push(options.n_gpu_layers ?? "all"); if (window.badChip && options.n_gpu_layers !== 0) throw new Error("no graphics"); }
  async exit() {}
  async createChatCompletion(o) {
    (window.asked ??= []).push(o);
    if (!o.stream) return { choices: [{ message: { content: JSON.stringify({ why: "They asked for short answers.", lesson: "Keep answers short" }) } }] };
    const last = o.messages.at(-1).content;
    return (async function* () {
      if (last === "fail") throw new Error("broken");
      for (const content of last === "slow" ? ["par", "tly"] : ["**Hel", "lo** <img src=x onerror=\\"window.hacked=1\\">\\n\\n- one\\n- two\\n\\n\`\`\`python\\nprint('hi')\\n\`\`\`\\n[bad](javascript:window.hacked=1) [good](https://example.com)"]) yield { choices: [{ delta: { content } }] };
      if (last === "slow") await new Promise((_, no) => o.abortSignal.addEventListener("abort", () => no(new Error("aborted"))));
      yield { choices: [{ delta: {}, finish_reason: "stop" }] };
    })();
  }
}`;

(async () => {
  const types = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".webmanifest": "application/manifest+json" };
  const server = http.createServer((q, r) => {
    const f = path.join(__dirname, q.url === "/" ? "index.html" : q.url.slice(1));
    if (!fs.existsSync(f)) return r.writeHead(404).end();
    r.writeHead(200, { "content-type": types[path.extname(f)] ?? "" }).end(fs.readFileSync(f));
  }).listen(0);
  const browser = await chromium.launch(), site = `http://localhost:${server.address().port}/`;
  const open = async serviceWorkers => {
    const context = await browser.newContext({ viewport: { width: 390, height: 780 }, serviceWorkers });
    if (!real) await context.route("**/@wllama/**", r => r.fulfill({ contentType: "text/javascript", body: standIn }));
    const page = await context.newPage();
    page.errors = [];
    page.on("pageerror", e => page.errors.push(e.message));
    if (real) page.on("console", m => m.type() === "error" && console.log("console:", m.text().slice(0, 300)));
    await page.goto(site);
    return page;
  };
  const shot = (page, n) => shots && page.screenshot({ path: path.join(shots, n + ".png") });
  const ask = async (page, t) => { await page.fill("#say", t); await page.click("#go"); };
  const idle = (page, timeout) => page.waitForFunction(() => document.getElementById("go").ariaLabel === "Send", null, { timeout });
  const saved = (page, key) => page.evaluate(k => JSON.parse(localStorage.getItem("mouad-" + k)), key);

  if (real) {
    const page = await open("allow");
    let t = Date.now();
    await page.evaluate(() => navigator.serviceWorker.ready);
    await page.click("text=Download Mouad");
    await page.waitForSelector("text=Just chat", { timeout: 240000 });
    console.log("downloaded in", (Date.now() - t) / 1000, "s");
    const talk = async q => { t = Date.now(); await ask(page, q); await idle(page, 200000); console.log(`\n> ${q}  (${((Date.now() - t) / 1000).toFixed(0)} s)\n${(await page.locator("#log .msg").last().innerText()).trim()}`); };
    await talk("Who are you, and who made you? Are you Claude or ChatGPT?");
    await talk("Please always answer in one sentence. Why do cats purr?");
    await shot(page, "real");
    await ask(page, "Develop yourself");
    await page.waitForSelector(".lesson", { timeout: 60000 });
    console.log("\n> Develop yourself\n" + await page.locator(".lesson").innerText() + "\n[" + await page.inputValue("#lesson") + "]");
    await page.context().setOffline(true);
    await page.reload();
    await talk("What can I cook with eggs and tomatoes?");
    assert.deepEqual(page.errors, []);
    console.log("\nok real model, online and offline");
    await browser.close();
    return server.close();
  }

  const page = await open("block");
  assert(await page.locator("#empty img").evaluate(i => i.decode().then(() => i.naturalWidth)));  // the logo loads
  await shot(page, "1-first");
  await ask(page, "Hi");
  assert.equal(await page.inputValue("#say"), "Hi");  // nothing downloads until the person asks for it
  await page.evaluate(() => { window.noNetwork = true; });
  await page.click("text=Download Mouad");
  await page.waitForFunction(() => /The download stopped/.test(document.getElementById("status").textContent));
  await page.evaluate(() => { window.noNetwork = false; window.badChip = true; });
  await page.click("text=Download Mouad");
  await page.waitForFunction(() => /250 of 507 MB/.test(document.getElementById("status").textContent));
  await shot(page, "2-download");
  await page.waitForSelector("text=Just chat");
  await page.waitForFunction(() => /can be wrong/.test(document.getElementById("status").textContent));
  assert.deepEqual(await page.evaluate(() => window.tries), ["all", 0]);  // the processor takes over when the graphics chip fails
  await shot(page, "3-start");

  await ask(page, "Hi");
  await idle(page);
  const count = selector => page.locator("#log " + selector).count();
  assert.deepEqual([await count("strong"), await count("li"), await count("pre"), await count("img")], [1, 2, 1, 0]);  // formatted, with raw HTML
  assert.match(await page.textContent("#log"), /<img src/);  // shown as text, never run
  assert.equal(await page.evaluate(() => window.hacked), undefined);
  assert.equal(await count("a[href]"), 1);  // only the https link works
  assert.equal((await saved(page, "chats"))[0].messages.length, 2);

  await ask(page, "fail");
  await idle(page);
  assert.equal(await page.inputValue("#say"), "fail");  // nothing typed is lost
  assert.match(await page.textContent("#status"), /went wrong/);
  await ask(page, "slow");
  await page.waitForFunction(() => /partly/.test(document.getElementById("log").textContent));
  await page.click("#go");
  await idle(page);
  assert.match(await page.textContent("#log"), /partly/);
  await shot(page, "4-chat");
  await ask(page, "How do I price my first offer?");
  await idle(page);
  const sent = () => page.evaluate(() => window.asked.at(-1).messages);
  assert.match((await sent()).at(-1).content, /Alex Hormozi: Value equation/);  // business ideas only join business questions
  assert.doesNotMatch(JSON.stringify(await saved(page, "chats")), /Value equation/);
  for (const n of [1, 2, 3]) { await ask(page, n + "x".repeat(4000)); await idle(page); }
  assert.deepEqual((await sent()).map(m => m.role), ["system", "user"]);  // old turns are dropped, the rules stay first
  await ask(page, "x".repeat(7000));
  assert.match(await page.textContent("#status"), /too long/);

  await ask(page, "Develop yourself");
  assert.equal(await page.inputValue("#lesson"), "Keep answers short");
  await page.click("text=Keep it");
  await page.waitForSelector("text=Learned: Keep answers short");
  await ask(page, "Again");
  await idle(page);
  assert.match((await sent())[0].content, /- Keep answers short/);

  await page.reload();  // chats and lessons are still there, and Mouad wakes by itself
  await page.waitForFunction(() => window.tries?.length);
  await page.click("#open");
  await shot(page, "5-menu");
  await page.click("text=What I've learned");
  await page.click("#lessons button");
  await page.click("#lessons button");
  await page.click("#chats .del");
  await page.click("#chats .del");
  assert.deepEqual([await saved(page, "lessons"), await saved(page, "chats")], [[], []]);
  await page.click("#close");

  await page.evaluate(() => { delete window.tries; localStorage.setItem("mouad-starting", "true"); });
  await page.reload();  // as if the phone had closed the app while the graphics chip was starting
  await page.waitForFunction(() => window.tries?.length);
  assert.deepEqual(await page.evaluate(() => window.tries), [0]);

  await page.selectOption("#mind", "gpt");
  await ask(page, "The secret of success is");
  await page.waitForFunction(() => document.getElementById("go").ariaLabel === "Stop");
  await idle(page);
  assert((await page.locator("#log .msg").last().textContent()).length > 100);
  await shot(page, "6-gpt");
  await page.emulateMedia({ colorScheme: "dark" });
  await page.reload();
  await shot(page, "7-dark");
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);  // no sideways scroll
  assert.deepEqual(page.errors, []);

  // the Android app: a stand-in phone downloads, and its engine answers over /v1/
  const context = await browser.newContext({ viewport: { width: 390, height: 780 }, serviceWorkers: "block" }), app = await context.newPage();
  app.on("pageerror", e => page.errors.push(e.message));
  await app.addInitScript(() => {
    const states = ["starting 0 0", "downloading 250000000 507000000", "starting 507000000 507000000", "ready 507000000 507000000"];
    window.Phone = { calls: [], start: (...a) => Phone.calls.push(a), status: () => states.length > 1 ? states.shift() : states[0], key: () => "secret", copy: t => { Phone.copied = t; } };
  });
  let request;
  await context.route("**/v1/chat/completions", r => {
    request = { key: r.request().headers().authorization, ...r.request().postDataJSON() };
    return r.fulfill({ contentType: "text/event-stream", body: ["Salam ", "**Mouad** 👋"].map(content => `data: ${JSON.stringify({ choices: [{ delta: { content } }] })}\n\n`).join("") + "data: [DONE]\n\n" });
  });
  await app.goto(site);
  await app.click("text=Download Mouad");
  await app.waitForSelector("text=Just chat");
  await ask(app, "Hi");
  await idle(app);
  assert.match(await app.locator("#log .msg").last().innerText(), /^Salam Mouad 👋/);
  assert.deepEqual([request.key, request.stream, request.messages.length, "abortSignal" in request], ["Bearer secret", true, 2, false]);
  await app.click("#log .tools button");
  assert.equal(await app.evaluate(() => Phone.copied), "Salam **Mouad** 👋");
  assert.match((await app.evaluate(() => Phone.calls))[0].join(" "), /^https:\/\/huggingface\.co\/.* [0-9a-f]{64}$/);

  assert.deepEqual(page.errors, []);
  await browser.close();
  server.close();
  console.log("ok app");
})().catch(e => { console.error(e); process.exit(1); });
