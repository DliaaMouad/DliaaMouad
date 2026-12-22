// node render.js <thumb.html> [out.jpg]  ->  1920x1080 JPG plus a 168px copy for the feed-size check
const { chromium } = require('playwright');
const path = require('path');
const fs = require('fs');
(async () => {
  const html = path.resolve(process.argv[2]);
  const out = path.resolve(process.argv[3] || html.replace(/\.html$/, '.jpg'));
  const browser = await chromium.launch({ args: ['--allow-file-access-from-files'] }); // CSS masks on file:// need this
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1.5 });
    await page.goto('file://' + html, { waitUntil: 'networkidle' });
    const bad = await page.evaluate(async () => {
      await document.fonts.ready;
      const fonts = [...document.fonts];
      return [
        !fonts.some(f => f.status === 'loaded') && 'no web font loaded (is fonts.googleapis.com reachable?)',
        ...fonts.filter(f => f.status === 'error').map(f => 'font failed: ' + f.family),
        ...[...document.images].filter(i => !i.naturalWidth).map(i => 'image missing: ' + i.src),
      ].filter(Boolean);
    });
    if (bad.length) throw new Error(bad.join('\n'));
    await page.screenshot({ path: out, type: 'jpeg', quality: 92 });
    const mb = fs.statSync(out).size / 1e6;
    if (mb > 2) throw new Error(`${out} is ${mb.toFixed(1)} MB, over 2 MB: lower the quality`);
    await page.setViewportSize({ width: 168, height: 95 });
    await page.setContent(`<body style="margin:0"><img width=168 src="data:image/jpeg;base64,${fs.readFileSync(out, 'base64')}">`);
    await page.screenshot({ path: out.replace(/\.jpg$/, '-small.jpg'), type: 'jpeg', quality: 92 });
    console.log(out, mb.toFixed(2) + ' MB');
  } finally { await browser.close(); }
})().catch(e => { console.error(e.message); process.exit(1); });
