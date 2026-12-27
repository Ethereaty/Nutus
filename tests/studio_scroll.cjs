// Optional browser regression. Start Studio with --demo and --no-browser,
// then run node tests/studio_scroll.cjs < studio.log with Playwright and Chrome.
// Only navigates a completed run. It never saves an edit.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const log = require('node:fs').readFileSync(0, 'utf8');
const url = log.match(/http:\/\/127\.0\.0\.1:\d+\/#\S+/)?.[0];
assert(url, 'Expected the local Studio launch URL on stdin');

(async () => {
  const browser = await chromium.launch({ channel: 'chrome' });
  try {
    const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
    await page.goto(url);
    await page.waitForSelector('#frameTag:not(:empty)');
    await page.click('#toggleTips');
    await page.waitForSelector('#tipTrack');
    const last = await page.locator('#frame').getAttribute('max');
    await page.fill('#frame', last);
    await page.press('#frame', 'Enter');
    await page.waitForFunction(
      () => document.getElementById('neighborNextTitle').textContent === 'End of video',
    );
    assert(await page.isDisabled('#next'));
    for (const [width, height] of [
      [1366, 768],
      [1440, 900],
      [1280, 720],
      [1024, 768],
      [995, 680],
      [994, 680],
      [720, 580],
      [390, 844],
    ]) {
      await page.setViewportSize({ width, height });
      for (const visible of [true, false]) {
        await page.locator('#compareFrames').setChecked(visible);
        for (const fraction of [1, 0.5, 0]) {
          const result = await page.evaluate(async (fraction) => {
            const box = (id) => document.getElementById(id).getBoundingClientRect();
            window.scrollTo(0, (document.documentElement.scrollHeight - innerHeight) * fraction);
            await new Promise(requestAnimationFrame);
            const metric = box('metric'),
              y = metric.top + metric.height / 2;
            const hit =
              y >= innerHeight || y < 0
                ? null
                : document.elementFromPoint(metric.left + metric.width / 2, y)?.id;
            return { gap: box('chartBox').top - box('player').bottom, hit };
          }, fraction);
          const label = JSON.stringify({ width, height, visible, fraction, ...result });
          if (process.env.STUDIO_SHOT && width === 1366 && visible && fraction === 1) {
            await page.waitForFunction(
              () =>
                document.getElementById('neighborPrevNote').textContent !== 'Loading…' ||
                document.getElementById('neighborPrev').dataset.ready === 'true',
            );
            await page.screenshot({ path: process.env.STUDIO_SHOT });
          }
          assert.ok(result.gap >= 0, label);
          if (result.hit !== null || (fraction === 1 && width > 850))
            assert.equal(result.hit, 'metric', label);
        }
      }
    }
    console.log('PASS: 8 sizes × 2 neighbor modes × 3 scroll positions');
  } finally {
    await browser.close();
  }
})();
