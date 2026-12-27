// Run with node --test tests/studio_editor.test.cjs. No package installation required.
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const test = require('node:test');
const assert = require('node:assert/strict');
const editor = {};
vm.runInNewContext(fs.readFileSync(path.resolve(__dirname, '../studio_assets/tips.js'), 'utf8'), editor);
test('review separates explicit stops, failed fits and runs of unmarked frames', () => {
  const rows = [
    'unmarked',
    'unmarked',
    'review',
    'missing',
    'blocked',
    'unmarked',
    'conflict',
    'suggested',
    'manual',
  ].map((status) => ({ status }));
  rows[7].points = [
    [0, 0],
    [5, 1],
  ];
  rows[8].points = rows[7].points;
  rows[8].axis = [
    [0, 0],
    [2, 1],
    [5, 1],
  ];
  const idx = editor.reviewIndex(rows);
  assert.deepEqual([...idx.issues], [2, 3, 6, 7]);
  assert.deepEqual([...idx.gaps], [0, 5]);
  assert.equal(idx.suggested, 1);
  assert.equal(idx.unmarked, 3);
  assert.equal(idx.edited, true);
});
test('50-sample draft retains all control points and endpoints through a tight bend', () => {
  const points = [
    [4, 9],
    [8, 3],
    [13, 3],
    [15, 6],
    [14, 8],
  ];
  const curve = editor.guideCurve(points);
  assert.equal(curve.length, 50);
  assert.equal(curve[0], points[0]);
  assert.equal(curve.at(-1), points.at(-1));
  for (const p of points) assert.ok(curve.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-9));
  // Reference values from midline_guides._interpolate on this bend.
  for (const [i, x, y] of [
    [5, 4.71861479, 6.60863756],
    [20, 8.27984883, 3],
    [33, 13, 3],
    [45, 14.87833816, 6.65281539],
  ]) {
    assert.ok(Math.hypot(curve[i][0] - x, curve[i][1] - y) < 1e-7);
  }
  assert.equal(
    editor.guideCurve([
      [0, 0],
      [0, 0],
      [1, 1],
    ]).length,
    3,
  );
});
