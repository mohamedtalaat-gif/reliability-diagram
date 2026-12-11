import test from 'node:test';
import assert from 'node:assert/strict';
import { validateReliability, buildData, corp, binned, bandRun, coverageCurve, pit, rng } from '../src/core.js';
import { SIZE, M, W, H, HIST_H, HM, MAX_VERTICES, esc, num, pct, ticks, cornerVertices, probabilitySvg, calibrationSvg, histogramSvg } from '../src/draw.js';

const make = (doc) => { const v = validateReliability(doc); assert.equal(v.ok, true, v.errors.join('; ')); return buildData(v.doc); };
function probData(n, seed, shape = (x) => x) {
  const r = rng(seed), f = [], o = [];
  for (let i = 0; i < n; i++) { const x = r(); f.push(x); o.push(r() < shape(x) ? 1 : 0); }
  return make({ kind: 'probability', forecast: f, outcome: o });
}
function intData(n, seed, inflate = 1) {
  const r = rng(seed), gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  const mean = [], sd = [], obs = [];
  for (let i = 0; i < n; i++) { const m = gauss(), s = 0.2 + r(); mean.push(m); sd.push(s); obs.push(m + inflate * s * gauss()); }
  return make({ kind: 'interval', mean, sd, observed: obs });
}

/** Every number the markup carries in a coordinate-bearing attribute or path, as a list. */
function numbersIn(svg) {
  const nums = [];
  for (const m of svg.matchAll(/\s(?:x|y|x1|x2|y1|y2|cx|cy|r|width|height|d|transform)="([^"]*)"/g)) for (const t of m[1].matchAll(/-?\d+(?:\.\d+)?(?:e[+-]?\d+)?|NaN|Infinity|undefined/gi)) nums.push(t[0]);
  return nums;
}
const noBadNumbers = (svg, what) => {
  for (const t of numbersIn(svg)) assert.ok(Number.isFinite(Number(t)), `${what}: "${t}" in the markup`);
  assert.ok(!/NaN|Infinity|undefined|null/.test(svg.replace(/<title>[^<]*<\/title>/g, '')), `${what}: a bad word in the markup`);
};
/** Absolute coordinates of path points and element attributes lie inside the picture. */
function insidePicture(svg, what, height = H) {
  for (const m of svg.matchAll(/\s(cx|x1|x2|x)="(-?[\d.]+)"/g)) assert.ok(Number(m[2]) >= -0.1 && Number(m[2]) <= W + 0.1, `${what}: ${m[1]}=${m[2]}`);
  for (const m of svg.matchAll(/\s(cy|y1|y2|y)="(-?[\d.]+)"/g)) assert.ok(Number(m[2]) >= -0.1 && Number(m[2]) <= height + 0.1, `${what}: ${m[1]}=${m[2]}`);
  // the curve and the band lie inside the plot; the end caps of a whisker reach 3 pixels either side of their point
  for (const m of svg.matchAll(/<path class="(curve|band|whisk|dots)" d="([^"]*)"/g)) {
    const slack = m[1] === 'whisk' || m[1] === 'dots' ? 4.1 : 0.1;
    for (const t of m[2].matchAll(/[ML](-?[\d.]+) (-?[\d.]+)/g)) {
      assert.ok(Number(t[1]) >= M.l - slack && Number(t[1]) <= M.l + SIZE + slack, `${what}: ${m[1]} x ${t[1]}`);
      assert.ok(Number(t[2]) >= M.t - slack && Number(t[2]) <= M.t + SIZE + slack, `${what}: ${m[1]} y ${t[2]}`);
    }
  }
}

test('esc escapes the five characters that matter, and num and pct write numbers the same way every time', () => {
  assert.equal(esc(`<a href="x" title='y'>&</a>`), '&lt;a href=&quot;x&quot; title=&#39;y&#39;&gt;&amp;&lt;/a&gt;');
  assert.equal(esc(5), '5');
  assert.equal(num(0.123456), '0.123'); assert.equal(num(0), '0'); assert.equal(num(1234.5678), '1230'); assert.equal(num(0.00001234), '1.23e-5'); assert.equal(num(null), 'n/a'); assert.equal(num(NaN), 'n/a');
  assert.equal(pct(0.9), '90%'); assert.equal(pct(0.12345), '12.3%'); assert.equal(pct(null), 'n/a'); assert.equal(pct(0), '0%');
});

test('ticks are multiples of a round step, inside the range, without floating-point drift', () => {
  for (const [lo, hi] of [[0, 1], [0, 0.6], [0, 37], [0, 1234], [0, 0.0031], [0, 1e6], [0.25, 0.75]]) {
    const t = ticks(lo, hi);
    assert.ok(t.length >= 2 && t.length <= 12, `${lo}..${hi}: ${t}`);
    assert.ok(t.every((v) => v >= lo - 1e-12 && v <= hi + 1e-12));
    for (const v of t) assert.equal(String(num(v)).length <= 9, true, `${v}`);
    for (let i = 1; i < t.length; i++) assert.ok(Math.abs(t[i] - t[i - 1] - (t[1] - t[0])) < 1e-9 * Math.max(1, Math.abs(t[1])));
  }
  assert.deepEqual(ticks(0, 1), [0, 0.2, 0.4, 0.6, 0.8, 1]);
  assert.deepEqual(ticks(3, 3), [3]);
});

test('the corners of the curve keep every change of level and nothing else, and are thinned above the limit with the ends kept', () => {
  assert.deepEqual(cornerVertices([0.1, 0.2, 0.3, 0.4], [0.2, 0.2, 0.2, 0.7]), [[0.1, 0.2], [0.3, 0.2], [0.4, 0.7]]);
  assert.deepEqual(cornerVertices([0.5], [0.5]), [[0.5, 0.5]]);
  const x = Array.from({ length: 5000 }, (_, i) => i / 5000), fit = x.map((v) => v);
  const c = cornerVertices(x, fit);
  assert.equal(c.length, MAX_VERTICES);
  assert.deepEqual(c[0], [0, 0]);
  assert.deepEqual(c[c.length - 1], [x[4999], fit[4999]]);
  for (let i = 1; i < c.length; i++) assert.ok(c[i][0] > c[i - 1][0]);
});

test('the probability diagram has the diagonal, the curve, the band and the bins, every number finite and inside the plot', () => {
  const d = probData(800, 4, (x) => 0.1 + 0.8 * x);
  const curve = corp(d), bins = binned(d, { bins: 10 }), band = bandRun(d, { reps: 40, seed: 1 });
  const out = probabilitySvg({ curve, bins, band, event: 'penetration' });
  assert.equal(out.bins, bins.rows.length);
  assert.equal(out.bandPoints, band.x.length);
  assert.ok(out.vertices >= 2 && out.vertices <= MAX_VERTICES);
  for (const cls of ['diag', 'curve', 'band', 'whisk']) assert.ok(out.svg.includes(`class="${cls}"`), cls);
  assert.equal((out.svg.match(/class="bin"/g) || []).length, bins.rows.length);
  assert.ok(out.svg.includes('forecast probability of penetration'));
  noBadNumbers(out.svg, 'probability'); insidePicture(out.svg, 'probability');
});

test('the curve in the picture is the fitted curve: the path starts at the first forecast and ends at the last, at the heights of the fit', () => {
  const d = probData(300, 9, (x) => x * x);
  const c = corp(d);
  const out = probabilitySvg({ curve: c });
  const path = out.svg.match(/<path class="curve" d="([^"]*)"/)[1];
  const pts = [...path.matchAll(/(-?[\d.]+) (-?[\d.]+)/g)].map((m) => [Number(m[1]), Number(m[2])]);
  const px = (v) => M.l + v * SIZE, py = (v) => M.t + SIZE - v * SIZE;
  assert.ok(Math.abs(pts[0][0] - px(c.x[0])) < 0.06 && Math.abs(pts[0][1] - py(c.fit[0])) < 0.06);
  const last = c.x.length - 1;
  assert.ok(Math.abs(pts[pts.length - 1][0] - px(c.x[last])) < 0.06 && Math.abs(pts[pts.length - 1][1] - py(c.fit[last])) < 0.06);
  for (let i = 1; i < pts.length; i++) assert.ok(pts[i][1] <= pts[i - 1][1] + 1e-9, 'the fitted curve never goes down, so the picture never goes down either (y grows downwards)');
});

test('the diagram is drawn for the smallest cases: one forecast, one distinct value, 0 and 1 only, a single bin', () => {
  for (const [f, o] of [[[0.5], [1]], [[0.3, 0.3, 0.3], [0, 1, 0]], [[0, 1, 0, 1], [0, 1, 1, 0]], [[0, 0, 0], [0, 0, 0]]]) {
    const d = make({ kind: 'probability', forecast: f, outcome: o });
    const out = probabilitySvg({ curve: corp(d), bins: binned(d, { bins: 1 }), band: bandRun(d, { reps: 5, seed: 1 }) });
    noBadNumbers(out.svg, JSON.stringify(f)); insidePicture(out.svg, JSON.stringify(f));
    assert.ok(out.vertices >= 1);
  }
});

test('a curve with more distinct forecasts than the limit is thinned for the picture, and says how many corners it drew', () => {
  const d = probData(20000, 2, (x) => x);
  const out = probabilitySvg({ curve: corp(d) });
  assert.ok(out.vertices <= MAX_VERTICES);
  assert.ok(out.svg.length < 60000, `${out.svg.length} characters`);
  noBadNumbers(out.svg, 'big');
});

test('the calibration curve of interval forecasts has one point and one title per level, with the highlighted level drawn larger', () => {
  const d = intData(500, 3, 1.4);
  const curve = coverageCurve(d);
  const out = calibrationSvg({ curve, highlight: 0.9 });
  assert.equal(out.points, 19);
  assert.equal((out.svg.match(/class="bin"/g) || []).length + (out.svg.match(/class="bin hl"/g) || []).length, 19);
  assert.equal((out.svg.match(/class="bin hl"/g) || []).length, 1);
  assert.ok(out.svg.includes('nominal 90%, inside'));
  noBadNumbers(out.svg, 'calibration'); insidePicture(out.svg, 'calibration');
  assert.equal((calibrationSvg({ curve }).svg.match(/class="bin hl"/g) || []).length, 0);
});

test('the histogram has one bar per bin, the band and the expected line, bars of non-negative height that end on the axis', () => {
  const d = intData(2000, 6);
  const p = pit(d, { bins: 10 });
  const out = histogramSvg({ counts: p.counts, expected: p.expected, bandLo: p.bandLo, bandHi: p.bandHi, xTitle: 'PIT' });
  assert.equal(out.bars, 10);
  assert.equal((out.svg.match(/class="bar"/g) || []).length, 10);
  assert.ok(out.svg.includes('class="expect"') && out.svg.includes('class="band"'));
  for (const m of out.svg.matchAll(/<rect class="bar" x="([\d.]+)" y="([\d.-]+)" width="([\d.]+)" height="([\d.-]+)"/g)) {
    const y = Number(m[2]), h = Number(m[4]);
    assert.ok(h >= 0, `height ${h}`);
    assert.ok(Math.abs(y + h - (HM.t + (HIST_H - HM.t - HM.b))) < 0.11, `a bar ends on the axis: ${y} + ${h}`);
    assert.ok(Number(m[1]) >= M.l && Number(m[1]) + Number(m[3]) <= M.l + SIZE + 0.1);
  }
  noBadNumbers(out.svg, 'histogram'); insidePicture(out.svg, 'histogram', HIST_H);
  const empty = histogramSvg({ counts: [0, 0, 0], xTitle: 'x' });
  noBadNumbers(empty.svg, 'empty histogram');
});

test('bar heights are proportional to the counts', () => {
  const out = histogramSvg({ counts: [10, 20, 40], xTitle: 'x' });
  const hs = [...out.svg.matchAll(/class="bar" x="[\d.]+" y="[\d.-]+" width="[\d.]+" height="([\d.]+)"/g)].map((m) => Number(m[1]));
  assert.ok(Math.abs(hs[1] / hs[0] - 2) < 0.03 && Math.abs(hs[2] / hs[1] - 2) < 0.03, hs.join(','));
});

test('hostile text in titles and event names is escaped everywhere it reaches the markup', () => {
  const d = probData(40, 1);
  const bad = '"><script>alert(1)</script><x a="';
  const out = probabilitySvg({ curve: corp(d), event: bad });
  assert.ok(!out.svg.includes('<script') && !out.svg.includes('"><'), 'no tag from the event');
  const h = histogramSvg({ counts: [1, 2], xTitle: bad });
  assert.ok(!h.svg.includes('<script'));
});

test('drawing is deterministic: the same numbers give the same markup', () => {
  const d = probData(500, 5);
  const a = probabilitySvg({ curve: corp(d), bins: binned(d), band: bandRun(d, { reps: 20, seed: 2 }) }).svg;
  const b = probabilitySvg({ curve: corp(d), bins: binned(d), band: bandRun(d, { reps: 20, seed: 2 }) }).svg;
  assert.equal(a, b);
  assert.ok(W > SIZE && H > SIZE);
});

test('the whiskers run from the lower to the upper end of the Wilson interval, and each bin dot sits at its mean forecast and observed frequency', () => {
  const d = probData(900, 12, (x) => 0.1 + 0.8 * x);
  const bins = binned(d, { bins: 6 });
  const out = probabilitySvg({ curve: corp(d), bins });
  const px = (v) => M.l + v * SIZE, py = (v) => M.t + SIZE - v * SIZE;
  const whisk = out.svg.match(/<path class="whisk" d="([^"]*)"/)[1];
  const stems = [...whisk.matchAll(/M(-?[\d.]+) (-?[\d.]+)V(-?[\d.]+)/g)].map((m) => m.slice(1).map(Number));
  assert.equal(stems.length, bins.rows.length);
  bins.rows.forEach((r, i) => {
    assert.ok(Math.abs(stems[i][0] - px(r.meanForecast)) < 0.06, `stem x of bin ${i}`);
    assert.ok(Math.abs(stems[i][1] - py(r.wilsonLo)) < 0.06 && Math.abs(stems[i][2] - py(r.wilsonHi)) < 0.06, `stem ends of bin ${i}`);
    assert.ok(stems[i][1] >= stems[i][2], 'the lower end is lower on the page');
  });
  const dots = [...out.svg.matchAll(/class="bin" cx="(-?[\d.]+)" cy="(-?[\d.]+)"/g)].map((m) => [Number(m[1]), Number(m[2])]);
  bins.rows.forEach((r, i) => { assert.ok(Math.abs(dots[i][0] - px(r.meanForecast)) < 0.06 && Math.abs(dots[i][1] - py(r.observed)) < 0.06, `dot of bin ${i}`); });
});

test('the band of the calibration curve is one closed shape: the upper edge forwards, the lower edge back, then Z', () => {
  const curve = coverageCurve(intData(300, 8, 1.2));
  const out = calibrationSvg({ curve });
  const band = out.svg.match(/<path class="band" d="([^"]*)"/)[1];
  assert.ok(band.startsWith('M') && band.endsWith('Z'));
  assert.equal((band.match(/[ML]/g) || []).length, 2 * curve.length);
  const pts = [...band.matchAll(/(-?[\d.]+) (-?[\d.]+)/g)].map((m) => [Number(m[1]), Number(m[2])]);
  const py = (v) => M.t + SIZE - v * SIZE;
  assert.ok(Math.abs(pts[0][1] - py(curve[0].hi)) < 0.06 && Math.abs(pts[2 * curve.length - 1][1] - py(curve[0].lo)) < 0.06);
});

test('histogram bars fill the width of the plot with a pixel between them, and the tallest bar does not touch the top of the plot', () => {
  const out = histogramSvg({ counts: [5, 40, 12, 30], xTitle: 'x' });
  const bars = [...out.svg.matchAll(/class="bar" x="([\d.]+)" y="([\d.-]+)" width="([\d.]+)"/g)].map((m) => m.slice(1).map(Number));
  assert.equal(bars.length, 4);
  assert.ok(Math.abs(bars[0][0] - (M.l + 1)) < 0.06);
  assert.ok(Math.abs(bars[3][0] + bars[3][2] - (M.l + SIZE - 1)) < 0.11, `${bars[3][0] + bars[3][2]} against ${M.l + SIZE - 1}`);
  assert.ok(bars[1][1] > HM.t + 0.5, 'head room above the tallest bar');
});
