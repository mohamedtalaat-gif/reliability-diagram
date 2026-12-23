import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { gzipSync } from 'node:zlib';
import { LIMITS, rng, validateReliability, buildData, corp, binned, bandRunner, bandRun, coverageCurve, pit, intervalScores, leaveOneGroupOut, spreadErrorRunner, provenance } from '../src/core.js';
import { probabilitySvg, calibrationSvg } from '../src/draw.js';

// Budgets. I measured each value on 11 December 2026 and added a margin. When a feature needs more, I raise the number here
// in the same change, so growth is something I decide and not an accident. The timings are medians on an Apple laptop with Node 24.
// source shipped to the page: 89,762 bytes (28,175 gzipped); demo data 41,023 bytes (7,577 gzipped)
// a document at the limits (200,000 forecasts): check 30 ms, compile 5 ms, isotonic curve 40 ms, a draw of the test 3.5 ms,
//   a resample of the spread-error bootstrap 80 ms, record 160 to 280 ms
const BUDGET = { rawBytes: 95000, gzipBytes: 30000, demoRawBytes: 45000, demoGzipBytes: 8500, loadMs: 400, curveMs: 400, drawStepMs: 40, resampleMs: 400, logoMs: 400, recordMs: 3000, svgMs: 100 };

const SRC = new URL('../src/', import.meta.url);
const files = readdirSync(SRC).filter((f) => f.endsWith('.js'));
const median = (a) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];

test('the code shipped to the page stays within its size budget', (t) => {
  let raw = 0, gz = 0;
  for (const f of files) {
    const b = readFileSync(new URL(f, SRC));
    raw += b.length;
    gz += gzipSync(b, { level: 9 }).length;
  }
  t.diagnostic(`source ${raw} bytes, ${gz} gzipped, in ${files.length} files`);
  assert.ok(raw <= BUDGET.rawBytes, `${raw} bytes raw is over the budget of ${BUDGET.rawBytes}`);
  assert.ok(gz <= BUDGET.gzipBytes, `${gz} bytes gzipped is over the budget of ${BUDGET.gzipBytes}`);
});

test('the demo data stay within their size budget', (t) => {
  let raw = 0, gz = 0;
  for (const f of ['probability.json', 'interval.json']) {
    const b = readFileSync(new URL(`../demo/${f}`, import.meta.url));
    raw += b.length;
    gz += gzipSync(b, { level: 9 }).length;
  }
  t.diagnostic(`demo data ${raw} bytes, ${gz} gzipped`);
  assert.ok(raw <= BUDGET.demoRawBytes, `${raw} bytes is over ${BUDGET.demoRawBytes}`);
  assert.ok(gz <= BUDGET.demoGzipBytes, `${gz} gzipped is over ${BUDGET.demoGzipBytes}`);
});

test('nothing is loaded from another origin and nothing is stored: no remote import, fetch or script, no storage, no cookie, no beacon', () => {
  const texts = [...files.map((f) => readFileSync(new URL(f, SRC), 'utf8')), readFileSync(new URL('../demo/index.html', import.meta.url), 'utf8')];
  for (const s of texts) {
    assert.doesNotMatch(s, /(?:import|from)\s*\(?\s*['"`]https?:/);
    assert.doesNotMatch(s, /fetch\(\s*['"`]https?:/);
    assert.doesNotMatch(s, /<(?:script|link)[^>]+(?:src|href)=["']https?:/);
    assert.doesNotMatch(s, /@import\s+url\(\s*['"]?https?:/);
    assert.doesNotMatch(s, /XMLHttpRequest|sendBeacon|WebSocket|new EventSource|navigator\.(?:geolocation|clipboard)|document\.cookie|localStorage|sessionStorage|indexedDB/);
  }
});

test('a chart fits a phone: the drawing may shrink to 320 pixels or less, so that no axis is hidden behind a scroll at a width of 390', () => {
  const text = readFileSync(new URL('reliability-diagram.js', SRC), 'utf8');
  const rule = text.match(/\n\s*svg\s*\{([^}]*)\}/);
  assert.ok(rule, 'the rule for svg is not found');
  const min = rule[1].match(/min-width:\s*(\d+)px/);
  assert.ok(min && Number(min[1]) <= 320, `the drawing may not be narrower than ${min ? min[1] : 'its container'} pixels`);
});

test('the component file is valid JavaScript and imports only its own files; the core and the drawing have no DOM', () => {
  const r = spawnSync(process.execPath, ['--check', new URL('../src/reliability-diagram.js', import.meta.url).pathname], { encoding: 'utf8' });
  assert.equal(r.status, 0, r.stderr);
  const text = readFileSync(new URL('reliability-diagram.js', SRC), 'utf8');
  const imports = [...text.matchAll(/from\s+'([^']+)'/g)].map((m) => m[1]);
  assert.deepEqual(imports.sort(), ['./core.js', './draw.js']);
  for (const spec of imports) assert.ok(files.includes(spec.slice(2)), `${spec} is not a file of src`);
  for (const f of ['core.js', 'draw.js', 'sha256.js']) assert.doesNotMatch(readFileSync(new URL(f, SRC), 'utf8'), /\b(?:document\.(?:create|query|get|body|cookie)|window\.|navigator\.|HTMLElement|customElements|addEventListener|requestAnimationFrame)/, `${f} touches the DOM`);
});

test('a document at the limits is checked, compiled, fitted, resampled, recorded and drawn within the time budget', (t) => {
  const n = LIMITS.points;
  const r = rng(3), f = new Array(n), o = new Array(n), g = new Array(n);
  for (let i = 0; i < n; i++) { f[i] = r(); o[i] = r() < f[i] ? 1 : 0; g[i] = `g${i % 5}`; }
  const doc = { kind: 'probability', forecast: f, outcome: o, group: { values: g } };
  const time = (fn, k = 5) => { fn(); const a = []; for (let i = 0; i < k; i++) { const t0 = performance.now(); fn(); a.push(performance.now() - t0); } return median(a); };
  const load = time(() => { buildData(validateReliability(doc).doc); });
  const d = buildData(validateReliability(doc).doc);
  const curve = time(() => { d.cache.clear(); corp(d); binned(d); });
  const run = bandRunner(d, { reps: 30, seed: 1 });
  const t1 = performance.now(); run.step(30); const step = (performance.now() - t1) / 30;
  const t2 = performance.now(); provenance(doc); const rec = performance.now() - t2;
  const c = corp(d);
  const svg = time(() => { probabilitySvg({ curve: c, bins: binned(d), band: bandRun(d, { reps: 3, seed: 1 }) }); }, 3) - time(() => { bandRun(d, { reps: 3, seed: 1 }); }, 3);
  t.diagnostic(`${n} forecasts: check + compile ${load.toFixed(0)} ms; curve and bins ${curve.toFixed(0)} ms; a draw of the test ${step.toFixed(1)} ms; record ${rec.toFixed(0)} ms; drawing ${Math.max(0, svg).toFixed(0)} ms`);
  assert.ok(load <= BUDGET.loadMs, `loading took ${load} ms, over ${BUDGET.loadMs}`);
  assert.ok(curve <= BUDGET.curveMs, `the curve took ${curve} ms, over ${BUDGET.curveMs}`);
  assert.ok(step <= BUDGET.drawStepMs, `a draw took ${step} ms, over ${BUDGET.drawStepMs}`);
  assert.ok(rec <= BUDGET.recordMs, `the record took ${rec} ms, over ${BUDGET.recordMs}`);
  assert.ok(svg <= BUDGET.svgMs, `drawing took ${svg} ms, over ${BUDGET.svgMs}`);
});

test('an interval document at the limits: coverage curve, PIT, scores, the conformal correction and a bootstrap resample are within the time budget', (t) => {
  const n = LIMITS.points;
  const r = rng(4), gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  const mean = [], sd = [], obs = [], g = [];
  for (let i = 0; i < n; i++) { const m = gauss(), s = 0.2 + r(); mean.push(m); sd.push(s); obs.push(m + 1.3 * s * gauss()); g.push(`r${i % 4}`); }
  const d = buildData(validateReliability({ kind: 'interval', mean, sd, observed: obs, group: { values: g } }).doc);
  const time = (fn, k = 3) => { fn(); const a = []; for (let i = 0; i < k; i++) { const t0 = performance.now(); fn(); a.push(performance.now() - t0); } return median(a); };
  const all = time(() => { coverageCurve(d); pit(d); intervalScores(d); });
  const logo = time(() => leaveOneGroupOut(d, 0.9));
  const run = spreadErrorRunner(d, { reps: 4, seed: 1 });
  const t1 = performance.now(); run.step(4); const resample = (performance.now() - t1) / 4;
  t.diagnostic(`${n} forecasts: curve, PIT and scores ${all.toFixed(0)} ms; correction ${logo.toFixed(0)} ms; one resample ${resample.toFixed(0)} ms`);
  assert.ok(all <= BUDGET.curveMs, `${all} ms, over ${BUDGET.curveMs}`);
  assert.ok(logo <= BUDGET.logoMs, `${logo} ms, over ${BUDGET.logoMs}`);
  assert.ok(resample <= BUDGET.resampleMs, `a resample took ${resample} ms, over ${BUDGET.resampleMs}`);
  calibrationSvg({ curve: coverageCurve(d) });
});
