import test from 'node:test';
import assert from 'node:assert/strict';
import { rng, percentile, spearman, validateReliability, buildData, corp, binned, bandRun, spreadError, leaveOneGroupOut, LIMITS } from '../src/core.js';

const make = (doc) => { const v = validateReliability(doc); assert.equal(v.ok, true, v.errors.join('; ')); return buildData(v.doc); };

test('percentile interpolates between the two nearest ranks, as numpy.percentile does', () => {
  // numpy.percentile([1, 2, 3, 4, 10], q) for these q: 1, 1.4, 2, 3, 7.6, 10 ; and a two-value list
  const v = [1, 2, 3, 4, 10];
  for (const [q, want] of [[0, 1], [10, 1.4], [25, 2], [50, 3], [90, 7.6], [100, 10]]) assert.ok(Math.abs(percentile(v, q) - want) < 1e-12, `${q}`);
  assert.equal(percentile([10, 20], 25), 12.5);
  assert.equal(percentile([5], 80), 5);
  assert.equal(percentile([], 50), null);
});

/** The isotonic fit at each distinct forecast, by the min-max formula (shares nothing with pool-adjacent-violators). */
function minMax(c, s) {
  const u = c.length, avg = (a, b) => { let sc = 0, cc = 0; for (let j = a; j <= b; j++) { sc += s[j]; cc += c[j]; } return sc / cc; };
  return Array.from({ length: u }, (_, i) => { let best = -Infinity; for (let a = 0; a <= i; a++) { let low = Infinity; for (let b = i; b < u; b++) low = Math.min(low, avg(a, b)); best = Math.max(best, low); } return best; });
}

test('the test of calibration and its band are the documented procedure: outcomes drawn forecast by forecast in order of forecast with the seeded generator, refitted, scored, and the band is the central share of the fits (an independent re-run)', () => {
  const r0 = rng(99), f = [], o = [];
  for (let i = 0; i < 70; i++) { const x = Math.round(r0() * 12) / 12; f.push(x); o.push(r0() < x * 0.8 ? 1 : 0); }
  const d = make({ kind: 'probability', forecast: f, outcome: o });
  const reps = 60, seed = 5, band = 0.8;
  const got = bandRun(d, { reps, seed, band });
  // the same thing worked out here: points sorted by forecast (ties by position in the file), one draw per point in that order
  const order = f.map((x, i) => i).sort((a, b) => f[a] - f[b] || a - b);
  const xs = [...new Set(f)].sort((a, b) => a - b);
  const c = xs.map((x) => f.filter((v) => v === x).length);
  const brier = (s) => xs.reduce((t, x, j) => t + (c[j] - s[j]) * x * x + s[j] * (1 - x) * (1 - x), 0) / f.length;
  const obsFit = minMax(c, xs.map((x) => f.reduce((t, v, i) => t + (v === x ? o[i] : 0), 0)));
  const s0 = xs.map((x) => f.reduce((t, v, i) => t + (v === x ? o[i] : 0), 0));
  const mcbOf = (s, fit) => brier(s) - xs.reduce((t, x, j) => t + c[j] * (fit[j] * (1 - fit[j])), 0) / f.length;
  const observedMcb = mcbOf(s0, obsFit);
  const r = rng(seed), fits = [];
  let atLeast = 0;
  for (let k = 0; k < reps; k++) {
    const s = new Array(xs.length).fill(0);
    for (const i of order) if (r() < f[i]) s[xs.indexOf(f[i])]++;
    const fit = minMax(c, s);
    fits.push(fit);
    if (mcbOf(s, fit) >= observedMcb - 1e-12) atLeast++;
  }
  assert.equal(got.pValue, (1 + atLeast) / (reps + 1));
  const a = ((1 - band) / 2) * 100;
  for (let q = 0; q < got.x.length; q++) {
    const j = xs.indexOf(got.x[q]);
    const col = fits.map((fit) => fit[j]).sort((p, z) => p - z);
    assert.ok(Math.abs(got.lo[q] - percentile(col, a)) < 1e-12, `lower end at ${got.x[q]}`);
    assert.ok(Math.abs(got.hi[q] - percentile(col, 100 - a)) < 1e-12, `upper end at ${got.x[q]}`);
  }
  assert.equal(got.x.length, xs.length);
});

test('the bootstrap of the spread-error correlation is the documented procedure: resample the points with replacement with the seeded generator, correlate, take the percentile interval (an independent re-run)', () => {
  const r0 = rng(21), mean = [], sd = [], obs = [];
  for (let i = 0; i < 40; i++) { const s = 0.2 + r0(); mean.push(0); sd.push(s); obs.push((r0() - 0.5) * s * 4); }
  const d = make({ kind: 'interval', mean, sd, observed: obs });
  const reps = 50, seed = 3, confidence = 0.9;
  const got = spreadError(d, { reps, seed, confidence });
  const err = obs.map((v) => Math.abs(v));
  assert.ok(Math.abs(got.rho - spearman(sd, err)) < 1e-15);
  const r = rng(seed), boot = [];
  for (let k = 0; k < reps; k++) {
    const a = [], b = [];
    for (let p = 0; p < 40; p++) { const j = Math.floor(r() * 40); a.push(sd[j]); b.push(err[j]); }
    boot.push(spearman(a, b));
  }
  boot.sort((p, q) => p - q);
  const alpha = ((1 - confidence) / 2) * 100;
  assert.ok(Math.abs(got.lo - percentile(boot, alpha)) < 1e-12, `${got.lo} against ${percentile(boot, alpha)}`);
  assert.ok(Math.abs(got.hi - percentile(boot, 100 - alpha)) < 1e-12);
});

test('in the correction, an observation exactly at the factor is inside, and the count follows the rule of the quantile', () => {
  // two groups with the same standardised errors 1, 2, 3 (mean 0, sd 1): level 0.5 with n = 3 calibration scores gives need = 2,
  // so the factor is the (need + 1)-th = 3rd smallest score, 3, and the error of 3 is on the edge and counts as inside
  const d = make({ kind: 'interval', mean: [0, 0, 0, 0, 0, 0], sd: [1, 1, 1, 1, 1, 1], observed: [1, -2, 3, 1, -2, 3], group: { values: ['a', 'a', 'a', 'b', 'b', 'b'] } });
  const r = leaveOneGroupOut(d, 0.5);
  for (const g of r.perGroup) { assert.equal(g.q, 3); assert.equal(g.k, 3); assert.equal(g.nCalibration, 3); }
  assert.equal(r.pooled.k, 6);
});

test('a group of exactly 30 forecasts gets no warning, one of 29 does', () => {
  const group = (n) => ({ kind: 'probability', forecast: Array.from({ length: 60 }, (_, i) => (i + 0.5) / 60), outcome: Array.from({ length: 60 }, (_, i) => i % 2), group: { values: Array.from({ length: 60 }, (_, i) => (i < n ? 'x' : 'y')) } });
  assert.ok(!validateReliability(group(30)).warnings.some((w) => w.includes('"x"')), 'x has 30');
  assert.ok(validateReliability(group(29)).warnings.some((w) => w.includes('"x"') && w.includes('fewer than 30')));
});

test('equal-count bins cut after floor(g n / bins) points: ten distinct forecasts in three bins make 3, 3 and 4', () => {
  const f = Array.from({ length: 10 }, (_, i) => (i + 0.5) / 10);
  const b = binned(make({ kind: 'probability', forecast: f, outcome: f.map((_, i) => i % 2) }), { mode: 'count', bins: 3 });
  assert.deepEqual(b.rows.map((r) => r.n), [3, 3, 4]);
  const c = binned(make({ kind: 'probability', forecast: f.concat(f.slice(0, 2)), outcome: new Array(12).fill(1).map((_, i) => i % 2) }), { mode: 'count', bins: 4 });
  assert.equal(c.rows.reduce((t, r) => t + r.n, 0), 12);
  assert.ok(c.rows.length <= 4);
});

test('limits of the validator at the edge of a forecast: a hair above 1 and a hair below 0 are refused', () => {
  for (const v of [1.00001, 1 + 1e-12, -1e-12, -0.00001]) assert.equal(validateReliability({ kind: 'probability', forecast: [v], outcome: [1] }).ok, false, String(v));
  for (const v of [0, 1, 1e-12, 1 - 1e-12]) assert.equal(validateReliability({ kind: 'probability', forecast: [v], outcome: [1] }).ok, true, String(v));
  assert.ok(LIMITS.points > 0);
});
