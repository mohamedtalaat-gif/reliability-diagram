import test from 'node:test';
import assert from 'node:assert/strict';
import { rng, validateReliability, buildData, corp, binned, forecastHistogram, logScore, bandRunner, bandRun, pav, wilson, LIMITS } from '../src/core.js';

const make = (forecast, outcome, group = null) => {
  const doc = { kind: 'probability', forecast, outcome };
  if (group) doc.group = { values: group };
  const v = validateReliability(doc);
  assert.equal(v.ok, true, v.errors.join('; '));
  return buildData(v.doc);
};

/** Forecasts with a stated reliability: outcome ~ Bernoulli(shape(x)), from a seeded generator of the test's own. */
function simulate(n, seed, shape = (x) => x, rounding = null) {
  let s = seed;
  const r = () => { s = (s * 1664525 + 1013904223) % 4294967296; return s / 4294967296; };
  const f = [], o = [];
  for (let i = 0; i < n; i++) {
    let x = r();
    if (rounding) x = Math.round(x * rounding) / rounding;
    f.push(x);
    o.push(r() < shape(x) ? 1 : 0);
  }
  return { f, o };
}

/** The isotonic fit by the min-max formula, which shares no step with pool-adjacent-violators: fit_i = max over s <= i of min over t >= i of the average of s..t. */
function minMaxFit(c, s) {
  const u = c.length;
  const avg = (a, b) => { let sc = 0, cc = 0; for (let j = a; j <= b; j++) { sc += s[j]; cc += c[j]; } return sc / cc; };
  return Array.from({ length: u }, (_, i) => {
    let best = -Infinity;
    for (let a = 0; a <= i; a++) { let low = Infinity; for (let b = i; b < u; b++) low = Math.min(low, avg(a, b)); best = Math.max(best, low); }
    return best;
  });
}

test('the isotonic fit equals the min-max formula on 60 random sets of forecasts, with ties and extremes', () => {
  for (let seed = 1; seed <= 60; seed++) {
    const n = 8 + (seed % 13) * 3;
    const { f, o } = simulate(n, seed * 7919, (x) => Math.min(1, Math.max(0, 0.5 + 0.9 * (x - 0.5) + 0.2 * Math.sin(9 * x))), seed % 3 === 0 ? 6 : null);
    const d = buildData(validateReliability({ kind: 'probability', forecast: f, outcome: o }).doc);
    const r = corp(d);
    // distinct forecasts, the events and the counts for each, worked out directly
    const xs = [...new Set(f)].sort((a, b) => a - b);
    const c = xs.map((x) => f.filter((v) => v === x).length);
    const s = xs.map((x) => f.reduce((t, v, i) => t + (v === x ? o[i] : 0), 0));
    assert.deepEqual([...r.x], xs, `seed ${seed}`);
    assert.deepEqual([...r.count], c, `seed ${seed}`);
    const want = minMaxFit(c, s);
    for (let j = 0; j < xs.length; j++) assert.ok(Math.abs(r.fit[j] - want[j]) < 1e-12, `seed ${seed}, forecast ${xs[j]}: ${r.fit[j]} against ${want[j]}`);
  }
});

test('the recalibrated forecasts never decrease, and their means in each block equal the observed frequency of the block', () => {
  for (let seed = 1; seed <= 30; seed++) {
    const { f, o } = simulate(200, seed, (x) => 1 - x);
    const r = corp(make(f, o));
    for (let j = 1; j < r.fit.length; j++) assert.ok(r.fit[j] >= r.fit[j - 1], `seed ${seed}: decreasing at ${j}`);
    let total = 0, ones = 0;
    for (let j = 0; j < r.fit.length; j++) { total += r.fit[j] * r.count[j]; ones += r.events[j]; }
    assert.ok(Math.abs(total - ones) < 1e-9, 'the fit has the same total as the outcomes');
  }
});

test('Brier = miscalibration - discrimination + uncertainty holds for every set, and neither part is negative (500 random sets)', () => {
  for (let seed = 1; seed <= 500; seed++) {
    const n = 2 + (seed % 40) * 5;
    const { f, o } = simulate(n, seed * 31, (x) => (seed % 4 === 0 ? x : seed % 4 === 1 ? 1 - x : seed % 4 === 2 ? 0.5 : x * x), seed % 5 === 0 ? 4 : null);
    const r = corp(make(f, o));
    assert.ok(Math.abs(r.mcb - r.dsc + r.unc - r.brier) < 1e-13, `seed ${seed}: ${r.mcb} - ${r.dsc} + ${r.unc} against ${r.brier}`);
    assert.ok(r.mcb >= 0 && r.dsc >= 0, `seed ${seed}: ${r.mcb}, ${r.dsc}`);
    assert.ok(r.dsc <= r.unc + 1e-15, 'discrimination cannot exceed uncertainty');
    // the Brier score, worked out point by point
    let b = 0;
    f.forEach((x, i) => { b += (x - o[i]) ** 2; });
    assert.ok(Math.abs(r.brier - b / n) < 1e-13, `seed ${seed}: Brier`);
  }
});

test('forecasts that are exactly the outcomes have no miscalibration and all the discrimination; a constant forecast has no discrimination', () => {
  const o = [0, 1, 1, 0, 1, 0, 0, 1, 1, 1];
  const perfect = corp(make(o.slice(), o));
  assert.equal(perfect.brier, 0);
  assert.equal(perfect.mcb, 0);
  assert.ok(Math.abs(perfect.dsc - perfect.unc) < 1e-15);
  const flat = corp(make(o.map(() => 0.6), o));
  assert.equal(flat.dsc, 0);
  assert.ok(flat.mcb < 1e-15, 'a constant forecast equal to the base rate is calibrated');
  const off = corp(make(o.map(() => 0.9), o));
  assert.ok(Math.abs(off.mcb - (0.9 - 0.6) ** 2) < 1e-15, 'a constant forecast of 0.9 for a base rate of 0.6 is wrong by (0.9 - 0.6) squared');
  assert.ok(Math.abs(flat.mcb - (flat.brier - flat.unc)) < 1e-15, 'with no discrimination, miscalibration is Brier - uncertainty');
  assert.ok(Math.abs(flat.base - 0.6) < 1e-15);
  assert.equal(flat.x.length, 1);
  assert.equal(flat.fit[0], 0.6);
});

test('a forecast of the base rate and nothing else is calibrated in the mean, and its curve is one point', () => {
  const r = corp(make([0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]));
  assert.equal(r.mcb < 1e-15, true);
  assert.equal(r.dsc, 0);
  assert.equal(r.fit[0], 0.3);
});

test('an overconfident forecast shows up as miscalibration and a calibrated one does not (large seeded samples)', () => {
  const over = corp(make(...Object.values(simulate(4000, 11, (x) => 0.5 + 0.4 * (x - 0.5)))));
  const good = corp(make(...Object.values(simulate(4000, 12, (x) => x))));
  assert.ok(over.mcb > 0.015, `overconfident miscalibration ${over.mcb}`);
  assert.ok(good.mcb < 0.003, `calibrated miscalibration ${good.mcb}`);
  assert.ok(good.dsc > 0.05, 'the calibrated forecast discriminates');
});

test('groups are separate: the diagram of a group is the diagram of its own forecasts', () => {
  const { f, o } = simulate(120, 5, (x) => x);
  const g = f.map((_, i) => (i % 3 === 0 ? 'a' : 'b'));
  const d = make(f, o, g);
  const only = (name) => corp(make(f.filter((_, i) => g[i] === name), o.filter((_, i) => g[i] === name)));
  d.groups.names.forEach((name, k) => {
    const r = corp(d, k), w = only(name);
    assert.equal(r.n, w.n);
    assert.deepEqual([...r.fit], [...w.fit]);
    assert.equal(r.brier, w.brier);
    assert.equal(r.mcb, w.mcb);
  });
  assert.throws(() => corp(d, 2), RangeError);
  assert.throws(() => corp(make(f, o), 0), RangeError);
});

test('pool adjacent violators decides on whole numbers: equal means are not a violation, and the result is the same in any block order of equal means', () => {
  const b = pav(Float64Array.from([1, 1, 2]), Float64Array.from([2, 2, 4]));
  assert.equal(b.nb, 3, 'equal means 0.5, 0.5, 0.5 stay as they came');
  const c = pav(Float64Array.from([3, 1]), Float64Array.from([4, 4]));
  assert.equal(c.nb, 1);
  assert.equal(c.sum[0], 4); assert.equal(c.cnt[0], 8);
  const e = pav(Float64Array.from([0, 3, 1, 4]), Float64Array.from([2, 4, 4, 4]));
  assert.deepEqual([...e.start.slice(0, e.nb)], [0, 1, 3]);
  assert.deepEqual([...e.end.slice(0, e.nb)], [1, 3, 4]);
});

// ---- the binned view --------------------------------------------------------------------------------------------------

test('equal-width bins put 1 in the last bin, a forecast on an edge in the upper bin, and empty bins are left out', () => {
  const d = make([0, 0.05, 0.1, 0.95, 1, 1, 0.5], [0, 1, 0, 1, 1, 0, 1]);
  const b = binned(d, { mode: 'width', bins: 10 });
  assert.deepEqual(b.rows.map((r) => [r.bin, r.n]), [[0, 2], [1, 1], [5, 1], [9, 3]]);
  assert.equal(b.rows[3].lo, 0.95); assert.equal(b.rows[3].hi, 1);
  assert.deepEqual(b.rows.map((r) => r.events), [1, 0, 1, 2]);
});

test('the binned view equals a direct computation over the points (width and count, 40 random sets), including the expected calibration error', () => {
  for (let seed = 1; seed <= 40; seed++) {
    const n = 30 + seed * 7;
    const bins = [2, 3, 5, 10, 20][seed % 5];
    const { f, o } = simulate(n, seed * 101, (x) => x ** 1.3, seed % 2 ? 20 : null);
    const d = make(f, o);
    const w = binned(d, { mode: 'width', bins });
    // directly: each point to its bin
    const byBin = new Map();
    f.forEach((x, i) => { const k = Math.min(Math.floor(x * bins), bins - 1); if (!byBin.has(k)) byBin.set(k, []); byBin.get(k).push(i); });
    let ece = 0, mce = 0;
    const rows = [...byBin.keys()].sort((a, b) => a - b).map((k) => {
      const idx = byBin.get(k);
      const mean = idx.reduce((t, i) => t + f[i], 0) / idx.length;
      const obs = idx.reduce((t, i) => t + o[i], 0) / idx.length;
      ece += (idx.length / n) * Math.abs(obs - mean); mce = Math.max(mce, Math.abs(obs - mean));
      return { n: idx.length, mean, obs, k: idx.reduce((t, i) => t + o[i], 0) };
    });
    assert.equal(w.rows.length, rows.length, `seed ${seed}`);
    w.rows.forEach((r, j) => {
      assert.equal(r.n, rows[j].n); assert.equal(r.events, rows[j].k);
      assert.ok(Math.abs(r.meanForecast - rows[j].mean) < 1e-12 && Math.abs(r.observed - rows[j].obs) < 1e-12, `seed ${seed} bin ${j}`);
      const wil = wilson(r.events, r.n);
      assert.ok(r.wilsonLo === wil.lo && r.wilsonHi === wil.hi);
    });
    assert.ok(Math.abs(w.ece - ece) < 1e-12 && Math.abs(w.mce - mce) < 1e-12, `seed ${seed}: ECE`);
    assert.equal(w.rows.reduce((t, r) => t + r.n, 0), n);
    // the count mode covers every point exactly once, in order of forecast
    const c = binned(d, { mode: 'count', bins });
    assert.equal(c.rows.reduce((t, r) => t + r.n, 0), n, `seed ${seed}: count mode covers all points`);
    for (let j = 1; j < c.rows.length; j++) assert.ok(c.rows[j].lo > c.rows[j - 1].hi, `seed ${seed}: equal forecasts are not split between bins ${j - 1} and ${j}`);
    assert.ok(c.rows.length <= bins);
  }
});

test('equal-count bins keep equal forecasts together, and give bins of nearly equal size when the forecasts are all different', () => {
  const d = make([0.1, 0.1, 0.1, 0.2, 0.3, 0.3], [0, 1, 0, 1, 1, 0]);
  const b = binned(d, { mode: 'count', bins: 3 });
  assert.deepEqual(b.rows.map((r) => r.n), [3, 1, 2]);
  const n = 103;
  const f = Array.from({ length: n }, (_, i) => (i + 0.5) / n);
  const e = binned(make(f, f.map((x, i) => i % 2)), { mode: 'count', bins: 10 });
  assert.equal(e.rows.length, 10);
  const sizes = e.rows.map((r) => r.n);
  assert.ok(Math.max(...sizes) - Math.min(...sizes) <= 1, `sizes ${sizes}`);
  assert.equal(sizes.reduce((a, b2) => a + b2, 0), n);
});

test('a binned view of one distinct forecast is one bin, and the options are checked', () => {
  const d = make([0.4, 0.4, 0.4], [1, 0, 0]);
  for (const mode of ['width', 'count']) assert.equal(binned(d, { mode, bins: 7 }).rows.length, 1);
  assert.throws(() => binned(d, { mode: 'quantile' }), RangeError);
  assert.throws(() => binned(d, { bins: 0 }), RangeError);
  assert.throws(() => binned(d, { bins: LIMITS.bins + 1 }), RangeError);
  assert.throws(() => binned(d, { bins: 2.5 }), RangeError);
  assert.throws(() => forecastHistogram(d, 0), RangeError);
});

test('the histogram of the forecasts counts every point once', () => {
  const { f, o } = simulate(500, 3, (x) => x);
  const h = forecastHistogram(make(f, o), 20);
  assert.equal(h.counts.reduce((a, b) => a + b, 0), 500);
  assert.equal(forecastHistogram(make([1, 1, 0], [1, 1, 0]), 4).counts[3], 2);
});

// ---- the logarithmic score -------------------------------------------------------------------------------------------------

test('the log score is the mean of -ln of the probability given to what happened, and is undefined (not infinite) when a forecast of 0 or 1 was wrong', () => {
  const d = make([0.9, 0.2, 0.5], [1, 0, 1]);
  const want = (-Math.log(0.9) - Math.log(0.8) - Math.log(0.5)) / 3;
  assert.ok(Math.abs(logScore(d).mean - want) < 1e-15);
  assert.equal(logScore(make([1, 0], [1, 0])).mean, 0, 'certain and right');
  const bad = logScore(make([1, 0, 0.5], [0, 1, 1]));
  assert.equal(bad.mean, null);
  assert.equal(bad.certainWrong, 2);
});

// ---- the resampling: the test and the band -------------------------------------------------------------------------

test('the seeded generator gives the same numbers as an independent copy of mulberry32, and its first numbers are pinned', () => {
  const r = rng(1);
  assert.deepEqual([r(), r(), r()], [0.6270739405881613, 0.002735721180215478, 0.5274470399599522]);
  const independent = (seed) => {
    let a = seed | 0;
    return () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };
  for (const seed of [0, 1, 42, 2 ** 31, 2 ** 32 - 1]) {
    const a = rng(seed), b = independent(seed);
    for (let i = 0; i < 1000; i++) assert.equal(a(), b(), `seed ${seed}, draw ${i}`);
  }
  const x = rng(5), y = rng(6);
  assert.notEqual(x(), y());
});

test('the test of calibration is repeatable: the same seed gives the same p-value and band, another seed another', () => {
  const d = make(...Object.values(simulate(300, 9, (x) => x)));
  const a = bandRun(d, { reps: 99, seed: 7 }), b = bandRun(d, { reps: 99, seed: 7 }), c = bandRun(d, { reps: 99, seed: 8 });
  assert.deepEqual(a, b);
  assert.notDeepEqual([...a.lo], [...c.lo]);
});

test('a run in slices equals a run in one go, whatever the slice sizes', () => {
  const d = make(...Object.values(simulate(250, 21, (x) => x ** 1.5)));
  const whole = bandRun(d, { reps: 60, seed: 3 });
  for (const size of [1, 7, 13, 60]) {
    const r = bandRunner(d, { reps: 60, seed: 3 });
    assert.equal(r.done, false);
    while (!r.done) r.step(size);
    assert.deepEqual(r.result(), whole, `slices of ${size}`);
    assert.deepEqual(r.progress(), { done: 60, total: 60 });
  }
  const r = bandRunner(d, { reps: 10 });
  r.step(3);
  assert.throws(() => r.result(), RangeError);
  assert.deepEqual(r.progress(), { done: 3, total: 10 });
  r.step(1000);
  assert.equal(r.done, true);
  r.step(5);
  assert.deepEqual(r.progress(), { done: 10, total: 10 });
});

test('the p-value is (1 + draws at least as miscalibrated) / (draws + 1): between 1 / (draws + 1) and 1', () => {
  const bad = make(...Object.values(simulate(3000, 4, (x) => 0.5 + 0.2 * (x - 0.5))));
  const r = bandRun(bad, { reps: 49, seed: 1 });
  assert.equal(r.pValue, 1 / 50, 'a plainly overconfident forecast has the smallest p-value there can be');
  const perfect = make([0, 1, 0, 1, 1], [0, 1, 0, 1, 1]);
  const q = bandRun(perfect, { reps: 20, seed: 1 });
  assert.ok(q.pValue >= 1 / 21 && q.pValue <= 1);
  // forecasts of exactly 0 and 1 are never wrong in a draw, so the draws have no miscalibration either: every draw is as miscalibrated as the data
  assert.equal(q.pValue, 1);
});

test('under calibration the p-values are spread over (0, 1): 200 simulated calibrated sets, each tested with 99 draws', () => {
  const ps = [];
  for (let seed = 1; seed <= 200; seed++) {
    const d = make(...Object.values(simulate(150, seed * 13, (x) => x)));
    ps.push(bandRun(d, { reps: 99, seed: seed + 1000 }).pValue);
  }
  const share = (t) => ps.filter((p) => p <= t).length / ps.length;
  assert.ok(share(0.05) <= 0.12, `p <= 0.05 for ${share(0.05)} of the calibrated sets`);
  assert.ok(share(0.1) >= 0.04 && share(0.1) <= 0.2, `p <= 0.1 for ${share(0.1)}`);
  assert.ok(share(0.5) >= 0.38 && share(0.5) <= 0.62, `p <= 0.5 for ${share(0.5)}`);
  assert.ok(ps.every((p) => p >= 0.01 && p <= 1));
});

test('under miscalibration the test notices: 50 sets with a forecast that is too confident are nearly all rejected at 0.05', () => {
  let rejected = 0;
  for (let seed = 1; seed <= 50; seed++) {
    const d = make(...Object.values(simulate(400, seed * 17, (x) => 0.5 + 0.55 * (x - 0.5) + 0.05)));
    if (bandRun(d, { reps: 99, seed: seed + 5 }).pValue <= 0.05) rejected++;
  }
  assert.ok(rejected >= 40, `${rejected} of 50 rejected`);
});

test('the band is made of the stated share of the draws and is wider with a higher share; the curve of calibrated data stays inside it at most places', () => {
  const d = make(...Object.values(simulate(1500, 77, (x) => x)));
  const narrow = bandRun(d, { reps: 400, seed: 2, band: 0.5 }), wide = bandRun(d, { reps: 400, seed: 2, band: 0.95 });
  assert.equal(narrow.x.length, wide.x.length);
  for (let q = 0; q < wide.x.length; q++) {
    assert.ok(wide.lo[q] <= narrow.lo[q] + 1e-12 && wide.hi[q] >= narrow.hi[q] - 1e-12, `position ${q}`);
    assert.ok(wide.lo[q] <= wide.hi[q]);
  }
  const r = corp(d);
  // the fit at each band position, found from the curve
  const at = (x) => r.fit[[...r.x].indexOf(x)];
  let inside = 0;
  for (let q = 0; q < wide.x.length; q++) { const v = at(wide.x[q]); if (v >= wide.lo[q] - 1e-12 && v <= wide.hi[q] + 1e-12) inside++; }
  assert.ok(inside / wide.x.length >= 0.8, `${inside} of ${wide.x.length}`);
});

test('the band is evaluated at no more than LIMITS.bandPoints forecasts, spread evenly through the distinct values, the first and the last included', () => {
  const d = make(...Object.values(simulate(2000, 3, (x) => x)));
  const r = corp(d);
  const b = bandRun(d, { reps: 5, seed: 1 });
  assert.equal(b.x.length, LIMITS.bandPoints);
  assert.equal(b.x[0], r.x[0]);
  assert.equal(b.x[b.x.length - 1], r.x[r.x.length - 1]);
  for (let q = 1; q < b.x.length; q++) assert.ok(b.x[q] > b.x[q - 1]);
  const small = bandRun(make([0.2, 0.2, 0.8, 0.8, 0.5], [0, 1, 1, 1, 0]), { reps: 5 });
  assert.deepEqual([...small.x], [0.2, 0.5, 0.8]);
});

test('the options of the resampling are checked', () => {
  const d = make([0.2, 0.7], [0, 1]);
  assert.throws(() => bandRunner(d, { reps: 0 }), RangeError);
  assert.throws(() => bandRunner(d, { reps: LIMITS.reps + 1 }), RangeError);
  assert.throws(() => bandRunner(d, { reps: 1.5 }), RangeError);
  assert.throws(() => bandRunner(d, { seed: -1 }), RangeError);
  assert.throws(() => bandRunner(d, { seed: 2 ** 32 }), RangeError);
  assert.throws(() => bandRunner(d, { band: 1 }), RangeError);
  assert.throws(() => bandRunner(d, { band: 0 }), RangeError);
});

test('an interval file is refused by the probability functions, and a probability file by the interval ones', () => {
  const iv = buildData(validateReliability({ kind: 'interval', mean: [0, 1], sd: [1, 1], observed: [0.5, 2] }).doc);
  for (const f of [corp, binned, forecastHistogram, logScore, bandRunner]) assert.throws(() => f(iv), RangeError, f.name);
});
