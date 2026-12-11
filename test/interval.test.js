import test from 'node:test';
import assert from 'node:assert/strict';
import { rng, validateReliability, buildData, indicesOf, coverage, coverageCurve, CURVE_LEVELS, pit, intervalScores, spreadError, spreadErrorRunner, conformalQuantile, leaveOneGroupOut, zForLevel, phi, wilson, crpsNormal, LIMITS } from '../src/core.js';

const make = (mean, sd, observed, group = null) => {
  const doc = { kind: 'interval', mean, sd, observed };
  if (group) doc.group = { label: 'round', values: group };
  const v = validateReliability(doc);
  assert.equal(v.ok, true, v.errors.join('; '));
  return buildData(v.doc);
};

/** Normal draws (Box-Muller on the page's own seeded generator) for the simulations below: observed = mean + inflate * sd * N(0, 1). */
function simulate(n, seed, { inflate = 1, bias = 0, groups = 1 } = {}) {
  const r = rng(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  const mean = [], sd = [], obs = [], grp = [];
  for (let i = 0; i < n; i++) {
    const m = gauss(), s = 0.2 + r();
    const g = i % groups;
    const f = Array.isArray(inflate) ? inflate[g] : inflate;
    mean.push(m); sd.push(s); obs.push(m + bias * s + f * s * gauss()); grp.push(`g${g}`);
  }
  return { mean, sd, obs, grp };
}

test('coverage counts the points with |observed - mean| <= z sd, written out directly, at five levels, with the Wilson interval of the count', () => {
  const s = simulate(500, 3, { inflate: 1.3 });
  const d = make(s.mean, s.sd, s.obs);
  for (const L of [0.5, 0.8, 0.9, 0.95, 0.99]) {
    const z = zForLevel(L);
    let k = 0;
    for (let i = 0; i < 500; i++) if (Math.abs(s.obs[i] - s.mean[i]) <= z * s.sd[i]) k++;
    const r = coverage(d, L);
    assert.equal(r.k, k); assert.equal(r.n, 500); assert.equal(r.level, L);
    assert.equal(r.observed, k / 500);
    const w = wilson(k, 500);
    assert.equal(r.lo, w.lo); assert.equal(r.hi, w.hi);
  }
});

test('a point exactly on the edge of the interval is inside (the edge belongs to the interval)', () => {
  const z = zForLevel(0.9);
  const d = make([0, 0], [1, 1], [z, z * (1 + 1e-9)]);
  assert.equal(coverage(d, 0.9).k, 1);
});

test('coverage never decreases as the level rises, and runs from 0 towards 1', () => {
  const s = simulate(400, 8, { inflate: 2 });
  const curve = coverageCurve(make(s.mean, s.sd, s.obs));
  assert.equal(curve.length, 19);
  assert.deepEqual(curve.map((r) => r.level), CURVE_LEVELS);
  for (let i = 1; i < curve.length; i++) assert.ok(curve[i].k >= curve[i - 1].k);
  // errors twice as large as stated: coverage at level L is P(|Z| <= z_L / 2) = 2 phi(z_L / 2) - 1, e.g. 0.67 at 0.95
  for (const r of curve) assert.ok(Math.abs(r.observed - (2 * phi(r.z / 2) - 1)) < 0.08, `level ${r.level}: ${r.observed}`);
  assert.ok(curve[0].observed < 0.1 && curve[18].observed > 0.55);
});

test('calibrated forecasts lie on the diagonal: at every level of the curve the Wilson interval holds the nominal level most of the time (seeded, 20000 points)', () => {
  const s = simulate(20000, 42, { inflate: 1 });
  const curve = coverageCurve(make(s.mean, s.sd, s.obs), { confidence: 0.99 });
  const out = curve.filter((r) => r.level < r.lo || r.level > r.hi);
  assert.ok(out.length <= 2, `${out.length} of 19 levels outside their 99% intervals: ${out.map((r) => r.level)}`);
});

test('an overconfident forecast (spread too small) under-covers, an underconfident one over-covers, a biased one under-covers', () => {
  const at = (opts) => { const s = simulate(5000, 5, opts); return coverage(make(s.mean, s.sd, s.obs), 0.9); };
  assert.ok(at({ inflate: 2 }).hi < 0.9, 'too small a spread');
  assert.ok(at({ inflate: 0.5 }).lo > 0.9, 'too large a spread');
  assert.ok(at({ bias: 1 }).hi < 0.9, 'a bias');
});

test('the PIT counts every point once, is flat for a calibrated forecast, U-shaped for an overconfident one and hill-shaped for an underconfident one', () => {
  const flat = pit(make(...Object.values(simulate(20000, 1, { inflate: 1 })).slice(0, 3)), { bins: 10 });
  assert.equal(flat.counts.reduce((a, b) => a + b, 0), 20000);
  assert.equal(flat.expected, 2000);
  assert.ok(flat.counts.every((c) => c > 1800 && c < 2200), `flat: ${flat.counts}`);
  const u = pit(make(...Object.values(simulate(20000, 1, { inflate: 2.5 })).slice(0, 3)), { bins: 10 });
  assert.ok(u.counts[0] > 2 * u.expected && u.counts[9] > 2 * u.expected && u.counts[4] < u.expected, `overconfident: ${u.counts}`);
  const hill = pit(make(...Object.values(simulate(20000, 1, { inflate: 0.4 })).slice(0, 3)), { bins: 10 });
  assert.ok(hill.counts[4] > 2 * hill.expected && hill.counts[0] < hill.expected / 2, `underconfident: ${hill.counts}`);
});

test('the PIT of one value is the normal distribution function of its standardised error, in the bin it falls in; the last bin takes 1', () => {
  const d = make([0, 0, 0, 0], [1, 1, 1, 1], [0, 1.2815515655446004, -1.2815515655446004, 40]);
  const p = pit(d, { bins: 10 });
  // phi(0)=0.5 -> bin 5; phi(1.28155)=0.9 -> bin 9 (floating point puts it on either side of 0.9; allow 8 or 9); phi(-1.28)=0.1 -> bin 1 or 0; phi(40)=1 -> bin 9
  assert.equal(p.counts[5], 1);
  assert.equal(p.counts[9] + p.counts[8], 2);
  assert.equal(p.counts[0] + p.counts[1], 1);
  assert.equal(p.counts.reduce((a, b) => a + b, 0), 4);
  assert.ok(Math.abs(phi(1.2815515655446004) - 0.9) < 1e-15);
});

test('the PIT band is the normal approximation of a bin count at the stated confidence', () => {
  const s = simulate(1000, 2);
  const p = pit(make(s.mean, s.sd, s.obs), { bins: 5, confidence: 0.9 });
  const half = zForLevel(0.9) * Math.sqrt(1000 * 0.2 * 0.8);
  assert.ok(Math.abs(p.bandLo - (200 - half)) < 1e-9 && Math.abs(p.bandHi - (200 + half)) < 1e-9);
  assert.ok(p.bandLo >= 0);
});

test('the scores: mean error, root-mean-square standardised error, spread, absolute error and CRPS equal their definitions worked out point by point', () => {
  const s = simulate(300, 6, { inflate: 1.4, bias: 0.3 });
  const d = make(s.mean, s.sd, s.obs);
  const r = intervalScores(d);
  let sz = 0, sz2 = 0, ssd = 0, sae = 0, scr = 0;
  const zs = [];
  for (let i = 0; i < 300; i++) { const z = (s.obs[i] - s.mean[i]) / s.sd[i]; zs.push(z); sz += z; sz2 += z * z; ssd += s.sd[i]; sae += Math.abs(s.obs[i] - s.mean[i]); scr += crpsNormal(s.mean[i], s.sd[i], s.obs[i]); }
  const mz = sz / 300;
  const sdz = Math.sqrt(zs.reduce((t, z) => t + (z - mz) ** 2, 0) / 299);
  assert.ok(Math.abs(r.meanZ - mz) < 1e-13);
  assert.ok(Math.abs(r.seZ - sdz / Math.sqrt(300)) < 1e-13);
  assert.ok(Math.abs(r.rmsZ - Math.sqrt(sz2 / 300)) < 1e-13);
  assert.ok(Math.abs(r.meanSd - ssd / 300) < 1e-13);
  assert.ok(Math.abs(r.meanAbsError - sae / 300) < 1e-13);
  assert.ok(Math.abs(r.crps - scr / 300) < 1e-13);
  assert.ok(r.rmsZ > 1.2 && r.meanZ > 0.1, 'the inflated, biased forecast shows in the scores');
  assert.equal(intervalScores(make([0], [1], [2])).seZ, null);
});

test('the CRPS of the forecast with the right spread is lower than that of the same forecast with a spread that is too small or too large (proper scoring)', () => {
  const s = simulate(5000, 10, { inflate: 1 });
  const scale = (f) => intervalScores(make(s.mean, s.sd.map((v) => v * f), s.obs)).crps;
  const right = scale(1);
  assert.ok(right < scale(0.4) && right < scale(2.5), `${right}, ${scale(0.4)}, ${scale(2.5)}`);
});

test('a group is analysed on its own points, and the analysis of all points is the analysis of the union', () => {
  const s = simulate(240, 4, { inflate: [0.6, 1, 2], groups: 3 });
  const d = make(s.mean, s.sd, s.obs, s.grp);
  assert.deepEqual(d.groups.names, ['g0', 'g1', 'g2']);
  assert.deepEqual(d.groups.sizes, [80, 80, 80]);
  let kSum = 0, nSum = 0;
  d.groups.names.forEach((name, g) => {
    const idx = indicesOf(d, g);
    assert.equal(idx.length, 80);
    assert.ok([...idx].every((i) => s.grp[i] === name));
    const a = coverage(d, 0.9, { group: g });
    const sub = make(Array.from(idx, (i) => s.mean[i]), Array.from(idx, (i) => s.sd[i]), Array.from(idx, (i) => s.obs[i]));
    assert.deepEqual(a, coverage(sub, 0.9));
    kSum += a.k; nSum += a.n;
  });
  assert.equal(kSum, coverage(d, 0.9).k);
  assert.equal(nSum, 240);
  assert.throws(() => indicesOf(d, 3), RangeError);
  assert.throws(() => indicesOf(make([0], [1], [0]), 0), RangeError);
  assert.throws(() => indicesOf(d, 0.5), RangeError);
  assert.throws(() => indicesOf(d, -1), RangeError);
});

// ---- spread against error ----------------------------------------------------------------------------------------------

test('a spread that goes with the error gives a high correlation, a spread that is noise gives about zero, with the bootstrap interval round it', () => {
  const r = rng(2);
  const n = 600, gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  const sd = Array.from({ length: n }, () => 0.1 + r() * 2);
  const informative = make(sd.map(() => 0), sd, sd.map((s) => s * gauss()));
  const noise = make(sd.map(() => 0), sd, sd.map(() => gauss()));
  const a = spreadError(informative, { reps: 100 }), b = spreadError(noise, { reps: 100 });
  assert.ok(a.rho > 0.4 && a.lo > 0.3 && a.hi < 0.8 && a.lo < a.rho && a.hi > a.rho, JSON.stringify(a));
  assert.ok(Math.abs(b.rho) < 0.15 && b.lo < 0.1 && b.hi > -0.1, JSON.stringify(b));
  assert.equal(a.n, n); assert.equal(a.reps, 100); assert.equal(a.undefinedResamples, 0);
});

test('the bootstrap is repeatable for a seed, equal in slices and in one go, and its interval is the percentile interval of its own resamples', () => {
  const s = simulate(200, 13, { inflate: 1.5 });
  const d = make(s.mean, s.sd, s.obs);
  const whole = spreadError(d, { reps: 50, seed: 4 });
  assert.deepEqual(whole, spreadError(d, { reps: 50, seed: 4 }));
  assert.notEqual(whole.lo, spreadError(d, { reps: 50, seed: 5 }).lo);
  for (const size of [1, 9, 50]) {
    const r = spreadErrorRunner(d, { reps: 50, seed: 4 });
    while (!r.done) r.step(size);
    assert.deepEqual(r.result(), whole);
  }
  const r = spreadErrorRunner(d, { reps: 4 });
  r.step(1);
  assert.throws(() => r.result(), RangeError);
  assert.throws(() => spreadErrorRunner(d, { reps: 0 }), RangeError);
  assert.throws(() => spreadErrorRunner(d, { seed: 1.5 }), RangeError);
});

test('a spread that is the same for every point has no correlation with anything: the correlation is not defined, and so are the resamples', () => {
  const d = make([0, 0, 0, 0, 0], [1, 1, 1, 1, 1], [0.1, -2, 0.3, 1, -0.4]);
  const r = spreadError(d, { reps: 10 });
  assert.equal(r.rho, null);
  assert.equal(r.undefinedResamples, 10);
  assert.equal(r.lo, null);
});

// ---- the conformal correction ------------------------------------------------------------------------------------------

test('the conformal quantile is the stated order statistic of the scores, whatever their order, and rises with the level', () => {
  const sc = [0.3, 2.2, 0.9, 1.4, 0.1, 3.0, 0.7, 1.1, 0.5, 1.9];
  const sorted = [...sc].sort((a, b) => a - b);
  // n = 10, level 0.9: ceil(11 * 0.9) / 10 = 1.0, so the largest; level 0.5: ceil(5.5) / 10 = 0.6 -> index ceil(0.6 * 9) = 6
  assert.equal(conformalQuantile(sc, 0.9), sorted[9]);
  assert.equal(conformalQuantile(sc, 0.5), sorted[6]);
  assert.equal(conformalQuantile(sc.slice().reverse(), 0.5), sorted[6]);
  let last = -1;
  for (const L of [0.1, 0.3, 0.5, 0.7, 0.9, 0.99]) { const q = conformalQuantile(sc, L); assert.ok(q >= last); last = q; }
  assert.equal(conformalQuantile([4], 0.99), 4);
});

test('each group is corrected with the other groups only: changing a group\'s own errors does not change its quantile, and changing another group\'s does', () => {
  const s = simulate(300, 15, { inflate: [1, 1.5, 2], groups: 3 });
  const base = leaveOneGroupOut(make(s.mean, s.sd, s.obs, s.grp), 0.9);
  const obs2 = s.obs.map((v, i) => (s.grp[i] === 'g0' ? v + 50 : v));
  const changed = leaveOneGroupOut(make(s.mean, s.sd, obs2, s.grp), 0.9);
  assert.equal(changed.perGroup[0].q, base.perGroup[0].q, 'group g0\'s own errors do not enter its quantile');
  assert.equal(changed.perGroup[0].k, 0, 'and its far-off observations fall outside');
  assert.notEqual(changed.perGroup[1].q, base.perGroup[1].q, 'g1 is corrected with g0 among the others');
  assert.equal(base.perGroup[0].nCalibration, 200);
  assert.equal(base.pooled.n, 300);
  assert.equal(base.pooled.k, base.perGroup.reduce((t, g) => t + g.k, 0));
});

test('with exchangeable groups the corrected coverage is at least the level on average over many sets; with one odd group the odd group stays off', () => {
  let sum = 0, sets = 0;
  for (let seed = 1; seed <= 40; seed++) {
    const s = simulate(300, seed * 3, { inflate: [1.8, 1.8, 1.8], groups: 3 });
    sum += leaveOneGroupOut(make(s.mean, s.sd, s.obs, s.grp), 0.9).pooled.observed; sets++;
  }
  assert.ok(sum / sets >= 0.9 - 0.01 && sum / sets < 0.95, `mean corrected coverage ${sum / sets}`);
  const odd = simulate(900, 77, { inflate: [1, 1, 4], groups: 3 });
  const r = leaveOneGroupOut(make(odd.mean, odd.sd, odd.obs, odd.grp), 0.9);
  assert.ok(r.perGroup[2].hi < 0.9, `the odd group is still under-covered after correction: ${r.perGroup[2].observed}`);
});

test('the correction needs two groups and a level in (0, 1), and an interval file', () => {
  const s = simulate(60, 1);
  assert.throws(() => leaveOneGroupOut(make(s.mean, s.sd, s.obs), 0.9), RangeError);
  const one = simulate(60, 1, { groups: 1 });
  assert.throws(() => leaveOneGroupOut(make(one.mean, one.sd, one.obs, one.grp), 0.9), RangeError);
  const two = simulate(60, 1, { groups: 2 });
  const d = make(two.mean, two.sd, two.obs, two.grp);
  for (const L of [0, 1, -0.2, NaN]) assert.throws(() => leaveOneGroupOut(d, L), RangeError, String(L));
  assert.throws(() => coverage(d, 1), RangeError);
});

test('probability files are refused by the interval functions', () => {
  const p = buildData(validateReliability({ kind: 'probability', forecast: [0.2, 0.9], outcome: [0, 1] }).doc);
  for (const f of [(x) => coverage(x, 0.9), coverageCurve, pit, intervalScores, spreadErrorRunner, (x) => leaveOneGroupOut(x, 0.9)]) assert.throws(() => f(p), RangeError);
  assert.ok(LIMITS.bins >= 10);
});
