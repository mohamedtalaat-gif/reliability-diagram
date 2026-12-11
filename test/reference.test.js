import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { erfc, phi, upperQuantile, quantile, zForLevel, wilson, crpsNormal, spearman, conformalQuantile, validateReliability, buildData, corp, coverage, coverageCurve, pit, intervalScores, leaveOneGroupOut, spreadError } from '../src/core.js';

// The reference values come from numpy, scipy, scikit-learn and statsmodels (scripts/make-reference-values.py), so the page's
// own arithmetic is compared with other people's code and never with itself.
const R = JSON.parse(readFileSync(new URL('./reference-values.json', import.meta.url), 'utf8'));

const rel = (a, b) => (b === 0 ? Math.abs(a) : Math.abs(a - b) / Math.abs(b));
const close = (a, b, tol, what) => assert.ok(rel(a, b) <= tol, `${what}: ${a} against ${b}, relative difference ${rel(a, b)}`);

test('the reference file was made by the stated libraries and has every part the tests need', () => {
  assert.equal(R.seed, 20261211);
  for (const k of ['numpy', 'scipy', 'scikit-learn', 'statsmodels']) assert.match(R.versions[k], /^\d+\.\d+/);
  for (const k of ['erfc', 'norm_cdf', 'norm_isf', 'norm_ppf', 'z_for_level', 'wilson', 'wilson_levels', 'probability', 'spearman', 'crps', 'conformal', 'table']) assert.ok(R[k] && R[k].length !== 0, k);
});

test('erfc and the normal distribution function agree with scipy to 1e-13 relative, in the tails too', () => {
  for (const [x, v] of R.erfc) close(erfc(x), v, 1e-13, `erfc(${x})`);
  for (const [x, v] of R.norm_cdf) close(phi(x), v, 1e-13, `phi(${x})`);
  assert.equal(erfc(0), 1);
  assert.equal(erfc(40), 0);
  assert.equal(erfc(-40), 2);
  assert.ok(Number.isNaN(erfc(NaN)));
});

test('the normal quantiles agree with scipy to 1e-13 relative, from the median to 1e-300 in the tail', () => {
  for (const [t, v] of R.norm_isf) close(upperQuantile(t), v, 1e-13, `isf(${t})`);
  for (const [p, v] of R.norm_ppf) { if (p === 0.5) assert.equal(quantile(p), 0); else close(quantile(p), v, 1e-13, `ppf(${p})`); }
  for (const [L, v] of R.z_for_level) close(zForLevel(L), v, 1e-13, `z for ${L}`);
});

test('the quantile functions refuse what has no quantile', () => {
  for (const t of [0, -1, 0.5000001, NaN, 1]) if (t !== 0.5) assert.throws(() => upperQuantile(t), RangeError, String(t));
  for (const p of [0, 1, -0.1, 1.1, NaN]) assert.throws(() => quantile(p), RangeError, String(p));
  for (const L of [0, 1, -0.5, 2, NaN]) assert.throws(() => zForLevel(L), RangeError, String(L));
  assert.equal(upperQuantile(0.5), 0);
  assert.equal(quantile(0.5), 0);
});

test('quantile and distribution function are inverses of each other over a grid', () => {
  for (let k = 1; k < 200; k++) {
    const p = k / 200;
    close(phi(quantile(p)), p, 1e-13, `phi(quantile(${p}))`);
  }
  for (const t of [1e-5, 1e-9, 1e-14, 1e-30]) close(0.5 * erfc(upperQuantile(t) / Math.SQRT2), t, 1e-12, `tail ${t}`);
});

test('the Wilson interval agrees with statsmodels, and with the written-out formula at z = 1.96', () => {
  for (const w of R.wilson) {
    const r = wilson(w.k, w.n);
    assert.ok(Math.abs(r.lo - w.lo) < 1e-14 && Math.abs(r.hi - w.hi) < 1e-14, `${w.k}/${w.n}: ${JSON.stringify(r)} against ${w.lo}, ${w.hi}`);
    const r2 = wilson(w.k, w.n, 0.95, 1.96);
    assert.ok(Math.abs(r2.lo - w.lo196) < 1e-14 && Math.abs(r2.hi - w.hi196) < 1e-14, `${w.k}/${w.n} at 1.96`);
  }
  for (const w of R.wilson_levels) {
    const r = wilson(w.k, w.n, w.confidence);
    assert.ok(Math.abs(r.lo - w.lo) < 1e-14 && Math.abs(r.hi - w.hi) < 1e-14, `${w.k}/${w.n} at ${w.confidence}`);
  }
  assert.throws(() => wilson(5, 4), RangeError);
  assert.throws(() => wilson(-1, 4), RangeError);
  assert.throws(() => wilson(1.5, 4), RangeError);
  assert.throws(() => wilson(0, 0), RangeError);
});

test('the Wilson interval stays inside [0, 1] and contains the observed share', () => {
  for (const n of [1, 2, 3, 10, 57, 1000]) for (let k = 0; k <= n; k += Math.max(1, Math.floor(n / 11))) {
    const r = wilson(k, n);
    assert.ok(r.lo >= 0 && r.hi <= 1 && r.lo <= k / n + 1e-15 && r.hi >= k / n - 1e-15, `${k}/${n}`);
  }
});

test('the CRPS of a normal forecast equals the integral of its definition (scipy.integrate.quad)', () => {
  for (const [m, s, y, v] of R.crps) close(crpsNormal(m, s, y), v, 1e-9, `crps(${m}, ${s}, ${y})`);
  // a perfect point forecast has no score, and the score never goes below zero
  assert.ok(crpsNormal(0, 1e-9, 0) < 1e-8);
  for (let z = -6; z <= 6; z += 0.5) assert.ok(crpsNormal(0, 1, z) > 0);
});

test('Spearman agrees with scipy, with and without ties, and is not defined for a constant side or fewer than 3 pairs', () => {
  for (const s of R.spearman) assert.ok(Math.abs(spearman(s.x, s.y) - s.rho) < 1e-12, `n=${s.x.length}`);
  assert.equal(spearman([1, 1, 1, 1], [1, 2, 3, 4]), null);
  assert.equal(spearman([1, 2], [3, 4]), null);
  assert.throws(() => spearman([1, 2, 3], [1, 2]), RangeError);
  assert.ok(Math.abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-15);
});

test('the isotonic fit, the Brier score and its decomposition agree with scikit-learn and numpy', () => {
  for (const P of R.probability) {
    const v = validateReliability({ kind: 'probability', forecast: P.forecast, outcome: P.outcome });
    assert.equal(v.ok, true, `${P.name}: ${v.errors}`);
    const r = corp(buildData(v.doc));
    assert.equal(r.x.length, P.unique.length, `${P.name}: distinct forecasts`);
    for (let j = 0; j < r.x.length; j++) {
      assert.equal(r.x[j], P.unique[j], `${P.name}: forecast ${j}`);
      assert.ok(Math.abs(r.fit[j] - P.fit[j]) < 1e-14, `${P.name}: fit at ${P.unique[j]}: ${r.fit[j]} against ${P.fit[j]}`);
    }
    for (const [mine, theirs, what] of [[r.brier, P.brier, 'Brier'], [r.brierRecalibrated, P.brier_recalibrated, 'recalibrated'], [r.mcb, P.mcb, 'miscalibration'], [r.dsc, P.dsc, 'discrimination'], [r.unc, P.unc, 'uncertainty']]) {
      assert.ok(Math.abs(mine - theirs) < 1e-14, `${P.name}: ${what} ${mine} against ${theirs}`);
    }
    assert.ok(Math.abs(r.mcb - r.dsc + r.unc - r.brier) < 1e-14, `${P.name}: the identity`);
  }
});

test('the conformal quantile equals numpy.quantile(method="higher") at the finite-sample level, for 17 sizes and 5 levels', () => {
  let cases = 0;
  for (const row of R.conformal) {
    for (const [L, q] of Object.entries(row.levels)) { assert.equal(conformalQuantile(row.scores, Number(L)), q, `n=${row.scores.length}, level ${L}`); cases++; }
  }
  assert.equal(cases, 85);
  assert.throws(() => conformalQuantile([], 0.9), RangeError);
  assert.throws(() => conformalQuantile([1, 2], 1), RangeError);
  assert.throws(() => conformalQuantile([1, 2], 0), RangeError);
});

function tableData() {
  const T = R.table;
  const v = validateReliability({ kind: 'interval', mean: T.mean, sd: T.sd, observed: T.observed, group: { label: 'round', values: T.group } });
  assert.equal(v.ok, true, v.errors.join('; '));
  return { T, d: buildData(v.doc) };
}

test('coverage at 90 and 95 percent, pooled and for each group, agrees with the formulas of the lab calibration code (counts exact, Wilson at z = 1.96)', () => {
  const { T, d } = tableData();
  for (const L of [0.9, 0.95]) {
    const e = T.pooled[String(L)];
    const r = coverage(d, L);
    assert.equal(r.k, e.k); assert.equal(r.n, e.n);
    const w = wilson(r.k, r.n, 0.95, 1.96);
    assert.ok(Math.abs(w.lo - e.lo) < 1e-14 && Math.abs(w.hi - e.hi) < 1e-14);
    d.groups.names.forEach((name, g) => {
      const eg = T.groups[name][String(L)];
      const rg = coverage(d, L, { group: g });
      assert.equal(rg.k, eg.k, `${name} ${L}`); assert.equal(rg.n, eg.n, `${name} ${L}`);
    });
  }
});

test('the leave-one-group-out conformal correction agrees with the reference: the quantile of each group and the counts inside', () => {
  const { T, d } = tableData();
  for (const L of [0.9, 0.95]) {
    const e = T.loro[String(L)];
    const r = leaveOneGroupOut(d, L);
    for (const g of r.perGroup) {
      const eg = e.per_group[g.name];
      assert.equal(g.n, eg.n); assert.equal(g.nCalibration, eg.n_calibration);
      assert.equal(g.q, eg.q_hat, `${g.name} ${L}`);
      assert.equal(g.k, eg.k, `${g.name} ${L}`);
      const w = wilson(g.k, g.n, 0.95, 1.96);
      assert.ok(Math.abs(w.lo - eg.lo) < 1e-14 && Math.abs(w.hi - eg.hi) < 1e-14);
    }
    assert.equal(r.pooled.k, e.pooled.k); assert.equal(r.pooled.n, e.pooled.n);
  }
});

test('the calibration curve counts, the PIT counts, the mean and root-mean-square error, the CRPS and the spread-error correlation agree with the reference', () => {
  const { T, d } = tableData();
  const curve = coverageCurve(d);
  assert.deepEqual(curve.map((r) => r.level), T.curve.levels);
  assert.deepEqual(curve.map((r) => r.k), T.curve.k);
  assert.deepEqual(pit(d, { bins: 10 }).counts, T.pit_counts_10);
  const s = intervalScores(d);
  assert.ok(Math.abs(s.meanZ - T.mean_z) < 1e-14);
  assert.ok(Math.abs(s.rmsZ - T.rms_z) < 1e-14);
  assert.ok(Math.abs(s.crps - T.mean_crps) < 1e-9, `${s.crps} against ${T.mean_crps}`);
  assert.ok(Math.abs(s.meanSd - T.mean_sd) < 1e-14);
  assert.ok(Math.abs(spreadError(d, { reps: 3 }).rho - T.spread_error_spearman) < 1e-12);
});
