import test from 'node:test';
import assert from 'node:assert/strict';
import { rng, erfc, phi, density, upperQuantile, quantile, zForLevel, wilson, spearman, validateReliability, buildData, corp, binned, logScore, forecastHistogram, bandRun, coverage, coverageCurve, pit, intervalScores, spreadError, conformalQuantile, leaveOneGroupOut, provenance, reliabilityFromCsv, parseCsv, crpsNormal } from '../src/core.js';
import { probabilitySvg, calibrationSvg, histogramSvg } from '../src/draw.js';

// Seeded fuzzing: the page's calculations are run on many random inputs, including awkward ones, and compared with a direct
// computation that shares no code with it. A failure prints the seed, which is all that is needed to repeat it.

const finiteAll = (o, path = '') => {
  if (typeof o === 'number') { assert.ok(Number.isFinite(o), `${path} = ${o}`); return; }
  if (o && typeof o === 'object' && !ArrayBuffer.isView(o)) for (const [k, v] of Object.entries(o)) finiteAll(v, `${path}.${k}`);
  else if (ArrayBuffer.isView(o)) for (let i = 0; i < o.length; i++) assert.ok(Number.isFinite(o[i]), `${path}[${i}] = ${o[i]}`);
};

test('the normal distribution function equals a numerical integral of its density (Simpson, 4000 steps) on a grid from -8 to 8', () => {
  const simpson = (x) => { const n = 4000, h = x / n; let s = density(0) + density(x); for (let i = 1; i < n; i++) s += (i % 2 ? 4 : 2) * density(i * h); return (s * h) / 3; };
  for (let x = -8; x <= 8.0001; x += 0.25) {
    const want = 0.5 + simpson(x);
    if (x < -5) continue; // the integral loses the tail to rounding; the tails are compared with scipy in reference.test.js
    assert.ok(Math.abs(phi(x) - want) < 1e-13, `x=${x}: ${phi(x)} against ${want}`);
  }
});

test('erfc is decreasing, between 0 and 2, odd about 1, and the quantile of the tail inverts it, over 5000 random arguments of every size', () => {
  const r = rng(11);
  let last = null;
  for (let i = 0; i < 5000; i++) {
    const x = (r() < 0.5 ? -1 : 1) * 10 ** (r() * 3 - 3) * (r() < 0.2 ? 10 : 1);
    const v = erfc(x);
    assert.ok(v >= 0 && v <= 2 && Number.isFinite(v), `erfc(${x}) = ${v}`);
    assert.ok(Math.abs(erfc(x) + erfc(-x) - 2) < 1e-14, `symmetry at ${x}`);
    const y = x + 1e-3 * (r() + 0.1);
    assert.ok(erfc(y) <= erfc(x) + 1e-15, `decreasing between ${x} and ${y}`);
    last = v;
  }
  assert.ok(last !== null);
  for (let i = 0; i < 2000; i++) {
    const t = 0.5 * 10 ** (-r() * 40);
    const z = upperQuantile(t);
    assert.ok(Number.isFinite(z) && z >= 0, `upperQuantile(${t}) = ${z}`);
    assert.ok(Math.abs(0.5 * erfc(z / Math.SQRT2) / t - 1) < 1e-11, `tail ${t}`);
  }
  for (let i = 0; i < 500; i++) { const p = r(); if (p > 0 && p < 1) assert.ok(Math.abs(phi(quantile(p)) - p) < 1e-13 * Math.max(1, p < 0.5 ? 1 / p : 1 / (1 - p)) * p, `p=${p}`); }
});

test('Wilson: over every n up to 120 and every k, the interval contains the share, is inside [0, 1], and its ends are the roots of (p - x)^2 = z^2 x (1 - x) / n', () => {
  const z = zForLevel(0.95);
  for (let n = 1; n <= 120; n++) for (let k = 0; k <= n; k++) {
    const w = wilson(k, n), p = k / n;
    assert.ok(w.lo >= 0 && w.hi <= 1 && w.lo <= p + 1e-12 && w.hi >= p - 1e-12, `${k}/${n}`);
    for (const x of [w.lo, w.hi]) {
      if (x <= 0 || x >= 1) continue; // an end that is clipped is not a root
      const resid = (p - x) ** 2 - (z * z * x * (1 - x)) / n;
      assert.ok(Math.abs(resid) < 1e-12, `${k}/${n} at ${x}: residual ${resid}`);
    }
  }
});

function randomProbability(r) {
  const n = 1 + Math.floor(r() ** 2 * 400);
  const style = Math.floor(r() * 6);
  const f = [], o = [];
  for (let i = 0; i < n; i++) {
    let x = r();
    if (style === 1) x = Math.round(x * 4) / 4;
    if (style === 2) x = r() < 0.5 ? 0 : 1;
    if (style === 3) x = 0.5;
    if (style === 4) x = Math.min(1, Math.max(0, x ** 6));
    if (style === 5) x = r() < 0.9 ? 1e-9 * r() : 1 - 1e-9 * r();
    f.push(x);
    o.push(r() < (style === 2 ? 0.5 : x ** 0.7) ? 1 : 0);
  }
  return { kind: 'probability', forecast: f, outcome: o, ...(r() < 0.4 ? { group: { values: f.map(() => `g${Math.floor(r() * 3)}`) } } : {}) };
}

test('probability: 400 random sets (ties, only 0 and 1, one value, extremes) go through every calculation and the drawing, finite throughout, with the identity and the bounds', () => {
  for (let seed = 1; seed <= 400; seed++) {
    const r = rng(seed * 977);
    const doc = randomProbability(r);
    const v = validateReliability(doc);
    assert.equal(v.ok, true, `seed ${seed}: ${v.errors}`);
    const d = buildData(v.doc);
    const groups = [null, ...(d.groups ? d.groups.names.map((_, i) => i) : [])];
    for (const g of groups) {
      const c = corp(d, g);
      finiteAll({ brier: c.brier, mcb: c.mcb, dsc: c.dsc, unc: c.unc, fit: c.fit, x: c.x }, `seed ${seed} group ${g}`);
      assert.ok(Math.abs(c.mcb - c.dsc + c.unc - c.brier) < 1e-12, `seed ${seed}: identity`);
      assert.ok(c.mcb >= 0 && c.dsc >= 0 && c.dsc <= c.unc + 1e-12, `seed ${seed}: parts ${c.mcb} ${c.dsc} ${c.unc}`);
      assert.ok(c.fit.every((x) => x >= 0 && x <= 1), `seed ${seed}: fit in [0, 1]`);
      for (let j = 1; j < c.fit.length; j++) assert.ok(c.fit[j] >= c.fit[j - 1], `seed ${seed}: monotone`);
      for (const mode of ['width', 'count']) {
        const b = binned(d, { mode, bins: 1 + Math.floor(r() * 20), group: g });
        finiteAll(b, `seed ${seed} ${mode}`);
        assert.equal(b.rows.reduce((t, x) => t + x.n, 0), c.n);
        assert.ok(b.ece >= 0 && b.ece <= b.mce + 1e-12 && b.mce <= 1);
      }
      const ls = logScore(d, g);
      if (ls.mean !== null) assert.ok(Number.isFinite(ls.mean) && ls.mean >= 0);
      assert.equal(forecastHistogram(d, 10, g).counts.reduce((a, b) => a + b, 0), c.n);
      const band = bandRun(d, { group: g, reps: 12, seed });
      finiteAll(band, `seed ${seed} band`);
      assert.ok(band.pValue > 0 && band.pValue <= 1);
      for (let q = 0; q < band.x.length; q++) assert.ok(band.lo[q] <= band.hi[q] + 1e-12 && band.lo[q] >= 0 && band.hi[q] <= 1);
      const out = probabilitySvg({ curve: c, bins: binned(d, { group: g }), band });
      assert.ok(!/NaN|Infinity|undefined/.test(out.svg.replace(/<title>[^<]*<\/title>/g, '')), `seed ${seed}: markup`);
    }
    assert.doesNotThrow(() => provenance(doc), `seed ${seed}`);
  }
});

function randomInterval(r) {
  const n = 1 + Math.floor(r() ** 2 * 300);
  const style = Math.floor(r() * 6);
  const mean = [], sd = [], obs = [], grp = [];
  const gauss = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  for (let i = 0; i < n; i++) {
    const m = style === 3 ? 1e8 * gauss() : gauss();
    const s = style === 4 ? 1e-9 * (0.5 + r()) : style === 3 ? 1e7 * (0.5 + r()) : 0.05 + 2 * r();
    const e = style === 5 ? 50 * s : style === 1 ? 0 : style === 2 ? 3 * s * gauss() : s * gauss();
    mean.push(m); sd.push(s); obs.push(m + e); grp.push(`g${Math.floor(r() * 4)}`);
  }
  return { kind: 'interval', mean, sd, observed: obs, ...(r() < 0.6 ? { group: { values: grp } } : {}) };
}

test('interval: 400 random sets (huge and tiny scales, zero error, errors of 50 sd) go through every calculation and the drawing, finite throughout, matching direct counts', () => {
  for (let seed = 1; seed <= 400; seed++) {
    const r = rng(seed * 991);
    const doc = randomInterval(r);
    const v = validateReliability(doc);
    assert.equal(v.ok, true, `seed ${seed}: ${v.errors}`);
    const d = buildData(v.doc);
    const n = doc.mean.length;
    for (const L of [0.5, 0.9, 0.99]) {
      const z = zForLevel(L);
      let k = 0;
      for (let i = 0; i < n; i++) if (Math.abs(doc.observed[i] - doc.mean[i]) <= z * doc.sd[i]) k++;
      const c = coverage(d, L);
      assert.equal(c.k, k, `seed ${seed} level ${L}`);
      finiteAll(c, `seed ${seed}`);
    }
    const curve = coverageCurve(d);
    for (let i = 1; i < curve.length; i++) assert.ok(curve[i].k >= curve[i - 1].k, `seed ${seed}: monotone curve`);
    const p = pit(d, { bins: 10 });
    assert.equal(p.counts.reduce((a, b) => a + b, 0), n);
    const s = intervalScores(d);
    finiteAll(s, `seed ${seed} scores`);
    assert.ok(s.crps >= 0 && s.rmsZ >= 0);
    const se = spreadError(d, { reps: 8, seed });
    finiteAll({ n: se.n, reps: se.reps }, `seed ${seed}`);
    assert.ok(se.rho === null || (se.rho >= -1 - 1e-12 && se.rho <= 1 + 1e-12));
    if (d.groups && d.groups.names.length >= 2 && d.groups.sizes.every((x) => x >= 1) && n >= 2) {
      const lo = leaveOneGroupOut(d, 0.9);
      finiteAll(lo, `seed ${seed} LOGO`);
      assert.equal(lo.pooled.n, n);
      for (const g of lo.perGroup) assert.ok(g.observed >= 0 && g.observed <= 1 && g.lo <= g.hi);
    }
    const out = calibrationSvg({ curve });
    assert.ok(!/NaN|Infinity|undefined/.test(out.svg.replace(/<title>[^<]*<\/title>/g, '')), `seed ${seed}: markup`);
    assert.ok(!/NaN|Infinity|undefined/.test(histogramSvg({ counts: p.counts, expected: p.expected, bandLo: p.bandLo, bandHi: p.bandHi, xTitle: 'x' }).svg));
  }
});

test('the conformal quantile of 1500 random score lists is the order statistic the rule names (one rank above the plain split-conformal one, the largest when there are too few scores), worked out by counting', () => {
  const r = rng(5);
  for (let i = 0; i < 1500; i++) {
    const n = 1 + Math.floor(r() * 60);
    const sc = Array.from({ length: n }, () => (r() < 0.2 ? Math.round(r() * 5) : r() * 5));
    const L = [0.5, 0.8, 0.9, 0.95, 0.99, 0.1 + 0.8 * r()][Math.floor(r() * 6)];
    const q = conformalQuantile(sc, L);
    const need = Math.ceil((n + 1) * L - 1e-12);
    const sorted = [...sc].sort((a, b) => a - b);
    // the rule: the (need + 1)-th smallest, or the largest when need >= n
    assert.equal(q, need >= n ? sorted[n - 1] : sorted[need], `n=${n}, L=${L}, need=${need}`);
    // against the plain rule (the need-th smallest): the same or the next rank up, never lower
    const plain = need >= n ? sorted[n - 1] : sorted[need - 1];
    assert.ok(q >= plain, 'never below the plain split-conformal quantile');
    assert.ok(need >= n || q <= sorted[need], 'and no more than one rank above it');
    // and what it guarantees: at least `need` of the scores are at or below it, so a new point from the same source falls inside with probability >= need / (n + 1) when need <= n
    if (need <= n) assert.ok(sc.filter((x) => x <= q).length >= need);
  }
});

test('the rank correlation of random lists with ties equals the Pearson correlation of their mean ranks, worked out directly', () => {
  const r = rng(8);
  const ranks = (v) => v.map((x) => { const less = v.filter((y) => y < x).length, eq = v.filter((y) => y === x).length; return less + (eq + 1) / 2; });
  for (let i = 0; i < 300; i++) {
    const n = 3 + Math.floor(r() * 40);
    const a = Array.from({ length: n }, () => Math.floor(r() * 8)), b = Array.from({ length: n }, (_, j) => a[j] * (r() < 0.5 ? 1 : -1) + Math.floor(r() * 6));
    const ra = ranks(a), rb = ranks(b);
    const ma = ra.reduce((s, x) => s + x, 0) / n, mb = rb.reduce((s, x) => s + x, 0) / n;
    let sab = 0, saa = 0, sbb = 0;
    for (let j = 0; j < n; j++) { sab += (ra[j] - ma) * (rb[j] - mb); saa += (ra[j] - ma) ** 2; sbb += (rb[j] - mb) ** 2; }
    const want = saa > 0 && sbb > 0 ? sab / Math.sqrt(saa * sbb) : null;
    const got = spearman(a, b);
    if (want === null) assert.equal(got, null); else assert.ok(Math.abs(got - want) < 1e-12, `${got} against ${want}`);
  }
});

test('the CRPS equals the numerical integral of (F(x) - 1{x >= y})^2 for random normal forecasts', () => {
  const r = rng(14);
  for (let i = 0; i < 40; i++) {
    const m = (r() - 0.5) * 6, s = 0.2 + 3 * r(), y = m + (r() - 0.5) * 8 * s;
    const lo = Math.min(m, y) - 12 * s, hi = Math.max(m, y) + 12 * s, steps = 40000, h = (hi - lo) / steps;
    let t = 0;
    for (let j = 0; j < steps; j++) { const x = lo + (j + 0.5) * h; const F = phi((x - m) / s); const I = x >= y ? 1 : 0; t += (F - I) ** 2 * h; }
    // the step at y is resolved to about h, so the tolerance is the width of one step times the largest jump
    assert.ok(Math.abs(crpsNormal(m, s, y) - t) < 2 * h + 1e-9, `m=${m}, s=${s}, y=${y}: ${crpsNormal(m, s, y)} against ${t}`);
  }
});

test('random garbage never makes the validator or the CSV reader throw anything but a RangeError, and never returns a half-checked document', () => {
  const r = rng(77);
  const junk = () => [null, undefined, NaN, Infinity, -1, 0, 1, 0.5, 2, '', 'x', '0.5', true, false, [], [1], {}, { a: 1 }, 1e308, -0, 'é', '\u0000', [[]], () => 1][Math.floor(r() * 24)];
  for (let i = 0; i < 3000; i++) {
    const doc = r() < 0.15 ? junk() : {};
    if (typeof doc === 'object' && doc !== null && !Array.isArray(doc)) {
      for (const k of ['kind', 'title', 'event', 'unit', 'forecast', 'outcome', 'mean', 'sd', 'observed', 'group', 'zzz']) if (r() < 0.5) doc[k] = r() < 0.5 ? junk() : Array.from({ length: Math.floor(r() * 4) }, junk);
      if (r() < 0.5) doc.kind = r() < 0.5 ? 'probability' : 'interval';
    }
    let v;
    assert.doesNotThrow(() => { v = validateReliability(doc); }, `case ${i}`);
    if (v.ok) { assert.ok(v.doc); assert.doesNotThrow(() => buildData(v.doc)); } else { assert.equal(v.doc, null); assert.ok(v.errors.length >= 1); }
  }
  for (let i = 0; i < 500; i++) {
    const text = Array.from({ length: Math.floor(r() * 30) }, () => ['a', ',', '"', '\n', '\r', '1', '.', ' ', 'é'][Math.floor(r() * 9)]).join('');
    try { parseCsv(text); reliabilityFromCsv(text, { kind: 'probability', forecast: 'a', outcome: 'a' }); } catch (e) { assert.ok(e instanceof RangeError, `${JSON.stringify(text)}: ${e}`); }
  }
});
