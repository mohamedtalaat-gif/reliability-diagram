/*!
 * reliability-diagram, the calculation. No DOM, so it runs in Node and in the browser alike.
 *
 * Two kinds of forecast can be checked against what happened, and nothing is fitted or predicted by the page:
 *
 *   probability   a forecast in [0, 1] for an event that happened (1) or did not (0), as a classifier gives it. The page draws
 *                 the reliability curve of the forecasts (isotonic regression of the outcomes on the forecasts, so that no bin
 *                 size is chosen), splits the Brier score exactly into miscalibration, discrimination and uncertainty, and tests
 *                 calibration by resampling outcomes from the forecasts. The binned view and its expected calibration error are
 *                 given beside it, with the bins stated.
 *   interval      a normal forecast (mean and standard deviation) for a number that was then observed, as a committee gives it.
 *                 The page measures how often the observed value fell inside the central interval of each nominal level, the
 *                 probability integral transform, the spread of the standardised errors, the CRPS, how the stated spread rises
 *                 with the error, and the leave-one-group-out split-conformal correction of the interval.
 *
 * A file it cannot read without guessing is refused whole. MIT licence.
 */

import { sha256 } from './sha256.js';

export const VERSION = '1.0.1'; // the same as package.json; a test keeps the two equal

// What a file may hold. Larger files are refused, not cut.
export const LIMITS = Object.freeze({ points: 200000, groups: 30, chars: 200, maxAbs: 1e9, problems: 100, bins: 50, reps: 5000, bandPoints: 200, csvChars: 20e6 });
export const DEFAULTS = Object.freeze({ bins: 10, reps: 500, seed: 1, band: 0.9, confidence: 0.95, level: 0.9, bootstrap: 200 });
export const COVERAGE_LEVELS = Object.freeze([0.5, 0.8, 0.9, 0.95, 0.99]);
export const KINDS = Object.freeze(['probability', 'interval']);
export const BIN_MODES = Object.freeze({ width: 'equal width', count: 'equal count' });
// A difference below this in a quantity that cannot be negative is rounding, not a result.
const TINY = 1e-12;

const finite = (x) => typeof x === 'number' && Number.isFinite(x);
const isObj = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);
const missing = (x) => x === null || x === undefined;
const isInt = (v, lo, hi) => Number.isInteger(v) && v >= lo && v <= hi;
const CONTROL = /[\u0000-\u001f\u007f]/;
const SHOWN = (v) => (typeof v === 'string' ? JSON.stringify(v.length > 30 ? `${v.slice(0, 30)}...` : v) : Array.isArray(v) ? 'a list' : isObj(v) ? 'an object' : String(v));

// ---- the normal distribution ---------------------------------------------------------------------------------------

const SQRT2 = Math.SQRT2;
const SQRTPI = Math.sqrt(Math.PI);

// erf by the series with positive terms, which has no cancellation: erf(x) = 2/sqrt(pi) exp(-x^2) sum 2^n x^(2n+1) / (1 3 ... (2n+1)).
function erfSeries(x) {
  const x2 = 2 * x * x;
  let term = x, sum = x;
  for (let n = 1; n < 300; n++) {
    term *= x2 / (2 * n + 1);
    sum += term;
    if (term < sum * 1e-17) break;
  }
  return ((2 / SQRTPI) * Math.exp(-x * x)) * sum;
}

// erfc by its continued fraction, evaluated from the tail inwards: erfc(x) = exp(-x^2) / sqrt(pi) / (x + (1/2) / (x + 1 / (x + (3/2) / (x + ...)))).
function erfcFraction(x) {
  const terms = x < 3 ? 160 : x < 6 ? 60 : 30;
  let f = x;
  for (let k = terms; k >= 1; k--) f = x + (k / 2) / f;
  return Math.exp(-x * x) / SQRTPI / f;
}

/** The complementary error function, to about 1e-15 relative, for any finite x. */
export function erfc(x) {
  if (Number.isNaN(x)) return NaN;
  if (x < 0) return 2 - erfc(-x);
  if (x === 0) return 1;
  if (x < 1.5) return 1 - erfSeries(x);
  if (x > 27) return 0;
  return erfcFraction(x);
}

/** The standard normal distribution function. */
export const phi = (z) => 0.5 * erfc(-z / SQRT2);

/** The standard normal density. */
export const density = (z) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);

/**
 * The z with P(Z > z) = t, for t in (0, 0.5]: the upper-tail quantile. A start from the rational approximation 26.2.23 of
 * Abramowitz and Stegun (error below 5e-4), then Halley steps on the exact tail, which give full double precision in a few steps.
 */
export function upperQuantile(t) {
  if (!(t > 0 && t <= 0.5)) throw new RangeError('the tail probability must be in (0, 0.5]');
  if (t === 0.5) return 0;
  const s = Math.sqrt(-2 * Math.log(t));
  let x = s - (2.515517 + 0.802853 * s + 0.010328 * s * s) / (1 + 1.432788 * s + 0.189269 * s * s + 0.001308 * s * s * s);
  for (let i = 0; i < 12; i++) {
    const f = 0.5 * erfc(x / SQRT2) - t;
    const d = -density(x); // f'
    const h = f / d; // Newton step
    const step = h / (1 - (h * x) / 2); // Halley, f'' / f' = -x ... f'' = x * density
    x -= step;
    if (Math.abs(step) <= 1e-16 * Math.max(1, Math.abs(x))) break;
  }
  return x;
}

/** The standard normal quantile of a probability in (0, 1). */
export function quantile(p) {
  if (!(p > 0 && p < 1)) throw new RangeError('the probability must be strictly between 0 and 1');
  return p < 0.5 ? -upperQuantile(p) : p === 0.5 ? 0 : upperQuantile(1 - p);
}

/** The z of the central interval that holds `level` of a normal distribution: P(|Z| <= z) = level, for level in (0, 1). */
export function zForLevel(level) {
  if (!(level > 0 && level < 1)) throw new RangeError('the level must be strictly between 0 and 1');
  return upperQuantile((1 - level) / 2);
}

/** The Wilson score interval of k out of n, at the given confidence (0.95 by default) or with the z given. */
export function wilson(k, n, confidence = DEFAULTS.confidence, z = null) {
  if (!isInt(n, 1, Number.MAX_SAFE_INTEGER) || !isInt(k, 0, n)) throw new RangeError('wilson needs whole numbers with 0 <= k <= n and n >= 1');
  const zz = z === null ? zForLevel(confidence) : z;
  const p = k / n;
  const den = 1 + (zz * zz) / n;
  const centre = (p + (zz * zz) / (2 * n)) / den;
  const half = (zz * Math.sqrt((p * (1 - p)) / n + (zz * zz) / (4 * n * n))) / den;
  return { lo: Math.max(0, centre - half), hi: Math.min(1, centre + half) };
}

/** The continuous ranked probability score of a normal forecast N(mean, sd^2) for an observed value, in closed form. */
export function crpsNormal(mean, sd, observed) {
  const z = (observed - mean) / sd;
  return sd * (z * (2 * phi(z) - 1) + 2 * density(z) - 1 / SQRTPI);
}

// ---- seeded random numbers -------------------------------------------------------------------------------------------

/** A seeded generator of numbers in [0, 1) (mulberry32): the same seed gives the same numbers in every engine. */
export function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---- ranks ------------------------------------------------------------------------------------------------------------

function midRanks(v) {
  const m = v.length;
  const order = new Uint32Array(m);
  for (let i = 0; i < m; i++) order[i] = i;
  order.sort((p, q) => (v[p] < v[q] ? -1 : v[p] > v[q] ? 1 : p - q));
  const ranks = new Float64Array(m);
  for (let s = 0; s < m;) {
    let e = s;
    while (e + 1 < m && v[order[e + 1]] === v[order[s]]) e++;
    const mid = (s + e) / 2 + 1;
    for (let q = s; q <= e; q++) ranks[order[q]] = mid;
    s = e + 1;
  }
  return ranks;
}

/** Spearman's rank correlation (mean ranks for ties), or null when it is not defined (fewer than 3 pairs, or one side constant). */
export function spearman(a, b) {
  const m = a.length;
  if (m !== b.length) throw new RangeError('the two lists must be of the same length');
  if (m < 3) return null;
  const ra = midRanks(a), rb = midRanks(b);
  const mean = (m + 1) / 2;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < m; i++) { const u = ra[i] - mean, w = rb[i] - mean; sab += u * w; saa += u * u; sbb += w * w; }
  if (!(saa > 0) || !(sbb > 0)) return null;
  return sab / Math.sqrt(saa * sbb);
}

/** The p-th percentile (0 to 100) of an ascending list, by linear interpolation between the two nearest ranks. */
export function percentile(sorted, p) {
  const m = sorted.length;
  if (m === 0) return null;
  const v = ((m - 1) * p) / 100;
  const lo = Math.floor(v), hi = Math.min(m - 1, lo + 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (v - lo);
}

// ---- reading and checking a document -------------------------------------------------------------------------------

function textProblem(v, what, { allowEdges = false } = {}) {
  if (typeof v !== 'string') return `${what} must be text, not ${SHOWN(v)}`;
  if (v.length === 0) return `${what} cannot be empty`;
  if (v.length > LIMITS.chars) return `${what} is longer than ${LIMITS.chars} characters`;
  if (CONTROL.test(v)) return `${what} contains a control character`;
  if (!allowEdges && v !== v.trim()) return `${what} has spaces at its ends (nothing is trimmed for you)`;
  return '';
}

const bigNumberProblem = (v) => (!finite(v) ? `must be a finite number, not ${SHOWN(v)}` : Math.abs(v) > LIMITS.maxAbs ? `is larger than ${LIMITS.maxAbs} in size` : '');

const ownFields = (o) => Object.fromEntries(Object.entries(o));
const DOC_KEYS = ['title', 'kind', 'event', 'unit', 'forecast', 'outcome', 'mean', 'sd', 'observed', 'group'];
const PROB_KEYS = ['event', 'forecast', 'outcome'];
const INT_KEYS = ['unit', 'mean', 'sd', 'observed'];
const FEW = 30; // a group smaller than this gets a warning

/**
 * Check a document and return { ok, errors, warnings, doc }. `doc` is a clean copy when ok, otherwise null. Nothing is
 * repaired: a number given as text, a value that is missing, an unknown field, a forecast outside [0, 1], an outcome that is
 * not 0 or 1 and a standard deviation that is not above zero are errors that name the place.
 *
 *   probability  { kind: 'probability', title?, event?, forecast: [p, ...], outcome: [0 | 1, ...], group?: { label?, values: [text, ...] } }
 *   interval     { kind: 'interval', title?, unit?, mean: [...], sd: [...], observed: [...], group?: ... }
 *
 * The lists have one entry per forecast, in the same order. A group is a text for each forecast (a round, a batch, a model):
 * the page can look at one group at a time and, for an interval, correct each group with the others.
 */
export function validateReliability(doc) {
  const errors = [];
  const warnings = [];
  let more = false;
  const add = (m) => { if (errors.length < LIMITS.problems) errors.push(m); else more = true; };
  const done = (out) => {
    if (more || errors.length >= LIMITS.problems) errors.push(`the list stops at the first ${LIMITS.problems} problems; more may follow`);
    return { ok: errors.length === 0, errors, warnings, doc: errors.length === 0 ? out : null };
  };
  if (!isObj(doc)) { add('the file must hold one object'); return done(null); }
  doc = ownFields(doc); // fields that are only inherited do not count
  for (const k of Object.keys(doc)) if (!DOC_KEYS.includes(k)) add(`unknown field "${k}" (known: ${DOC_KEYS.join(', ')})`);
  const out = { title: null, kind: null, event: null, unit: null, forecast: null, outcome: null, mean: null, sd: null, observed: null, group: null };
  if (!missing(doc.title)) { const p = textProblem(doc.title, 'title', { allowEdges: true }); if (p) add(p); else out.title = doc.title; }
  if (typeof doc.kind !== 'string' || !KINDS.includes(doc.kind)) { add(`"kind" ${missing(doc.kind) ? 'is missing; it' : 'is wrong; it'} must be one of ${KINDS.map((k) => `"${k}"`).join(', ')}${missing(doc.kind) ? '' : `, not ${SHOWN(doc.kind)}`}`); return done(null); }
  out.kind = doc.kind;
  const own = doc.kind === 'probability' ? PROB_KEYS : INT_KEYS;
  const other = doc.kind === 'probability' ? INT_KEYS : PROB_KEYS;
  for (const k of other) if (!missing(doc[k])) add(`"${k}" belongs to kind "${doc.kind === 'probability' ? 'interval' : 'probability'}", not "${doc.kind}"`);
  const listLength = (key) => {
    if (!Array.isArray(doc[key])) { add(`"${key}" must be a list`); return -1; }
    return doc[key].length;
  };
  const required = doc.kind === 'probability' ? ['forecast', 'outcome'] : ['mean', 'sd', 'observed'];
  const lens = required.map(listLength);
  if (lens.some((l) => l < 0)) return done(null);
  const n = lens[0];
  if (n === 0) add(`"${required[0]}" is empty`);
  if (n > LIMITS.points) add(`more than ${LIMITS.points} forecasts (${n})`);
  required.forEach((k, i) => { if (lens[i] !== n) add(`"${k}" has ${lens[i]} entries and "${required[0]}" has ${n}; one entry for each forecast is needed`); });
  if (errors.length) return done(null);
  const listOf = (key, check) => {
    const a = doc[key];
    const o = new Array(n);
    let bad = 0;
    for (let i = 0; i < n; i++) {
      const p = check(a[i]);
      if (p) { if (bad < 3) add(`${key}[${i}] ${p}`); bad++; } else o[i] = a[i];
    }
    if (bad > 3) add(`${key}: ${bad - 3} more entries with problems`);
    return bad ? null : o;
  };
  if (doc.kind === 'probability') {
    if (!missing(doc.event)) { const p = textProblem(doc.event, 'event', { allowEdges: true }); if (p) add(p); else out.event = doc.event; }
    out.forecast = listOf('forecast', (v) => (!finite(v) ? `must be a number from 0 to 1, not ${SHOWN(v)}` : v < 0 || v > 1 ? `is ${v}, outside 0 to 1` : ''));
    out.outcome = listOf('outcome', (v) => (v === 0 || v === 1 ? '' : `must be 0 or 1 (as numbers), not ${SHOWN(v)}`));
    if (out.forecast && out.outcome) {
      let ones = 0;
      for (const v of out.outcome) ones += v;
      if (ones === 0 || ones === n) warnings.push(`every outcome is ${ones === 0 ? 0 : 1}, so there is nothing to tell the forecasts apart on; the curve and the discrimination are not informative`);
      if (new Set(out.forecast).size === 1) warnings.push('every forecast is the same number, so the forecasts do not discriminate');
    }
  } else {
    if (!missing(doc.unit)) { const p = textProblem(doc.unit, 'unit'); if (p) add(p); else out.unit = doc.unit; }
    out.mean = listOf('mean', (v) => bigNumberProblem(v));
    out.sd = listOf('sd', (v) => (!finite(v) ? `must be a number above 0, not ${SHOWN(v)}` : v <= 0 ? `is ${v}; a standard deviation must be above 0` : v > LIMITS.maxAbs ? `is larger than ${LIMITS.maxAbs} in size` : ''));
    out.observed = listOf('observed', (v) => bigNumberProblem(v));
    if (out.mean && out.sd && out.observed) {
      let bad = 0;
      for (let i = 0; i < n; i++) {
        const z = Math.abs(out.observed[i] - out.mean[i]) / out.sd[i];
        if (!(z <= 1e150)) { if (bad < 3) add(`entry ${i}: the error is more than 1e150 times the standard deviation, which cannot be a standardised error`); bad++; }
      }
      if (bad > 3) add(`${bad - 3} more entries with an error far beyond the standard deviation`);
    }
  }
  if (!missing(doc.group)) {
    const g0 = doc.group;
    if (!isObj(g0)) add('"group" must be an object { label?, values }');
    else {
      const g = ownFields(g0);
      for (const k of Object.keys(g)) if (k !== 'label' && k !== 'values') add(`group: unknown field "${k}"`);
      let label = null;
      if (!missing(g.label)) { const p = textProblem(g.label, 'group label'); if (p) add(p); else label = g.label; }
      if (!Array.isArray(g.values)) add('group.values must be a list with a text for each forecast');
      else if (g.values.length !== n) add(`group.values has ${g.values.length} entries and there are ${n} forecasts`);
      else {
        let bad = 0;
        for (let i = 0; i < n; i++) { const p = textProblem(g.values[i], `group.values[${i}]`); if (p) { if (bad < 3) add(p); bad++; } }
        if (bad > 3) add(`group.values: ${bad - 3} more entries with problems`);
        if (!bad) {
          const names = [...new Set(g.values)];
          if (names.length > LIMITS.groups) add(`more than ${LIMITS.groups} groups (${names.length})`);
          else {
            out.group = { label, values: g.values.slice() };
            const sizes = new Map(names.map((x) => [x, 0]));
            for (const v of g.values) sizes.set(v, sizes.get(v) + 1);
            const few = names.filter((x) => sizes.get(x) < FEW);
            if (few.length) warnings.push(`${few.length === 1 ? 'the group' : 'groups'} ${few.slice(0, 3).map((x) => JSON.stringify(x)).join(', ')}${few.length > 3 ? ' and others' : ''} ${few.length === 1 ? 'has' : 'have'} fewer than ${FEW} forecasts, so what is said about ${few.length === 1 ? 'it' : 'them'} is uncertain`);
          }
        }
      }
    }
  }
  if (n < FEW && n > 0) warnings.push(`only ${n} forecasts: a reliability diagram of so few says little`);
  return done(out);
}

// ---- compiling ----------------------------------------------------------------------------------------------------

/**
 * Compile a validated document into typed arrays. For an interval it adds the absolute error and the standardised error of
 * every point. `groups` is null or { label, names (in order of first appearance), index (a group number for each point), sizes }.
 */
export function buildData(doc) {
  const n = doc.kind === 'probability' ? doc.forecast.length : doc.mean.length;
  const d = { kind: doc.kind, title: doc.title, event: doc.event, unit: doc.unit, n, groups: null, cache: new Map() };
  if (doc.group) {
    const names = [...new Set(doc.group.values)];
    const at = new Map(names.map((x, i) => [x, i]));
    const index = new Uint8Array(n);
    const sizes = new Array(names.length).fill(0);
    for (let i = 0; i < n; i++) { index[i] = at.get(doc.group.values[i]); sizes[index[i]]++; }
    d.groups = { label: doc.group.label, names, index, sizes };
  }
  if (doc.kind === 'probability') {
    d.forecast = Float64Array.from(doc.forecast);
    d.outcome = Uint8Array.from(doc.outcome);
  } else {
    d.mean = Float64Array.from(doc.mean);
    d.sd = Float64Array.from(doc.sd);
    d.observed = Float64Array.from(doc.observed);
    d.err = new Float64Array(n);
    d.z = new Float64Array(n);
    for (let i = 0; i < n; i++) { d.err[i] = Math.abs(d.observed[i] - d.mean[i]); d.z[i] = (d.observed[i] - d.mean[i]) / d.sd[i]; }
  }
  return d;
}

/** The point numbers of a group (ascending), or of all points when group is null. */
export function indicesOf(data, group = null) {
  if (group === null || group === undefined) {
    const all = new Uint32Array(data.n);
    for (let i = 0; i < data.n; i++) all[i] = i;
    return all;
  }
  if (!data.groups || !isInt(group, 0, data.groups.names.length - 1)) throw new RangeError('there is no such group');
  const out = new Uint32Array(data.groups.sizes[group]);
  let p = 0;
  for (let i = 0; i < data.n; i++) if (data.groups.index[i] === group) out[p++] = i;
  return out;
}

// ---- probability forecasts -------------------------------------------------------------------------------------------

/**
 * Forecasts grouped by their value: ascending distinct forecasts x, how many points each has (c) and how many of those had
 * the event (s). Points with the same forecast are one place on the curve, never split.
 */
function distinctForecasts(data, group) {
  const key = `distinct:${group}`;
  if (data.cache.has(key)) return data.cache.get(key);
  const idx = indicesOf(data, group);
  const f = data.forecast, y = data.outcome;
  const order = Uint32Array.from(idx).sort((a, b) => (f[a] < f[b] ? -1 : f[a] > f[b] ? 1 : a - b));
  const m = order.length;
  const x = [], c = [], s = [];
  const unique = new Uint32Array(m); // for each point in sorted order, which distinct forecast it has
  for (let p = 0; p < m; p++) {
    const i = order[p];
    if (x.length === 0 || f[i] !== x[x.length - 1]) { x.push(f[i]); c.push(0); s.push(0); }
    const j = x.length - 1;
    c[j]++; s[j] += y[i];
    unique[p] = j;
  }
  const r = { m, x: Float64Array.from(x), c: Float64Array.from(c), s: Float64Array.from(s), order, unique };
  data.cache.set(key, r);
  return r;
}

/**
 * Pool adjacent violators on groups of (events s, count c), in the order given: the blocks of the least-squares isotonic fit.
 * Means are compared by cross-multiplication, so that the pooling is decided on whole numbers, not on rounded fractions.
 * Returns { nb, start, end, sum, cnt } (end exclusive).
 */
export function pav(s, c) {
  const u = s.length;
  const start = new Int32Array(u), end = new Int32Array(u), sum = new Float64Array(u), cnt = new Float64Array(u);
  let nb = 0;
  for (let j = 0; j < u; j++) {
    start[nb] = j; end[nb] = j + 1; sum[nb] = s[j]; cnt[nb] = c[j]; nb++;
    while (nb >= 2 && sum[nb - 2] * cnt[nb - 1] > sum[nb - 1] * cnt[nb - 2]) {
      sum[nb - 2] += sum[nb - 1]; cnt[nb - 2] += cnt[nb - 1]; end[nb - 2] = end[nb - 1]; nb--;
    }
  }
  return { nb, start, end, sum, cnt };
}

/** The Brier score of forecasts with the given distinct values, counts and event counts, over m points. */
function brierOf(x, c, s, m) {
  let t = 0;
  for (let j = 0; j < x.length; j++) { const v = x[j]; t += (c[j] - s[j]) * v * v + s[j] * (1 - v) * (1 - v); }
  return t / m;
}

/** The Brier score of the recalibrated forecasts: the sum over blocks of s (c - s) / c, over m points. */
function recalibratedBrier(blocks, m) {
  let t = 0;
  for (let b = 0; b < blocks.nb; b++) t += (blocks.sum[b] * (blocks.cnt[b] - blocks.sum[b])) / blocks.cnt[b];
  return t / m;
}

/**
 * The reliability curve of the forecasts and the exact decomposition of the Brier score (the CORP approach of Dimitriadis,
 * Gneiting and Jordan): the forecasts are recalibrated by isotonic regression of the outcomes on them. Then
 *   Brier = miscalibration - discrimination + uncertainty, with
 *   miscalibration = Brier - Brier of the recalibrated forecasts,
 *   discrimination = uncertainty - Brier of the recalibrated forecasts,
 *   uncertainty    = the Brier score of always forecasting the base rate = base (1 - base),
 * which is an identity for every set of forecasts, and neither of the two parts is below zero.
 * Returns { n, base, brier, brierRecalibrated, mcb, dsc, unc, x, fit, count } (x the distinct forecasts, fit the recalibrated value at each).
 */
export function corp(data, group = null) {
  if (data.kind !== 'probability') throw new RangeError('this is not a probability file');
  const d = distinctForecasts(data, group);
  const { m, x, c, s } = d;
  if (m === 0) throw new RangeError('there are no forecasts in this group');
  let ones = 0;
  for (let j = 0; j < s.length; j++) ones += s[j];
  const base = ones / m;
  const blocks = pav(s, c);
  const fit = new Float64Array(x.length);
  for (let b = 0; b < blocks.nb; b++) { const v = blocks.sum[b] / blocks.cnt[b]; for (let j = blocks.start[b]; j < blocks.end[b]; j++) fit[j] = v; }
  const brier = brierOf(x, c, s, m);
  const rc = recalibratedBrier(blocks, m);
  const unc = base * (1 - base);
  const clamp = (v) => (v < 0 && v > -TINY ? 0 : v);
  return { n: m, base, brier, brierRecalibrated: rc, mcb: clamp(brier - rc), dsc: clamp(unc - rc), unc, x, fit, count: c, events: s };
}

/** The mean logarithmic score of the forecasts: { mean, certainWrong }. The mean is null when a forecast of 0 or 1 was wrong. */
export function logScore(data, group = null) {
  if (data.kind !== 'probability') throw new RangeError('this is not a probability file');
  const idx = indicesOf(data, group);
  let t = 0, bad = 0;
  for (const i of idx) {
    const p = data.forecast[i];
    if (data.outcome[i] === 1) { if (p === 0) bad++; else t -= Math.log(p); } else if (p === 1) bad++; else t -= Math.log(1 - p);
  }
  return { mean: bad ? null : t / idx.length, certainWrong: bad };
}

/**
 * The binned view: bins of equal width on [0, 1] (the forecast 1 goes in the last bin), or bins with equal numbers of points
 * (the cut after every m/bins points in order of forecast, moved on so that equal forecasts are never split; a bin that this
 * empties is dropped). For each bin: n, the mean forecast, the observed frequency with its Wilson interval at `confidence`.
 * Also the expected calibration error, the sum over bins of (n_b / n) |observed_b - mean forecast_b|, and the largest gap.
 */
export function binned(data, { mode = 'width', bins = DEFAULTS.bins, confidence = DEFAULTS.confidence, group = null } = {}) {
  if (data.kind !== 'probability') throw new RangeError('this is not a probability file');
  if (!Object.hasOwn(BIN_MODES, mode)) throw new RangeError(`mode must be one of ${Object.keys(BIN_MODES).join(', ')}`);
  if (!isInt(bins, 1, LIMITS.bins)) throw new RangeError(`bins must be a whole number from 1 to ${LIMITS.bins}`);
  const d = distinctForecasts(data, group);
  const { m, x, c, s } = d;
  const groupsOf = []; // runs of distinct forecasts
  if (mode === 'width') {
    const slot = new Map();
    for (let j = 0; j < x.length; j++) {
      const b = Math.min(Math.floor(x[j] * bins), bins - 1);
      if (!slot.has(b)) slot.set(b, groupsOf.push({ b, from: j, to: j + 1 }) - 1); else groupsOf[slot.get(b)].to = j + 1;
    }
  } else {
    // cut positions in units of points, then mapped to runs of distinct forecasts so that equal forecasts stay together
    const startOfRun = new Float64Array(x.length + 1);
    for (let j = 0; j < x.length; j++) startOfRun[j + 1] = startOfRun[j] + c[j];
    let from = 0;
    for (let g = 1; g <= bins && from < x.length; g++) {
      const target = g === bins ? m : Math.floor((g * m) / bins);
      let to = from;
      while (to < x.length && (startOfRun[to + 1] <= target || to === from)) to++; // at least one run
      if (g === bins) to = x.length;
      if (to > from) { groupsOf.push({ b: groupsOf.length, from, to }); from = to; }
    }
    if (from < x.length) groupsOf[groupsOf.length - 1].to = x.length;
  }
  const out = [];
  let ece = 0, mce = 0;
  for (const g of groupsOf) {
    let n = 0, k = 0, fs = 0;
    for (let j = g.from; j < g.to; j++) { n += c[j]; k += s[j]; fs += c[j] * x[j]; }
    const w = wilson(k, n, confidence);
    const meanForecast = fs / n, observed = k / n;
    const gap = Math.abs(observed - meanForecast);
    ece += (n / m) * gap;
    if (gap > mce) mce = gap;
    out.push({ bin: g.b, lo: x[g.from], hi: x[g.to - 1], n, events: k, meanForecast, observed, wilsonLo: w.lo, wilsonHi: w.hi });
  }
  return { mode, bins, n: m, confidence, ece, mce, rows: out };
}

/** How the forecasts are spread: counts in `bins` equal bins of [0, 1] (sharpness). */
export function forecastHistogram(data, bins = DEFAULTS.bins, group = null) {
  if (data.kind !== 'probability') throw new RangeError('this is not a probability file');
  if (!isInt(bins, 1, LIMITS.bins)) throw new RangeError(`bins must be a whole number from 1 to ${LIMITS.bins}`);
  const counts = new Array(bins).fill(0);
  const idx = indicesOf(data, group);
  for (const i of idx) counts[Math.min(Math.floor(data.forecast[i] * bins), bins - 1)]++;
  return { bins, counts, n: idx.length };
}

/**
 * The test of calibration and the consistency band, by resampling. Under the claim that the forecasts are calibrated, an
 * outcome is 1 with the probability the forecast states. So outcomes are drawn from the forecasts `reps` times (with the seed),
 * each time the isotonic recalibration and its miscalibration are computed, and
 *   p = (1 + number of draws whose miscalibration is at least the observed one) / (reps + 1)
 * is the Monte Carlo p-value (smaller is stronger evidence of miscalibration; it can never be below 1 / (reps + 1)).
 * The band is the central `band` share of the recalibrated values the draws give at up to LIMITS.bandPoints forecast values
 * spread evenly through the distinct forecasts, joined by straight lines. It is pointwise: it does not say that the whole curve
 * will lie inside it with that probability. Work is done in slices: step(n) runs up to n more draws.
 */
export function bandRunner(data, { group = null, reps = DEFAULTS.reps, seed = DEFAULTS.seed, band = DEFAULTS.band } = {}) {
  if (data.kind !== 'probability') throw new RangeError('this is not a probability file');
  if (!isInt(reps, 1, LIMITS.reps)) throw new RangeError(`reps must be a whole number from 1 to ${LIMITS.reps}`);
  if (!isInt(seed, 0, 2 ** 32 - 1)) throw new RangeError('seed must be a whole number from 0 to 4294967295');
  if (!(band > 0 && band < 1)) throw new RangeError('band must be strictly between 0 and 1');
  const d = distinctForecasts(data, group);
  const { m, x, c, order, unique } = d;
  const observed = corp(data, group);
  const u = x.length;
  const P = Math.min(u, LIMITS.bandPoints);
  const pos = new Int32Array(P);
  for (let q = 0; q < P; q++) pos[q] = P === 1 ? 0 : Math.round((q * (u - 1)) / (P - 1));
  const fits = new Float64Array(reps * P);
  const mcb = new Float64Array(reps);
  const r = rng(seed);
  const f = data.forecast;
  const sStar = new Float64Array(u);
  let done = 0;
  const probs = new Float64Array(m);
  for (let p = 0; p < m; p++) probs[p] = f[order[p]];
  const stepOne = () => {
    sStar.fill(0);
    for (let p = 0; p < m; p++) if (r() < probs[p]) sStar[unique[p]]++;
    const blocks = pav(sStar, c);
    const bs = brierOf(x, c, sStar, m);
    const rc = recalibratedBrier(blocks, m);
    mcb[done] = bs - rc;
    // the recalibrated value at each chosen position
    let b = 0;
    for (let q = 0; q < P; q++) {
      const j = pos[q];
      while (blocks.end[b] <= j) b++;
      fits[done * P + q] = blocks.sum[b] / blocks.cnt[b];
    }
  };
  return {
    get done() { return done >= reps; },
    progress() { return { done, total: reps }; },
    step(count = 1) {
      const end = Math.min(reps, done + count);
      while (done < end) { stepOne(); done++; }
    },
    result() {
      if (done < reps) throw new RangeError('the run is not finished');
      let atLeast = 0;
      for (let k = 0; k < reps; k++) if (mcb[k] >= observed.mcb - TINY) atLeast++;
      const lo = new Float64Array(P), hi = new Float64Array(P), xs = new Float64Array(P);
      const col = new Float64Array(reps);
      const a = ((1 - band) / 2) * 100;
      for (let q = 0; q < P; q++) {
        for (let k = 0; k < reps; k++) col[k] = fits[k * P + q];
        const sorted = col.slice().sort();
        lo[q] = percentile(sorted, a);
        hi[q] = percentile(sorted, 100 - a);
        xs[q] = x[pos[q]];
      }
      return { reps, seed, band, pValue: (1 + atLeast) / (reps + 1), x: xs, lo, hi };
    },
  };
}

/** The run of bandRunner in one go. */
export function bandRun(data, options = {}) {
  const r = bandRunner(data, options);
  r.step(r.progress().total);
  return r.result();
}

// ---- interval forecasts --------------------------------------------------------------------------------------------------

/**
 * How often the observed value lay inside the central interval of the stated normal forecast for a nominal level: the number
 * inside (|observed - mean| <= z sd, with z the normal quantile of the level), the share, and its Wilson interval.
 */
export function coverage(data, level, { confidence = DEFAULTS.confidence, group = null } = {}) {
  if (data.kind !== 'interval') throw new RangeError('this is not an interval file');
  const z = zForLevel(level);
  const idx = indicesOf(data, group);
  let k = 0;
  for (const i of idx) if (data.err[i] <= z * data.sd[i]) k++;
  const n = idx.length;
  const w = wilson(k, n, confidence);
  return { level, z, k, n, observed: k / n, lo: w.lo, hi: w.hi };
}

/** The nominal levels of the calibration curve: 0.05, 0.10 ... 0.95. */
export const CURVE_LEVELS = Object.freeze(Array.from({ length: 19 }, (_, i) => Number(((i + 1) * 0.05).toFixed(2))));

/** The calibration curve: coverage at each nominal level. A calibrated forecast lies on the diagonal. */
export function coverageCurve(data, { levels = CURVE_LEVELS, confidence = DEFAULTS.confidence, group = null } = {}) {
  return levels.map((L) => coverage(data, L, { confidence, group }));
}

/**
 * The probability integral transform of each point, Phi((observed - mean) / sd), in `bins` equal bins of [0, 1]: a calibrated
 * forecast puts the same number in every bin. The band is the normal approximation of a bin count, n/bins +- z sqrt(n p (1 - p)),
 * with p = 1 / bins, at `confidence`.
 */
export function pit(data, { bins = DEFAULTS.bins, confidence = DEFAULTS.confidence, group = null } = {}) {
  if (data.kind !== 'interval') throw new RangeError('this is not an interval file');
  if (!isInt(bins, 1, LIMITS.bins)) throw new RangeError(`bins must be a whole number from 1 to ${LIMITS.bins}`);
  const idx = indicesOf(data, group);
  const counts = new Array(bins).fill(0);
  for (const i of idx) counts[Math.min(Math.floor(phi(data.z[i]) * bins), bins - 1)]++;
  const n = idx.length;
  const expected = n / bins;
  const half = zForLevel(confidence) * Math.sqrt(n * (1 / bins) * (1 - 1 / bins));
  return { bins, n, counts, expected, bandLo: Math.max(0, expected - half), bandHi: expected + half, confidence };
}

/**
 * Scores of a normal forecast: the mean standardised error (0 when unbiased, with its standard error), the root mean square of
 * the standardised errors (1 when the stated spread is right on average), the mean stated spread, the mean absolute error and the
 * mean CRPS. Calibration is cheap without sharpness, which is why the spread and the CRPS are given with it.
 */
export function intervalScores(data, group = null) {
  if (data.kind !== 'interval') throw new RangeError('this is not an interval file');
  const idx = indicesOf(data, group);
  const n = idx.length;
  let sz = 0, sz2 = 0, ssd = 0, sae = 0, sc = 0;
  for (const i of idx) { const z = data.z[i]; sz += z; sz2 += z * z; ssd += data.sd[i]; sae += data.err[i]; sc += crpsNormal(data.mean[i], data.sd[i], data.observed[i]); }
  const meanZ = sz / n;
  let q = 0;
  for (const i of idx) { const t = data.z[i] - meanZ; q += t * t; }
  return { n, meanZ, seZ: n > 1 ? Math.sqrt(q / (n - 1) / n) : null, rmsZ: Math.sqrt(sz2 / n), meanSd: ssd / n, meanAbsError: sae / n, crps: sc / n };
}

/**
 * Does a larger stated spread go with a larger error? The Spearman correlation of sd and |error| over the points of the group,
 * with a percentile bootstrap interval over `reps` resamples of the points with replacement (seeded). Runs in slices.
 */
export function spreadErrorRunner(data, { group = null, reps = DEFAULTS.bootstrap, seed = DEFAULTS.seed, confidence = DEFAULTS.confidence } = {}) {
  if (data.kind !== 'interval') throw new RangeError('this is not an interval file');
  if (!isInt(reps, 1, LIMITS.reps)) throw new RangeError(`reps must be a whole number from 1 to ${LIMITS.reps}`);
  if (!isInt(seed, 0, 2 ** 32 - 1)) throw new RangeError('seed must be a whole number from 0 to 4294967295');
  const idx = indicesOf(data, group);
  const n = idx.length;
  const a = new Float64Array(n), b = new Float64Array(n);
  for (let p = 0; p < n; p++) { a[p] = data.sd[idx[p]]; b[p] = data.err[idx[p]]; }
  const rho = spearman(a, b);
  const r = rng(seed);
  const boot = [];
  const sa = new Float64Array(n), sb = new Float64Array(n);
  let done = 0, undefinedCount = 0;
  return {
    get done() { return done >= reps; },
    progress() { return { done, total: reps }; },
    step(count = 1) {
      const end = Math.min(reps, done + count);
      for (; done < end; done++) {
        for (let p = 0; p < n; p++) { const j = Math.floor(r() * n); sa[p] = a[j]; sb[p] = b[j]; }
        const v = spearman(sa, sb);
        if (v === null) undefinedCount++; else boot.push(v);
      }
    },
    result() {
      if (done < reps) throw new RangeError('the run is not finished');
      const sorted = Float64Array.from(boot).sort();
      const alpha = ((1 - confidence) / 2) * 100;
      return { n, rho, reps, seed, confidence, lo: percentile(sorted, alpha), hi: percentile(sorted, 100 - alpha), undefinedResamples: undefinedCount };
    },
  };
}

export function spreadError(data, options = {}) {
  const r = spreadErrorRunner(data, options);
  r.step(r.progress().total);
  return r.result();
}

/**
 * The conformal quantile of studentised errors at `level`, by the rule the lab's calibration code uses: with n calibration scores
 * and need = ceil((n + 1) level), the level of the quantile is q = min(1, need / n) and the value is the one numpy.quantile(...,
 * method="higher") gives, the sorted score at position ceil(q (n - 1)) counting from 0. That is the (need + 1)-th smallest score
 * when need < n, and the largest when need >= n. The plain split-conformal quantile is the need-th smallest, so this rule is one
 * rank more cautious than it (never less), and the coverage guarantee of the plain rule holds with it. Takes the scores in any order.
 */
export function conformalQuantile(scores, level) {
  const n = scores.length;
  if (n === 0) throw new RangeError('there are no calibration scores');
  if (!(level > 0 && level < 1)) throw new RangeError('the level must be strictly between 0 and 1');
  const sorted = Float64Array.from(scores).sort();
  const q = Math.min(1, Math.ceil((n + 1) * level) / n);
  return sorted[Math.ceil(q * (n - 1))];
}

/**
 * Leave-one-group-out conformal correction: for each group, the quantile q is taken from the studentised errors |observed - mean| / sd
 * of all the other groups, and the interval mean +- q sd is applied to the group itself, so that no group is corrected with its
 * own errors. Reports each group's coverage after the correction with its Wilson interval, and the pooled coverage. When the groups
 * are not exchangeable (a round that behaves differently from the others) the correction does not repair that.
 */
export function leaveOneGroupOut(data, level, { confidence = DEFAULTS.confidence } = {}) {
  if (data.kind !== 'interval') throw new RangeError('this is not an interval file');
  if (!data.groups || data.groups.names.length < 2) throw new RangeError('the correction needs at least two groups');
  if (!(level > 0 && level < 1)) throw new RangeError('the level must be strictly between 0 and 1');
  const scores = new Float64Array(data.n);
  for (let i = 0; i < data.n; i++) scores[i] = data.err[i] / data.sd[i];
  const perGroup = [];
  let kAll = 0, nAll = 0;
  for (let g = 0; g < data.groups.names.length; g++) {
    const cal = [];
    for (let i = 0; i < data.n; i++) if (data.groups.index[i] !== g) cal.push(scores[i]);
    const q = conformalQuantile(cal, level);
    let k = 0, n = 0;
    for (let i = 0; i < data.n; i++) if (data.groups.index[i] === g) { n++; if (scores[i] <= q) k++; }
    const w = wilson(k, n, confidence);
    perGroup.push({ group: g, name: data.groups.names[g], n, nCalibration: cal.length, q, k, observed: k / n, lo: w.lo, hi: w.hi, z: zForLevel(level) });
    kAll += k; nAll += n;
  }
  const w = wilson(kAll, nAll, confidence);
  return { level, confidence, perGroup, pooled: { n: nAll, k: kAll, observed: kAll / nAll, lo: w.lo, hi: w.hi } };
}

// ---- the record ----------------------------------------------------------------------------------------------------

function canonical(x) {
  if (Array.isArray(x)) return `[${x.map(canonical).join(',')}]`;
  if (x && typeof x === 'object') return `{${Object.keys(x).sort().map((k) => `${JSON.stringify(k)}:${canonical(x[k])}`).join(',')}}`;
  return JSON.stringify(x);
}

/**
 * The record of what is shown: a SHA-256 of the validated document as canonical JSON, the counts, and a SHA-256 of the rules
 * the page follows. I left out the date and the machine on purpose. Throws a RangeError with the first problem when the
 * document is not valid.
 */
export function provenance(doc) {
  const v = validateReliability(doc);
  if (!v.ok) throw new RangeError(`the document cannot be summarised: ${v.errors[0]}`);
  const rules = {
    probability: 'the reliability curve is the least-squares isotonic regression of the outcomes on the forecasts (pool adjacent violators, equal forecasts together); Brier = miscalibration - discrimination + uncertainty exactly, with miscalibration = Brier - Brier of the recalibrated forecasts, discrimination = base (1 - base) - Brier of the recalibrated forecasts',
    test: 'outcomes drawn from the forecasts with a seeded generator; p = (1 + number of draws with miscalibration at least the observed) / (draws + 1); the band is pointwise',
    bins: 'equal width: the forecast 1 goes in the last bin; equal count: cuts after every n / bins points in order of forecast, moved on so that equal forecasts are not split; ece = sum of (n_b / n) |observed_b - mean forecast_b|',
    interval: 'coverage of a nominal level is the share of points with |observed - mean| <= z sd, z the normal quantile of (1 + level) / 2; the interval of a share is the Wilson score interval; the probability integral transform is the normal distribution function of the standardised error; CRPS in closed form',
    spread: 'Spearman correlation with mean ranks for ties; the interval is the percentile bootstrap over resamples of the points with replacement, seeded',
    conformal: 'the quantile of |observed - mean| / sd over the other groups at level min(1, ceil((n + 1) level) / n) by the rule that takes the next value up (numpy method higher, the sorted score at position ceil(q (n - 1)) from 0); each group is corrected with the others only',
    limits: LIMITS,
  };
  const d = v.doc;
  const n = d.kind === 'probability' ? d.forecast.length : d.mean.length;
  const counts = { kind: d.kind, points: n, groups: d.group ? new Set(d.group.values).size : 0 };
  return { tool: 'reliability-diagram', version: VERSION, inputSha256: sha256(canonical(d)), counts, rules, rulesSha256: sha256(canonical(rules)) };
}

// ---- reading a table -----------------------------------------------------------------------------------------------

/**
 * Read CSV text into a list of rows of text. Quoted fields, doubled quotes inside them, CRLF and a leading byte-order mark
 * are handled. A quote that is never closed, a row of the wrong length or text beyond LIMITS.csvChars throws a RangeError.
 */
export function parseCsv(text) {
  if (typeof text !== 'string') throw new RangeError('the CSV must be given as text');
  if (text.length > LIMITS.csvChars) throw new RangeError(`the CSV is longer than ${LIMITS.csvChars} characters`);
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
  const rows = [];
  let row = [], field = '', quoted = false, started = false, closed = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (closed && ch !== ',' && ch !== '\n' && ch !== '\r') throw new RangeError('the CSV has text after the closing quote of a field');
    closed = false;
    if (quoted) {
      if (ch === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else { quoted = false; closed = true; } } else field += ch;
    } else if (ch === '"' && field === '' && !started) { quoted = true; started = true; }
    else if (ch === ',') { row.push(field); field = ''; started = false; }
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(field); field = ''; started = false;
      if (!(row.length === 1 && row[0] === '')) rows.push(row);
      row = [];
    } else { field += ch; started = true; }
  }
  if (quoted) throw new RangeError('the CSV has a quoted field that is never closed');
  if (field !== '' || row.length) { row.push(field); rows.push(row); }
  if (!rows.length) throw new RangeError('the CSV is empty');
  const width = rows[0].length;
  rows.forEach((r, i) => { if (r.length !== width) throw new RangeError(`CSV line ${i + 1} has ${r.length} fields, the header has ${width}`); });
  return rows;
}

const NUMBER = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
const cellNumber = (v, what, where) => {
  if (!NUMBER.test(v.trim())) throw new RangeError(`${where}: ${what} "${v.length > 30 ? `${v.slice(0, 30)}...` : v}" is not a number (an empty cell is not allowed either: drop the row)`);
  return Number(v);
};

/**
 * A document from CSV text, with the columns named in `spec`:
 *   { kind: 'probability', forecast, outcome, group?, title?, event?, groupLabel? }
 *   { kind: 'interval', mean, sd, observed, group?, title?, unit?, groupLabel? }
 * No cell may be empty: a row with a missing value has to be dropped by the caller, since a forecast cannot be checked without
 * what happened. Returns a document ready for validateReliability, which does the checking of the values.
 */
export function reliabilityFromCsv(text, spec) {
  if (!isObj(spec)) throw new RangeError('the table description must be an object');
  const rows = parseCsv(text);
  const head = rows[0].map((h) => h.trim());
  const seen = new Set();
  head.forEach((h) => { if (seen.has(h)) throw new RangeError(`the CSV has the column "${h}" twice`); seen.add(h); });
  const body = rows.slice(1);
  const at = (column, what) => {
    if (typeof column !== 'string') throw new RangeError(`${what}: the column name must be text`);
    const i = head.indexOf(column);
    if (i < 0) throw new RangeError(`the CSV has no column "${column}" (${what})`);
    return i;
  };
  const numbers = (column, what) => { const i = at(column, what); return body.map((r, k) => cellNumber(r[i], column, `CSV line ${k + 2}`)); };
  const doc = { kind: spec.kind };
  if (spec.title !== undefined) doc.title = spec.title;
  if (spec.kind === 'probability') {
    doc.forecast = numbers(spec.forecast, 'forecast');
    doc.outcome = numbers(spec.outcome, 'outcome');
    if (spec.event !== undefined) doc.event = spec.event;
  } else if (spec.kind === 'interval') {
    doc.mean = numbers(spec.mean, 'mean');
    doc.sd = numbers(spec.sd, 'sd');
    doc.observed = numbers(spec.observed, 'observed');
    if (spec.unit !== undefined) doc.unit = spec.unit;
  } else throw new RangeError(`"kind" must be one of ${KINDS.map((k) => `"${k}"`).join(', ')}`);
  if (spec.group !== undefined) {
    const i = at(spec.group, 'group');
    doc.group = { values: body.map((r, k) => { if (r[i] === '') throw new RangeError(`CSV line ${k + 2}: the group is empty`); return r[i]; }) };
    if (spec.groupLabel !== undefined) doc.group.label = spec.groupLabel;
  }
  return doc;
}

// ---- words for the page ----------------------------------------------------------------------------------------------

const pc = (v) => (v === null || v === undefined || Number.isNaN(v) ? 'n/a' : `${Number((v * 100).toPrecision(3))}%`);

/**
 * What the test of calibration says, in words that claim no more than it shows. `test` is the result of bandRun (or null while
 * it runs). A p-value above 0.05 is never read as a proof of calibration.
 */
export function verdictProbability({ test, n }) {
  if (!test) return 'The test of calibration is running.';
  const p = test.pValue;
  const k = Math.round(p * (test.reps + 1)) - 1;
  const draws = `${k} of ${test.reps} draws of outcomes from these forecasts were at least as miscalibrated as the real outcomes (p = ${formatNumber(p, 2)}).`;
  return p <= 0.05
    ? `${draws} That is evidence that the forecasts are not calibrated.`
    : `${draws} That does not show that the forecasts are calibrated: with ${n} forecasts only a large miscalibration would show.`;
}

/** What the coverage of one nominal level says: whether the nominal level lies inside the Wilson interval of the observed share. */
export function verdictCoverage(c) {
  const head = `Of ${c.n} observed values, ${c.k} (${pc(c.observed)}) fell inside the central ${pc(c.level)} interval; the Wilson interval of that share is ${pc(c.lo)} to ${pc(c.hi)}.`;
  if (c.level < c.lo) return `${head} The nominal level is below it: the observed values fell inside more often than stated, so the stated spread is wider than the errors need.`;
  if (c.level > c.hi) return `${head} The nominal level is above it: the observed values fell inside less often than stated, so the stated spread is narrower than the errors.`;
  return `${head} The nominal level lies inside it: the coverage is consistent with the stated spread at this sample size.`;
}

/** One sentence that says what the picture shows, for a screen reader. */
export function describeChart({ kind, n, group = null, groupName = null }) {
  const part = group === null ? `${n} forecasts` : `${n} forecasts of the group ${groupName}`;
  return kind === 'probability'
    ? `Reliability diagram of ${part}: the observed frequency of the event against the forecast probability, with the line of perfect calibration.`
    : `Calibration curve of ${part}: the share of observed values inside the central interval against its nominal level, with the line of perfect calibration.`;
}

export const formatNumber = (v, digits = 3) => (v === null || v === undefined || Number.isNaN(v) ? 'n/a' : v === 0 ? '0' : Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5 ? v.toExponential(digits - 1) : String(Number(v.toPrecision(digits))));
