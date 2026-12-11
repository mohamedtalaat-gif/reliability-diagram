import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { LIMITS, validateReliability, buildData, provenance } from '../src/core.js';

const SPECIAL = { __NaN__: NaN, __Infinity__: Infinity, '__-Infinity__': -Infinity };
const revive = (x) => (typeof x === 'string' && Object.hasOwn(SPECIAL, x) ? SPECIAL[x] : Array.isArray(x) ? x.map(revive) : x && typeof x === 'object' ? Object.fromEntries(Object.entries(x).map(([k, v]) => [k, revive(v)])) : x);
const raw = JSON.parse(readFileSync(new URL('./hostile.json', import.meta.url), 'utf8'));
// the document of "__proto__ as a field" has to keep that key as an own property, which JSON.parse does and Object.fromEntries does too
const hostile = { documents: raw.documents.map((c) => ({ ...c, value: revive(c.value) })) };

const goodP = () => ({ kind: 'probability', forecast: [0.2, 0.8, 0.5], outcome: [0, 1, 1] });
const goodI = () => ({ kind: 'interval', mean: [0, 1, 2], sd: [1, 1, 1], observed: [0.1, 1.2, 1.9] });
const deepFreeze = (o) => { if (o && typeof o === 'object') { Object.values(o).forEach(deepFreeze); Object.freeze(o); } return o; };

test('every hostile document is refused whole, with a message that names the place and the reason, and nothing is returned from it', () => {
  assert.ok(hostile.documents.length >= 80, `${hostile.documents.length} documents`);
  for (const c of hostile.documents) {
    let v;
    assert.doesNotThrow(() => { v = validateReliability(c.value); }, c.name);
    assert.equal(v.ok, false, c.name);
    assert.equal(v.doc, null, `${c.name}: a refused document returns no copy`);
    assert.ok(v.errors.some((e) => e.includes(c.expect)), `${c.name}: wanted "${c.expect}" in ${JSON.stringify(v.errors)}`);
    assert.throws(() => provenance(c.value), (e) => e instanceof RangeError && e.message.length > 20, `${c.name}: no record for a refused document`);
  }
});

test('every hostile name is different, so no case is counted twice', () => {
  const names = hostile.documents.map((c) => c.name);
  assert.equal(new Set(names).size, names.length);
});

test('every message is a plain sentence: no [object Object], no undefined, no NaN left over from a template', () => {
  for (const c of hostile.documents) {
    for (const e of validateReliability(c.value).errors) {
      assert.ok(!/\[object|undefined|\$\{/.test(e), `${c.name}: ${e}`);
      assert.ok(e.length < 400, `${c.name}: a message of ${e.length} characters`);
    }
  }
});

test('the good documents of both kinds are accepted, and the copy is not the same object as the input', () => {
  for (const d of [goodP(), goodI()]) {
    const v = validateReliability(d);
    assert.equal(v.ok, true, v.errors.join('; '));
    assert.deepEqual(v.errors, []);
    assert.notEqual(v.doc, d);
    for (const k of ['forecast', 'outcome', 'mean', 'sd', 'observed']) if (d[k]) assert.notEqual(v.doc[k], d[k], k);
  }
});

test('validation does not change its input, accepts a frozen input and does not follow an inherited field', () => {
  const frozen = deepFreeze(goodI());
  assert.equal(validateReliability(frozen).ok, true);
  const before = JSON.stringify(goodP());
  const d = goodP();
  validateReliability(d);
  assert.equal(JSON.stringify(d), before);
  const inherited = Object.create({ kind: 'probability', forecast: [0.5], outcome: [1] });
  const v = validateReliability(inherited);
  assert.equal(v.ok, false, 'fields that are only inherited do not count');
});

test('a changed copy of the output does not reach the input, and the compiled data does not share its arrays with the document', () => {
  const d = goodP();
  const v = validateReliability(d);
  v.doc.forecast[0] = 0.99;
  assert.equal(d.forecast[0], 0.2);
  const data = buildData(validateReliability(d).doc);
  data.forecast[0] = 0.77;
  assert.equal(d.forecast[0], 0.2);
});

test('NaN and the infinities, which JSON cannot carry, are refused in every number list of both kinds', () => {
  for (const [name, v] of [['NaN', NaN], ['Infinity', Infinity], ['-Infinity', -Infinity]]) {
    for (const [doc, key, text] of [[goodP(), 'forecast', 'must be a number from 0 to 1'], [goodI(), 'mean', 'must be a finite number'], [goodI(), 'sd', 'must be a number above 0'], [goodI(), 'observed', 'must be a finite number']]) {
      doc[key][1] = v;
      const r = validateReliability(doc);
      assert.equal(r.ok, false, `${key} ${name}`);
      assert.ok(r.errors.some((e) => e.includes(`${key}[1] ${text}`) && e.includes(name)), `${key} ${name}: ${r.errors}`);
    }
  }
  assert.equal(JSON.parse('{"x":1e999}').x, Infinity);
});

test('the limits are refused exactly at the limit: 200,000 forecasts pass, 200,001 do not', () => {
  const make = (n) => ({ kind: 'probability', forecast: new Array(n).fill(0.5), outcome: new Array(n).fill(1) });
  assert.equal(validateReliability(make(LIMITS.points)).ok, true);
  const r = validateReliability(make(LIMITS.points + 1));
  assert.equal(r.ok, false);
  assert.ok(r.errors.some((e) => e.includes(`more than ${LIMITS.points} forecasts`)));
  const groups = (g) => ({ kind: 'probability', forecast: new Array(g).fill(0.5), outcome: new Array(g).fill(1), group: { values: Array.from({ length: g }, (_, i) => `g${i}`) } });
  assert.equal(validateReliability(groups(LIMITS.groups)).ok, true);
  assert.equal(validateReliability(groups(LIMITS.groups + 1)).ok, false);
  const long = (n) => ({ ...goodP(), title: 'x'.repeat(n) });
  assert.equal(validateReliability(long(LIMITS.chars)).ok, true);
  assert.equal(validateReliability(long(LIMITS.chars + 1)).ok, false);
  const big = (v) => ({ ...goodI(), mean: [v, 0, 0] });
  assert.equal(validateReliability(big(LIMITS.maxAbs)).ok, true);
  assert.equal(validateReliability(big(-LIMITS.maxAbs)).ok, true);
  assert.equal(validateReliability(big(LIMITS.maxAbs * 1.0001)).ok, false);
});

test('the edges of the allowed values are accepted: forecasts of exactly 0 and 1, the smallest and largest standard deviation, an observed value equal to its mean', () => {
  assert.equal(validateReliability({ kind: 'probability', forecast: [0, 1, 0, 1], outcome: [0, 1, 0, 1] }).ok, true);
  assert.equal(validateReliability({ kind: 'interval', mean: [0, 5], sd: [Number.MIN_VALUE * 1e10, LIMITS.maxAbs], observed: [0, 5] }).ok, true);
  assert.equal(validateReliability({ kind: 'interval', mean: [-0], sd: [1], observed: [0] }).ok, true);
});

test('the number of problems listed is capped, and the list says so when it is cut', () => {
  const n = 500;
  const v = validateReliability({ kind: 'interval', mean: new Array(n).fill(0), sd: new Array(n).fill(0), observed: new Array(n).fill(0), ...Object.fromEntries(Array.from({ length: 150 }, (_, i) => [`bad${i}`, 1])) });
  assert.equal(v.ok, false);
  assert.ok(v.errors.length <= LIMITS.problems + 1, `${v.errors.length} messages`);
  assert.ok(v.errors[v.errors.length - 1].includes('more may follow'));
});

test('warnings are given for small samples, one outcome, one forecast value and small groups, and never stop the file', () => {
  let v = validateReliability({ kind: 'probability', forecast: [0.2, 0.4], outcome: [1, 1] });
  assert.equal(v.ok, true);
  assert.ok(v.warnings.some((w) => w.includes('only 2 forecasts')));
  assert.ok(v.warnings.some((w) => w.includes('every outcome is 1')));
  v = validateReliability({ kind: 'probability', forecast: [0.5, 0.5], outcome: [0, 1] });
  assert.ok(v.warnings.some((w) => w.includes('every forecast is the same number')));
  const f = Array.from({ length: 40 }, (_, i) => (i + 0.5) / 40), o = f.map((_, i) => i % 2);
  v = validateReliability({ kind: 'probability', forecast: f, outcome: o, group: { values: f.map((_, i) => (i < 35 ? 'big' : 'small')) } });
  assert.equal(v.ok, true);
  assert.ok(v.warnings.some((w) => w.includes('"small"') && w.includes('fewer than 30')), v.warnings.join(' | '));
  assert.ok(!v.warnings.some((w) => w.includes('"big"')));
  v = validateReliability({ kind: 'probability', forecast: f, outcome: o });
  assert.deepEqual(v.warnings, []);
});

test('markup in text fields is accepted as text and kept as text (the page escapes it when it draws)', () => {
  const d = { ...goodP(), title: '<img src=x onerror=alert(1)>', event: '"><script>1</script>', group: { label: '<b>', values: ['<i>', '&amp;', "'"] } };
  const v = validateReliability(d);
  assert.equal(v.ok, true);
  assert.equal(v.doc.title, d.title);
  assert.deepEqual(v.doc.group.values, d.group.values);
});
