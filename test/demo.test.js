import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { demoFiles, makeProbability, makeInterval, SEED } from '../scripts/make-demo.mjs';
import { validateReliability, buildData, corp, bandRun, coverage, leaveOneGroupOut, binned } from '../src/core.js';

const read = (f) => readFileSync(new URL(`../demo/${f}`, import.meta.url), 'utf8');

test('the demo files are exactly what the generator writes: no number in them is typed in', () => {
  const made = demoFiles();
  for (const [name, text] of Object.entries(made)) assert.equal(read(name), text, name);
  assert.deepEqual(Object.keys(made).sort(), ['interval.json', 'probability.json']);
});

test('the generator is deterministic and the seed is the one the page states', () => {
  assert.equal(JSON.stringify(makeProbability()), JSON.stringify(makeProbability()));
  assert.equal(JSON.stringify(makeInterval()), JSON.stringify(makeInterval()));
  assert.equal(SEED, 20261211);
});

test('both demo files are valid documents of the planned size with no warning, and say in their title that they are synthetic', () => {
  for (const [f, kind, n, groups] of [['probability.json', 'probability', 1500, 3], ['interval.json', 'interval', 420, 4]]) {
    const doc = JSON.parse(read(f));
    const v = validateReliability(doc);
    assert.equal(v.ok, true, v.errors.join('; '));
    assert.deepEqual(v.warnings, [], f);
    const d = buildData(v.doc);
    assert.equal(d.kind, kind); assert.equal(d.n, n); assert.equal(d.groups.names.length, groups);
    assert.match(doc.title, /synthetic/i);
  }
});

test('the demo shows what the README says about it: two batches that the test rejects, one that it does not; intervals that are too narrow and a correction that repairs them', () => {
  const p = buildData(validateReliability(JSON.parse(read('probability.json'))).doc);
  const pv = [0, 1, 2].map((g) => bandRun(p, { group: g, reps: 300, seed: 1 }).pValue);
  assert.ok(pv[0] < 0.01 && pv[1] < 0.01, `batches A and B: ${pv}`);
  assert.ok(pv[2] > 0.1, `batch C: ${pv[2]}`);
  assert.ok(corp(p, 0).mcb > 2 * corp(p, 2).mcb);
  assert.ok(binned(p, { group: 0 }).ece > binned(p, { group: 2 }).ece);
  const i = buildData(validateReliability(JSON.parse(read('interval.json'))).doc);
  const c = coverage(i, 0.9);
  assert.ok(c.hi < 0.9, `the 90% interval holds ${c.observed} (to ${c.hi})`);
  const lo = leaveOneGroupOut(i, 0.9);
  assert.ok(lo.pooled.lo < 0.9 && lo.pooled.hi > 0.9, `after the correction the 90% level lies inside ${lo.pooled.lo} to ${lo.pooled.hi}`);
});

test('the demo holds no structure, name or identifier of anything real', () => {
  for (const f of ['probability.json', 'interval.json']) {
    const text = read(f);
    assert.doesNotMatch(text, /smiles|inchi|\bcas\b|compound|patient|sample_id|chembl|pubchem/i, f);
    const doc = JSON.parse(text);
    assert.deepEqual(Object.keys(doc).sort().filter((k) => !['kind', 'title', 'event', 'unit', 'forecast', 'outcome', 'mean', 'sd', 'observed', 'group'].includes(k)), []);
    assert.ok(doc.group.values.every((g) => /^(batch [A-C]|round [1-4])$/.test(g)));
  }
});
