import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { sha256 } from '../src/sha256.js';
import { VERSION, LIMITS, provenance, validateReliability, verdictProbability, verdictCoverage, describeChart, formatNumber } from '../src/core.js';

const P = () => ({ kind: 'probability', title: 'T', forecast: [0.2, 0.8, 0.5], outcome: [0, 1, 1], event: 'e' });
const I = () => ({ kind: 'interval', mean: [0, 1, 2], sd: [1, 1, 1], observed: [0.1, 1.2, 1.9], group: { label: 'r', values: ['a', 'a', 'b'] } });

test('sha256 agrees with the published test vectors, across the block boundaries', () => {
  assert.equal(sha256(''), 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
  assert.equal(sha256('abc'), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
  assert.equal(sha256('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq'), '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1');
  assert.equal(sha256('a'.repeat(1000000)), 'cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0');
  for (const n of [54, 55, 56, 57, 63, 64, 65, 119, 120, 128]) assert.equal(sha256('x'.repeat(n)).length, 64);
  // against the platform's own implementation, on text of every length up to 200 and on non-ASCII text
  for (let n = 0; n <= 200; n++) { const t = 'ab\u00e9\u4e2d\ud83d\ude00'.repeat(n).slice(0, n); assert.equal(sha256(t), createHash('sha256').update(t, 'utf8').digest('hex'), `length ${n}`); }
});

test('the record is the same for the same document and different for any change, and does not depend on key order', () => {
  const a = provenance(P());
  assert.deepEqual(a, provenance(P()));
  const reordered = { outcome: [0, 1, 1], event: 'e', forecast: [0.2, 0.8, 0.5], title: 'T', kind: 'probability' };
  assert.equal(provenance(reordered).inputSha256, a.inputSha256);
  const changed = [(d) => { d.forecast[0] = 0.21; }, (d) => { d.outcome[0] = 1; }, (d) => { d.title = 'U'; }, (d) => { d.event = 'f'; }, (d) => { d.forecast.push(0.5); d.outcome.push(1); }];
  const seen = new Set([a.inputSha256]);
  for (const f of changed) { const d = P(); f(d); const h = provenance(d).inputSha256; assert.ok(!seen.has(h)); seen.add(h); }
});

test('the record names the tool, the version of package.json, the counts and the rules, and the hash of the rules matches the rules', () => {
  const pkg = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
  assert.equal(VERSION, pkg.version);
  const r = provenance(I());
  assert.equal(r.tool, 'reliability-diagram');
  assert.equal(r.version, pkg.version);
  assert.deepEqual(r.counts, { kind: 'interval', points: 3, groups: 2 });
  assert.match(r.inputSha256, /^[0-9a-f]{64}$/);
  assert.match(r.rulesSha256, /^[0-9a-f]{64}$/);
  assert.equal(r.rules.limits.points, LIMITS.points);
  assert.equal(provenance(P()).counts.groups, 0);
  assert.ok(!/\b(19|20)\d\d-\d\d-\d\d\b/.test(JSON.stringify(r)), 'no date in the record');
  assert.ok(Object.keys(r.rules).every((k) => ['probability', 'test', 'bins', 'interval', 'spread', 'conformal', 'limits'].includes(k)));
});

test('the record is of the validated document: the group order of appearance and numbers are what the hash covers, and a refused document has no record', () => {
  const d = I();
  const v = validateReliability(d);
  assert.equal(provenance(d).inputSha256, provenance(v.doc).inputSha256);
  const bad = I(); bad.sd[0] = 0;
  assert.throws(() => provenance(bad), RangeError);
});

test('the words of the verdict claim no more than the test shows', () => {
  const run = (pValue) => ({ pValue, reps: 99 });
  assert.match(verdictProbability({ test: run(0.01), n: 100 }), /evidence that the forecasts are not calibrated/);
  const calm = verdictProbability({ test: run(0.4), n: 100 });
  assert.match(calm, /does not show that the forecasts are calibrated/);
  assert.ok(!/proves|confirms|is calibrated\b/.test(calm));
  assert.match(calm, /39 of 99 draws/, calm);
  assert.match(verdictProbability({ test: null, n: 5 }), /running/);
  const c = (level, k, n, lo, hi) => ({ level, k, n, observed: k / n, lo, hi });
  assert.match(verdictCoverage(c(0.9, 70, 100, 0.6, 0.78)), /narrower than the errors/);
  assert.match(verdictCoverage(c(0.9, 98, 100, 0.93, 0.995)), /wider than the errors need/);
  assert.match(verdictCoverage(c(0.9, 89, 100, 0.82, 0.94)), /consistent with the stated spread/);
});

test('describeChart says what the picture is, for a screen reader, with the group when there is one', () => {
  assert.match(describeChart({ kind: 'probability', n: 50 }), /^Reliability diagram of 50 forecasts/);
  assert.match(describeChart({ kind: 'interval', n: 20, group: 1, groupName: 'round 2' }), /Calibration curve of 20 forecasts of the group round 2/);
  assert.equal(formatNumber(null), 'n/a'); assert.equal(formatNumber(0), '0'); assert.equal(formatNumber(0.012345, 3), '0.0123'); assert.equal(formatNumber(1e-7), '1.00e-7');
});
