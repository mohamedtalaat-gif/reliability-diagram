import test from 'node:test';
import assert from 'node:assert/strict';
import { LIMITS, parseCsv, reliabilityFromCsv, validateReliability, buildData, corp } from '../src/core.js';

test('parseCsv reads quotes, doubled quotes, commas and newlines inside quotes, CRLF, a byte-order mark and a missing final newline', () => {
  assert.deepEqual(parseCsv('a,b\n1,2\n'), [['a', 'b'], ['1', '2']]);
  assert.deepEqual(parseCsv('a,b\r\n1,2'), [['a', 'b'], ['1', '2']]);
  assert.deepEqual(parseCsv('﻿a,b\n1,2'), [['a', 'b'], ['1', '2']]);
  assert.deepEqual(parseCsv('a,b\n"x,y","he said ""hi"""\n'), [['a', 'b'], ['x,y', 'he said "hi"']]);
  assert.deepEqual(parseCsv('a,b\n"line\nbreak",2\n'), [['a', 'b'], ['line\nbreak', '2']]);
  assert.deepEqual(parseCsv('a,b\n1,\n'), [['a', 'b'], ['1', '']]);
  assert.deepEqual(parseCsv('a\n\n1\n'), [['a'], ['1']], 'empty lines are skipped');
});

test('parseCsv refuses what it cannot read without guessing', () => {
  assert.throws(() => parseCsv(''), /empty/);
  assert.throws(() => parseCsv('a,b\n"open,2\n'), /never closed/);
  assert.throws(() => parseCsv('a,b\n1,2,3\n'), /CSV line 2 has 3 fields, the header has 2/);
  assert.throws(() => parseCsv('a,b\n1\n'), /CSV line 2 has 1 fields/);
  assert.throws(() => parseCsv('a,b\n"x"y,2\n'), /text after the closing quote/);
  assert.throws(() => parseCsv(5), /as text/);
  assert.throws(() => parseCsv('x'.repeat(LIMITS.csvChars + 1)), /longer than/);
});

const PROB = 'p,y,round\n0.1,0,1\n0.9,1,1\n0.5,1,2\n0.4,0,2\n';
const INT = 'mu,s,obs,round\n0,1,0.2,r1\n1,0.5,1.7,r1\n2,1,1.1,r2\n3,2,2.5,r2\n';

test('a probability table becomes a document the validator accepts, with the group and the event', () => {
  const doc = reliabilityFromCsv(PROB, { kind: 'probability', forecast: 'p', outcome: 'y', group: 'round', groupLabel: 'round', event: 'penetration', title: 'Demo' });
  assert.deepEqual(doc.forecast, [0.1, 0.9, 0.5, 0.4]);
  assert.deepEqual(doc.outcome, [0, 1, 1, 0]);
  assert.deepEqual(doc.group, { values: ['1', '1', '2', '2'], label: 'round' });
  assert.equal(doc.event, 'penetration'); assert.equal(doc.title, 'Demo');
  const v = validateReliability(doc);
  assert.equal(v.ok, true, v.errors.join('; '));
  assert.equal(corp(buildData(v.doc)).n, 4);
});

test('an interval table becomes a document the validator accepts', () => {
  const doc = reliabilityFromCsv(INT, { kind: 'interval', mean: 'mu', sd: 's', observed: 'obs', group: 'round', unit: 'log10' });
  assert.deepEqual(doc.mean, [0, 1, 2, 3]);
  assert.deepEqual(doc.sd, [1, 0.5, 1, 2]);
  assert.equal(validateReliability(doc).ok, true);
});

test('the table is read as it stands: scientific notation, signs and spaces round a header, nothing else is accepted as a number', () => {
  const doc = reliabilityFromCsv(' p , y \n1e-1,0\n+0.5,1\n.25,1\n', { kind: 'probability', forecast: 'p', outcome: 'y' });
  assert.deepEqual(doc.forecast, [0.1, 0.5, 0.25]);
  for (const bad of ['0,5', '0.5%', 'NaN', 'Infinity', '0x10', '1_000', '--1', '', ' ', '1 2', 'nan', '0.5.1', '1e', '١٢']) {
    assert.throws(() => reliabilityFromCsv(`p,y\n${JSON.stringify(bad)},1\n0.5,0\n`.replace(/^p,y\n"(.*)",1/, (m, c) => `p,y\n"${c}",1`), { kind: 'probability', forecast: 'p', outcome: 'y' }), /is not a number/, JSON.stringify(bad));
  }
});

test('a missing column, a repeated column, a column that is not text and an unknown kind are refused with the name of the problem', () => {
  assert.throws(() => reliabilityFromCsv(PROB, { kind: 'probability', forecast: 'q', outcome: 'y' }), /no column "q"/);
  assert.throws(() => reliabilityFromCsv('p,p\n1,2\n', { kind: 'probability', forecast: 'p', outcome: 'p' }), /twice/);
  assert.throws(() => reliabilityFromCsv(PROB, { kind: 'probability', forecast: 3, outcome: 'y' }), /column name must be text/);
  assert.throws(() => reliabilityFromCsv(PROB, { kind: 'rating' }), /"kind" must be one of/);
  assert.throws(() => reliabilityFromCsv(PROB, null), /must be an object/);
  assert.throws(() => reliabilityFromCsv(PROB, { kind: 'probability', forecast: 'p', outcome: 'y', group: 'nope' }), /no column "nope"/);
});

test('an empty cell is not guessed at: neither a number nor a group may be empty, and the message names the line', () => {
  assert.throws(() => reliabilityFromCsv('p,y\n0.5,\n', { kind: 'probability', forecast: 'p', outcome: 'y' }), /CSV line 2: y "" is not a number/);
  assert.throws(() => reliabilityFromCsv('p,y,g\n0.5,1,\n', { kind: 'probability', forecast: 'p', outcome: 'y', group: 'g' }), /CSV line 2: the group is empty/);
});

test('values that read as numbers but are not valid forecasts are caught by the validator, which names the place in the list', () => {
  const doc = reliabilityFromCsv('p,y\n1.5,1\n0.5,2\n', { kind: 'probability', forecast: 'p', outcome: 'y' });
  const v = validateReliability(doc);
  assert.equal(v.ok, false);
  assert.ok(v.errors.some((e) => e.includes('forecast[0] is 1.5, outside 0 to 1')));
  assert.ok(v.errors.some((e) => e.includes('outcome[1] must be 0 or 1')));
});

test('a number cell may carry spaces round it, and the value is the number', () => {
  const doc = reliabilityFromCsv('p,y\n 0.25 ,1\n\t0.75,0\n', { kind: 'probability', forecast: 'p', outcome: 'y' });
  assert.deepEqual(doc.forecast, [0.25, 0.75]);
  assert.deepEqual(doc.outcome, [1, 0]);
});

test('a last line without a newline, with a quoted field, is kept', () => {
  assert.deepEqual(parseCsv('a,b\n1,"x"'), [['a', 'b'], ['1', 'x']]);
  assert.deepEqual(parseCsv('a,b\n1,2'), [['a', 'b'], ['1', '2']]);
});
