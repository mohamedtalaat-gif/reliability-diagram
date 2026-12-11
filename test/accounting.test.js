import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { countDeclared, check } from '../scripts/check-test-count.mjs';

const HEAD = "import test from 'node:test';\nimport assert from 'node:assert/strict';\n";
function folder(files) {
  const dir = mkdtempSync(join(tmpdir(), 'rd-accounting-'));
  for (const [name, body] of Object.entries(files)) writeFileSync(join(dir, name), HEAD + body);
  return dir;
}

test('countDeclared counts test( and it( at the start of a line and ignores comments and calls inside strings', () => {
  const src = [
    "test('a', () => {});", "  it('b', () => {});", "test.skip('c', () => {});", "test.only('d', () => {});",
    "// test('commented out', () => {});", "const s = \"test('in a string')\";", "mytest('not one', () => {});",
  ].join('\n');
  assert.equal(countDeclared(src), 4);
  assert.equal(countDeclared(''), 0);
});

test('a folder where every test registers and passes is accepted', () => {
  const dir = folder({ 'a.test.js': "test('one', () => assert.equal(1, 1));\ntest('two', () => assert.equal(2, 2));" });
  try {
    const r = check(dir);
    assert.equal(r.ok, true, r.messages.join('; '));
    assert.equal(r.declared, 2);
    assert.equal(r.run.tests, 2);
  } finally { rmSync(dir, { recursive: true }); }
});

test('a test that is written but never registers fails the check, although the runner itself reports success', () => {
  const dir = folder({ 'a.test.js': "test('one', () => assert.equal(1, 1));\nif (process.env.NEVER_SET_FOR_THIS_TEST) {\n  test('two', () => assert.equal(2, 2));\n}\n" });
  try {
    const r = check(dir);
    assert.equal(r.run.status, 0, 'the runner is content');
    assert.equal(r.ok, false);
    assert.match(r.messages.join(';'), /declared 2 tests, the runner ran 1/);
  } finally { rmSync(dir, { recursive: true }); }
});

test('a failing, a skipped and a todo test each fail the check', () => {
  const failing = folder({ 'a.test.js': "test('bad', () => assert.equal(1, 2));" });
  const skipped = folder({ 'a.test.js': "test('one', () => {});\ntest.skip('two', () => {});" });
  const todo = folder({ 'a.test.js': "test('one', () => {});\ntest.todo('two');" });
  try {
    assert.match(check(failing).messages.join(';'), /failed/);
    assert.match(check(skipped).messages.join(';'), /skipped/);
    assert.equal(check(todo).ok, false);
  } finally { for (const d of [failing, skipped, todo]) rmSync(d, { recursive: true }); }
});

test('a folder with no test files is refused', () => {
  const dir = folder({ 'notes.txt': 'x' });
  try { assert.equal(check(dir).ok, false); } finally { rmSync(dir, { recursive: true }); }
});

test('fewer tests than the floor fails the check, so a test cannot vanish unnoticed', () => {
  const dir = folder({ 'a.test.js': "test('one', () => {});\ntest('two', () => {});" });
  try {
    assert.equal(check(dir, 2).ok, true);
    const r = check(dir, 3);
    assert.equal(r.ok, false);
    assert.match(r.messages.join(';'), /only 2 tests are declared, the floor is 3/);
  } finally { rmSync(dir, { recursive: true }); }
});
