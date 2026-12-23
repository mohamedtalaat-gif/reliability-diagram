/*
 * Runs the tests and checks that every test written was run and passed.
 *
 * `node --test` is happy with a test that never registers, for instance one placed inside a condition that is false or
 * after an early return. So this counts the test( and it( calls in the test files and compares that with the number the
 * runner reports as run and as passed. Any difference, any skipped or todo test, any failure, fails the check.
 *
 *   node scripts/check-test-count.mjs [folder] [--min N]    folder defaults to ./test
 *
 * --min N is a floor: fewer than N tests is a failure, so a test cannot disappear unnoticed. I raise it when I add tests,
 * and I do not lower it without saying why in the commit message.
 */
import { spawnSync } from 'node:child_process';
import { readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

/** Number of test( and it( calls that start a line, with or without .only, .skip or .todo. Commented-out lines do not count. */
export function countDeclared(source) {
  return (source.match(/^[ \t]*(?:test|it)(?:\.(?:only|skip|todo))?\(/gm) || []).length;
}

export function listTestFiles(dir) {
  return readdirSync(dir).filter((f) => f.endsWith('.test.js') || f.endsWith('.test.mjs')).sort().map((f) => join(dir, f));
}

/** Run the files with the TAP reporter and return the counts the runner prints at the end. */
export function runTests(files) {
  const env = { ...process.env };
  delete env.NODE_TEST_CONTEXT; // when this runs inside a test, the child must not think it is one of its workers
  const res = spawnSync(process.execPath, ['--test', '--test-reporter=tap', ...files], { encoding: 'utf8', env });
  const out = `${res.stdout}\n${res.stderr}`;
  const n = (name) => Number((out.match(new RegExp(`^# ${name} (\\d+)`, 'm')) || [])[1]);
  return { out, status: res.status, tests: n('tests'), pass: n('pass'), fail: n('fail'), skipped: n('skipped'), todo: n('todo'), cancelled: n('cancelled') };
}

export function check(dir, min = 0) {
  const files = listTestFiles(dir);
  if (!files.length) return { ok: false, messages: [`no test files in ${dir}`], out: '' };
  const declared = files.reduce((s, f) => s + countDeclared(readFileSync(f, 'utf8')), 0);
  const run = runTests(files);
  const messages = [];
  if ([run.tests, run.pass, run.fail, run.skipped, run.todo, run.cancelled].some(Number.isNaN)) messages.push('the runner did not print its summary');
  else {
    if (run.tests !== declared) messages.push(`declared ${declared} tests, the runner ran ${run.tests}`);
    if (run.pass !== run.tests) messages.push(`${run.tests} ran, ${run.pass} passed`);
    if (run.fail || run.cancelled) messages.push(`${run.fail} failed, ${run.cancelled} cancelled`);
    if (run.skipped || run.todo) messages.push(`${run.skipped} skipped and ${run.todo} todo tests are not allowed`);
  }
  if (declared < min) messages.push(`only ${declared} tests are declared, the floor is ${min}`);
  if (run.status !== 0 && !messages.length) messages.push(`the runner exited with status ${run.status}`);
  return { ok: messages.length === 0, messages, declared, run, out: run.out };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const at = args.indexOf('--min');
  const min = at >= 0 ? Number(args[at + 1]) : 0;
  const dir = resolve(args.find((a, i) => !a.startsWith('--') && i !== at + 1) || 'test');
  const r = check(dir, min);
  if (!r.ok) process.stdout.write(`${r.out}\n`);
  console.log(r.ok ? `ok: ${r.declared} tests declared, ${r.run.tests} run, ${r.run.pass} passed` : `FAILED: ${r.messages.join('; ')}`);
  process.exit(r.ok ? 0 : 1);
}
