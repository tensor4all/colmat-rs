const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const report = require('./report-lapack-failure.cjs');
const title = 'Scheduled LAPACK numerical validation is failing';
function fixture({missing = false, issues = [], error} = {}) {
  const calls = [];
  const api = {};
  for (const method of ['getLabel', 'createLabel', 'create', 'update']) {
    api[method] = async args => {
      calls.push([method, args]);
      if (method === 'getLabel' && (missing || error)) throw {status: error || 404};
    };
  }
  api.listForRepo = async () => {};
  return {
    calls,
    args: {
      github: {rest: {issues: api}, paginate: async () => issues},
      context: {repo: {owner: 'example', repo: 'fork'}, runId: 7, sha: 'abc'},
      result: 'failure', server: 'https://github.com',
    },
  };
}
test('create one labeled issue on the first failure', async () => {
  const {calls, args} = fixture({missing: true});
  await report(args);
  assert.deepEqual(calls.map(c => c[0]), ['getLabel', 'createLabel', 'create']);
  assert.equal(calls[2][1].title, title);
  assert.match(calls[2][1].body, /actions\/runs\/7/);
});
test('update the matching issue; exclude pull requests and unrelated titles', async () => {
  const {calls, args} = fixture({issues: [
    {number: 1, title, pull_request: {}}, {number: 2, title: 'other'}, {number: 3, title},
  ]});
  await report(args);
  assert.equal(calls.at(-1)[0], 'update');
  assert.equal(calls.at(-1)[1].issue_number, 3);
});
test('cancellation reports and success stays quiet', async () => {
  const {calls, args} = fixture();
  await report({...args, result: 'success'});
  assert.equal(calls.length, 0);
  await report({...args, result: 'cancelled'});
  assert.equal(calls.at(-1)[0], 'create');
});
test('a new failure is named in the issue body', async () => {
  const {calls, args} = fixture({missing: true});
  await report({...args, unexpected: 'svd: linalg::svd::tests::lapack_svd_f64::lapack::new_case'});
  const body = calls.at(-1)[1].body;
  assert.match(body, /New failures/);
  assert.match(body, /lapack_svd_f64::lapack::new_case/);
  assert.doesNotMatch(body, /remove it from/);
});
test('a listed test that passes now is called out for removal', async () => {
  const {calls, args} = fixture({missing: true});
  await report({...args, stale: '#110 linalg::svd::tests::lapack_svd_f64::lapack::dchkbd_15_to_19'});
  const body = calls.at(-1)[1].body;
  assert.match(body, /remove it from/);
  assert.match(body, /#110/);
});
test('propagate permission/network failures', async () => {
  const {calls, args} = fixture({error: 403});
  await assert.rejects(report(args), error => error.status === 403);
  assert.equal(calls.length, 1);
});
test('a lane with its own title keeps its own issue', async () => {
  const lane = 'Weekly aarch64 LAPACK numerical validation is failing';
  const {calls, args} = fixture({issues: [{number: 3, title}]});
  await report({...args, title: lane});
  assert.deepEqual(calls.map(c => c[0]), ['getLabel', 'create']);
  assert.equal(calls[1][1].title, lane);
});

// A run off `main` decides nothing about `main`, so its body has to say where it came from
// (tensor4all/colmat-rs#384: a `workflow_dispatch` on a topic branch painted the daily issue red).
test('a run off main names its ref; a run on main does not', async () => {
  const off = fixture({missing: true});
  await report({...off.args, context: {...off.args.context, ref: 'refs/heads/fix/338-panel-group-aarch64'}});
  const body = off.calls.at(-1)[1].body;
  assert.match(body, /Ref: `refs\/heads\/fix\/338-panel-group-aarch64`/);
  assert.match(body, /does not decide the state of `main`/);
  const on = fixture({missing: true});
  await report({...on.args, context: {...on.args.context, ref: 'refs/heads/main'}});
  assert.doesNotMatch(on.calls.at(-1)[1].body, /Ref:/);
});

// The red of a lane whose failure is in a non-family `cargo test` step is named by that step's own
// log, which now rides the artifact; the names have to reach the issue body.
function artifact(files) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'lapack-artifact-'));
  for (const [name, contents] of Object.entries(files)) {
    const file = path.join(root, name);
    fs.mkdirSync(path.dirname(file), {recursive: true});
    fs.writeFileSync(file, contents);
  }
  return root;
}
const log = (...checks) => [
  'running 13 tests',
  ...checks.map(name => `test ${name} ... FAILED`),
  'test result: FAILED. 11 passed; 2 failed; 0 ignored',
].join('\n');

test('an empty family summary names the failing non-family checks from the artifact logs', async t => {
  const dir = artifact({
    'lapack-validation-aarch64-ubuntu-24.04-arm-7-1/lu-team-path.log': log(
      'linalg::lu::lapack::f32::panel_group_is_bit_identical_to_the_leader_alone',
      'linalg::f64::x',
    ),
    'lapack-validation-aarch64-macos-latest-7-1/lu-team-path.log': log(
      'linalg::lu::lapack::f32::panel_group_is_bit_identical_to_the_leader_alone',
    ),
    'lapack-validation-aarch64-ubuntu-24.04-arm-7-1/lu.log': 'test result: ok. 16 passed; 0 failed',
    'lapack-validation-aarch64-ubuntu-24.04-arm-7-1/summary.json': JSON.stringify({
      unexpected: [], stale: [],
    }),
  });
  t.after(() => fs.rmSync(dir, {recursive: true, force: true}));
  const {calls, args} = fixture({missing: true});
  await report({
    ...args, artifactLogsDir: dir,
    artifactLogs: 'target/lapack-validation/{qz-recursive,strict-triangle,lu-team-path}.log',
  });
  const body = calls.at(-1)[1].body;
  assert.match(body, /No LAPACK family failure is named for this run/);
  assert.doesNotMatch(body, /New failures/);
  assert.match(body, /Failing non-family checks \(read from the artifact logs\):/);
  assert.match(body, /linalg::lu::lapack::f32::panel_group_is_bit_identical_to_the_leader_alone/);
  assert.match(body, /linalg::f64::x/);
  // listed once, not once per host that ran it
  assert.equal(body.split('linalg::lu::lapack::f32::').length - 1, 1);
  assert.match(body, /target\/lapack-validation\/\{qz-recursive,strict-triangle,lu-team-path\}\.log/);
});

// A per-family log carries `test ... FAILED` lines as well; those names are the family scan's
// (from `summary.json`), and listing them again as non-family checks would mislabel them (#384).
test('a family log is not scanned for non-family names', async t => {
  const name = 'linalg::lu::f64::family_only_case';
  const dir = artifact({
    'lapack-validation-aarch64-ubuntu-24.04-arm-7-1/lu.log': log(name),
    'lapack-validation-aarch64-ubuntu-24.04-arm-7-1/qz-recursive.log': log('linalg::qz::real::non_family_case'),
    'lapack-validation-aarch64-ubuntu-24.04-arm-7-1/summary.json': JSON.stringify({
      unexpected: [{test: name, family: 'lu'}], stale: [],
    }),
  });
  t.after(() => fs.rmSync(dir, {recursive: true, force: true}));
  const {calls, args} = fixture({missing: true});
  await report({...args, artifactLogsDir: dir});
  const body = calls.at(-1)[1].body;
  assert.match(body, /New failures \(not listed in scripts\/lapack-known-failures\.json\):/);
  assert.match(body, new RegExp(`lu: ${name}`));
  assert.match(body, /Failing non-family checks \(read from the artifact logs\):/);
  assert.match(body, /linalg::qz::real::non_family_case/);
  // named once, by the family scan, and not again per host or per log
  assert.equal(body.split(name).length - 1, 1);
});

test('without the artifact the body still says where the names are', async () => {
  const {calls, args} = fixture({missing: true});
  await report({...args, artifactLogs: 'target/lapack-validation/lu-team-path.log'});
  const body = calls.at(-1)[1].body;
  assert.match(body, /No LAPACK family failure is named for this run/);
  assert.match(body, /non-family `cargo test` steps/);
  assert.match(body, /target\/lapack-validation\/lu-team-path\.log/);
  assert.match(body, /not part of `summary.json`/);
  assert.doesNotMatch(body, /Failing non-family checks/);
});

// The aarch64 lane is a matrix job, so `needs.<job>.outputs` keeps one host's value; the reporter
// reads the family failures of every host out of the artifacts it downloads instead.
test('the family failures of every host are read from the downloaded summaries', async t => {
  const dir = artifact({
    'lapack-validation-aarch64-ubuntu-24.04-arm-7-1/summary.json': JSON.stringify({
      unexpected: [{test: 'svd_bidiagonal_family::new_case', family: 'svd'}], stale: [],
    }),
    'lapack-validation-aarch64-macos-latest-7-1/summary.json': JSON.stringify({
      unexpected: [{test: 'lu::other_case', family: 'lu'}],
      stale: [{test: 'linalg::svd::tests::x', issue: 110}],
    }),
    'lapack-validation-aarch64-macos-latest-7-1/not-json/summary.json': 'not json',
  });
  t.after(() => fs.rmSync(dir, {recursive: true, force: true}));
  const {calls, args} = fixture({missing: true});
  await report({...args, artifactLogsDir: dir});
  const body = calls.at(-1)[1].body;
  assert.match(body, /New failures \(not listed in scripts\/lapack-known-failures\.json\):/);
  assert.match(body, /svd: svd_bidiagonal_family::new_case/);
  assert.match(body, /lu: lu::other_case/);
  assert.match(body, /remove it from/);
  assert.match(body, /#110 linalg::svd::tests::x/);
  assert.doesNotMatch(body, /No LAPACK family failure is named/);
});
