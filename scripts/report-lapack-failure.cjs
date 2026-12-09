// Called only by the scheduled/manual workflows; offline tests mock every API.
const fs = require('node:fs');
const path = require('node:path');

const MAIN_REF = 'refs/heads/main';
// Enough to name the failure, short enough for an issue body; the logs hold the rest.
const MAX_LISTED = 20;
// libtest's per-check line, e.g. `test linalg::lu::lapack::f32::foo ... FAILED`.
const FAILED_CHECK = /^test (\S+) \.\.\. FAILED$/;

// The non-family `cargo test` steps of the lanes and the logs they write (`target/lapack-validation/`).
// A family failure is `summary.json`'s to name; the per-family logs carry `test ... FAILED` lines too,
// so scanning them here would count a family failure twice (tensor4all/colmat-rs#384).
const NON_FAMILY_LOGS = ['qz-recursive.log', 'strict-triangle.log', 'lu-team-path.log'];

/** The non-family step logs under `dir`, recursively, sorted; an unreadable or absent `dir` yields nothing. */
function nonFamilyLogsUnder(dir) {
  return collect(dir, name => NON_FAMILY_LOGS.includes(name));
}

/** Every `summary.json` under `dir`, recursively, sorted. */
function summariesUnder(dir) {
  return collect(dir, name => name === 'summary.json');
}

function collect(dir, accept) {
  if (!dir) return [];
  const found = [];
  const walk = current => {
    let entries;
    try {
      entries = fs.readdirSync(current, {withFileTypes: true});
    } catch {
      return;
    }
    for (const entry of entries) {
      const full = path.join(current, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (entry.isFile() && accept(entry.name)) found.push(full);
    }
  };
  walk(dir);
  return found.sort();
}

function read(file) {
  try {
    return fs.readFileSync(file, 'utf8');
  } catch {
    return '';
  }
}

/**
 * The failing checks of the steps that are not LAPACK families (the aarch64 lane's QZ,
 * strict-triangle and LU team-path `cargo test` steps), read from the logs they now write to
 * `target/lapack-validation/`: libtest prints one `test <name> ... FAILED` line per failure.
 */
function nonFamilyChecks(dir) {
  const names = new Set();
  for (const file of nonFamilyLogsUnder(dir)) {
    for (const line of read(file).split('\n')) {
      const found = FAILED_CHECK.exec(line.trimEnd());
      if (found) names.add(found[1]);
    }
  }
  return [...names].sort().slice(0, MAX_LISTED);
}

/**
 * The family failures the runner itself recorded in the artifacts' `summary.json`, in the same
 * `family: test` form `scripts/summarize-lapack-failures.py` renders, so a lane that cannot pass
 * job outputs (a matrix: `needs.<job>.outputs` keeps one host's value) still names them.
 */
function summaryFailures(dir) {
  const unexpected = new Set();
  const stale = new Set();
  for (const file of summariesUnder(dir)) {
    let document;
    try {
      document = JSON.parse(read(file));
    } catch {
      continue;
    }
    for (const entry of document.unexpected || []) {
      if (entry && entry.test) {
        unexpected.add(entry.family ? `${entry.family}: ${entry.test}` : entry.test);
      }
    }
    for (const entry of document.stale || []) {
      if (entry && entry.test) {
        stale.add(entry.issue ? `#${entry.issue} ${entry.test}` : entry.test);
      }
    }
  }
  return {
    unexpected: [...unexpected].sort().slice(0, MAX_LISTED),
    stale: [...stale].sort().slice(0, MAX_LISTED),
  };
}

const linesOf = value => value.split('\n').map(line => line.trim()).filter(line => line);

/** What a red run says when its family summary names no failure, with and without the names. */
function unnamedPhrase(named, where) {
  const head = 'No LAPACK family failure is named for this run: `summary.json` lists no new and no ' +
    'stale family failure.';
  if (named) {
    return head + " The lane's non-family `cargo test` steps report the failing checks below, " +
      'read from the artifact logs' + where + '.';
  }
  return head + " The failure is therefore in one of the lane's non-family `cargo test` steps; " +
    "their output is in the run's artifact" + where + ' and in the job log, and is not part of ' +
    '`summary.json`.';
}

module.exports = async ({
  github, context, result, server, unexpected = '', stale = '',
  title = 'Scheduled LAPACK numerical validation is failing',
  // The ref the run came from: a run off `main` must say so, it decides nothing about `main`.
  ref = (context && context.ref) || '',
  // Where the non-family steps write their output, for the body to point at.
  artifactLogs = '',
  // A directory of downloaded `lapack-validation*` artifacts to read the names from.
  artifactLogsDir = '',
}) => {
  if (!['failure', 'cancelled'].includes(result)) return;
  const repo = context.repo;
  const label = 'scheduled-lapack-validation';
  try {
    await github.rest.issues.getLabel({...repo, name: label});
  } catch (error) {
    if (error.status !== 404) throw error;
    await github.rest.issues.createLabel({
      ...repo, name: label, color: 'B60205',
      description: 'Failures in the scheduled bounded LAPACK numerical validation',
    });
  }
  const issues = await github.paginate(github.rest.issues.listForRepo, {
    ...repo, state: 'open', labels: label, per_page: 100,
  });
  const issue = issues.find(item => !item.pull_request && item.title === title);
  const run = `${server}/${repo.owner}/${repo.repo}/actions/runs/${context.runId}`;
  const recorded = artifactLogsDir ? summaryFailures(artifactLogsDir) : {unexpected: [], stale: []};
  const newFailures = [...new Set([...linesOf(unexpected), ...recorded.unexpected])];
  const staleFailures = [...new Set([...linesOf(stale), ...recorded.stale])];
  const checks = artifactLogsDir ? nonFamilyChecks(artifactLogsDir) : [];
  const where = artifactLogs ? ` (\`${artifactLogs}\`)` : '';
  // A red run whose family summary names nothing must not read as "nothing failed": say where the
  // names are instead (tensor4all/colmat-rs#384).
  const unnamed = newFailures.length === 0 && staleFailures.length === 0;
  const body = [
    `Latest failed run: ${run}`,
    `Commit: ${context.sha}`,
    `Validation result: ${result}`,
    ref && ref !== MAIN_REF
      ? `Ref: \`${ref}\`, not \`${MAIN_REF}\`: this run does not decide the state of \`main\`.`
      : '',
    '',
    'See the lapack-validation artifact: environment, build timing, exact test selection, per-family logs and summary.json.',
    '',
    newFailures.length
      ? `New failures (not listed in scripts/lapack-known-failures.json):\n\n${newFailures.join('\n')}`
      : '',
    staleFailures.length
      ? `Listed as a known failure but passing now - remove it from scripts/lapack-known-failures.json:\n\n${staleFailures.join('\n')}`
      : '',
    unnamed ? unnamedPhrase(checks.length, where) : '',
    checks.length
      ? `Failing non-family checks (read from the artifact logs):\n\n${checks.join('\n')}`
      : '',
    '',
    'Known failures are listed with their issue in scripts/lapack-known-failures.json and do not fire this issue.',
    'Coverage, omissions and local reproduction: docs/lapack-validation.md.',
  ].filter(line => line !== undefined && line !== null && line !== '').join('\n');
  if (issue) {
    await github.rest.issues.update({...repo, issue_number: issue.number, body});
  } else {
    await github.rest.issues.create({...repo, title, body, labels: [label]});
  }
};
