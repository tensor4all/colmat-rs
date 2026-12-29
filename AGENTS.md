# AGENTS.md

Guidance for agents working in this repository.

This is a temporary tensor4all fork of
[faer](https://codeberg.org/sarah-quinones/faer).

Before acting, read the shared tensor4all agent rules by running:

```sh
gh api repos/tensor4all/tensor4all-agent-rules/contents/rules/index.md -H 'Accept: application/vnd.github.raw'
```

If the command fails, stop and say so. Use the sibling checkout
`../tensor4all-agent-rules/rules/index.md` only for work without network
access. Load only the rule files the task needs.

Verification and adoption of a change: [docs/adoption-protocol.md](docs/adoption-protocol.md) — the
blast-radius acceptance grid, the measure-once rule and the exact commands.

Adding a linear-algebra routine: [docs/new-routine-checklist.md](docs/new-routine-checklist.md) — the
test layers a new decomposition or solver needs, how a LAPACK validation family is registered, and the
commands that prove it.

Reproducibility: [docs/reproducibility.md](docs/reproducibility.md) — bitwise identical results are
promised at a fixed thread count only, and it says what the cost model does when the count is free.

Coverage: [docs/coverage.md](docs/coverage.md) — the workspace coverage job, the measured floor, how
to reproduce it locally, and what it deliberately does not measure.

Before performance work: [PERFORMANCE_TIPS.md](PERFORMANCE_TIPS.md) — the lessons that carry
over between changes (strided rows, leading-dimension aliasing, the caller-held worker group, dqds).

The optimisation workflow is the skill [skills/faer-optimization/SKILL.md](skills/faer-optimization/SKILL.md)
(the one copy; `.claude/skills`, `.codex/skills`, `.opencode/skills`, `.pi/skills` and `.dsh/skills`
link to it): breakdown first, hypothesis probes, one change per commit, the campaign arm, the
provenance rule for proprietary yardsticks.

Read [the fork's review rules](docs/review-rules.md) before opening an issue,
preparing a change, or reviewing a PR. They define the faer-specific naming,
file-layout and test-placement overrides to the shared rules.


## Repository-specific rules

* This fork is an AI-driven experiment bench. Experiments are allowed to be
  disruptive. API compatibility with upstream faer is not promised.
* `PATCHSET.md` is the experiment ledger. Record what each experiment does, its
  status, and the tensor4all issue it serves. Keep it current in the same change
  that adds or drops an experiment.
* One name end to end: package `colmat` / `colmat-traits` and `[lib] name =
  `colmat` / `colmat_traits`, so downstream writes `use colmat::...` with no
  `package` alias. Renamed from `t4a-faer` 0.33.0 (whose library was `faer`);
  do not reintroduce an alias or a shim crate. `faer-macros` keeps its name
  (published under upstream's crates.io name) and `faer-ffi` keeps its name
  (the C API crate mirrors upstream's).
* Keep the rename mechanical so upstream rebases stay cheap: run this over the
  incoming upstream tree before resolving a sync, and take its diff as the
  rename hunks. Every other rename hunk is text. Python, not `sed`: macOS's
  default `sed` has no `\b`, and the command would silently rename nothing.

  ```sh
  python3 - <<'PY'
  import pathlib, re
  roots = ('faer/src', 'faer/tests', 'faer/examples', 'faer-ffi/src',
           'faer-ffi/tests', 'faer-no-std-test/src')
  for root in roots:
      for path in pathlib.Path(root).rglob('*.rs'):
          text = path.read_text(encoding='utf-8')
          # `.faer()` / `.faer::<T>()` is faer-ffi's own helper method on its C
          # wrapper types and keeps its name; `..faer::` is a struct update.
          new = re.sub(r'\.\.faer::', '..colmat::', text)
          new = re.sub(r'(?<!\.)\bfaer::', 'colmat::', new)
          new = re.sub(r'\bfaer_traits::', 'colmat_traits::', new)
          if new != text:
              path.write_text(new, encoding='utf-8')
  PY
  ```

  Three lines name the crates without `::` and are renamed by hand, and the
  regenerated C header follows them: `pub extern crate faer_traits as traits;` and
  `extern crate self as faer;` (`faer/src/lib.rs`), `use crate as faer;` in a test
  module (`faer/src/linalg/qr/mod.rs`), then `FAER_FFI=1 cargo +nightly build -p
  faer-ffi` for `faer-ffi/faer.h`, whose doc comments carry the crate name.
* `faer-ffi` is in the workspace and builds the C API (cbindgen build); its parallel boundary is
  a caller-owned team handle, never a `Par` by value (tensor4all/faer#98).
* Each crate directory keeps a `LICENSE` copy so the published archive ships
  the MIT text (`license-file` plus `license` makes Cargo warn).
* Do not carry unrelated formatting churn or dependency bumps. Every extra diff
  is a rebase cost against upstream.
* Upstream remote is Codeberg (`git remote add upstream
  https://codeberg.org/sarah-quinones/faer.git`). The GitHub parent
  `sarah-quinones/faer-rs` is a mirror; do not treat it as the source of truth.
* **Direction of an upstream change is a fact to verify, not to infer.** Content
  that is byte-identical to upstream is upstream's work unless its commit message
  says otherwise; read the messages before writing who wrote what. A tree-hash
  comparison proves a merge changed nothing, not who authored the code.
* Upstream updates arrive as a merge commit from `upstream/main` (fetch with
  `git fetch upstream +refs/heads/main:refs/remotes/upstream/main`), landing on a
  branch that already contains the fork's own work, and the sync records the new
  base revision in the `Upstream base` row of `PATCHSET.md`. If the imported work
  was already cherry-picked here, the sync is ancestry-only: say so and show the
  tree hashes match, rather than presenting the imported fixes as the fork's.
* An imported upstream fix is upstream-to-fork. Its commit message names the
  upstream commit SHAs or Codeberg PR numbers **and the original authors**, and
  carries the upstream tests: `Taken from upstream faer (Codeberg #NNN): <shas>,
  by <authors>`. Never describe such a fix as the fork's own work; feeding a fork
  change back upstream stays under the deferred-feedback rule below.
* Every experiment carries one focused test. Run it locally; the fork CI gate is
  a build, not the full upstream suite (faer's test dependencies are heavy).
  The inherited upstream workflows still run their own heavier jobs.
* Before closing a correctness audit or reviewing a bug fix in inherited code,
  apply the [upstream defect checklist](docs/review-rules.md#upstream-defect-checklist).
  Record confirmed release defects in [upstream-reports](upstream-reports/README.md).
* External upstream feedback is **deferred at this stage**: do not prepare or open an
  upstream issue or PR and do not write to an upstream tracker, even for a defect
  that is clearly upstream's. Measure it, record it in `docs/worklogs/` with the
  upstream revision that was measured, and leave the decision to the maintainer.
  The local records above do not authorize external feedback.

## Working Memory In Parallel Code

The allocation rule (tensor4all/faer#111) forbids heap allocation **per call**. A steady-state call
allocates nothing, and `faer/tests/no_step_alloc.rs` guards this. The rule does not require that
every byte come from the caller's scratch.

Per-thread working memory is allowed and is often the faster choice: a buffer that the owning
thread allocates once, first-touches itself (so it stays in its L2/L3 and on its NUMA node), and
reuses across calls, for example a per-thread reusable pool.

Decide buffer by buffer what is private to a thread and what is shared. Shared buffers include a
packed panel that every task reads, together with its ready flags. Compare each buffer with
OpenBLAS's level-3 threading (`driver/level3/level3_thread.c`, `driver/others/memory.c`
`blas_memory_alloc`), then measure on a 64-core host (1-64 threads, CCX/CCD/NUMA-aligned CPU sets)
before choosing.

## Work Logs And Review Intent

Follow the shared [Work Logs And Design
Records](https://github.com/tensor4all/tensor4all-agent-rules/blob/main/rules/common/repository.md#work-logs-and-design-records)
policy and the [local format](docs/worklogs/README.md). Keep a record for a
nontrivial multi-phase change, a non-obvious design choice, or a performance
experiment; small fixes and AI assistance alone do not require one. One file per
change theme under `docs/worklogs/`, linked from its PR, and read the linked
record when reviewing the decisions it explains.

Every performance experiment in this fork needs one, because the fork's whole
purpose is to be a measurable delta against upstream. `PATCHSET.md` says what the
fork carries today; the record says why — the isolation, the candidates that were
tried and dropped *with the measurement that dropped them*, and what the result
establishes. It is how the difference from upstream and the course of an
optimisation stay followable by someone who was not in the session, and how a
dead end that cost a day is not tried twice.

Keep complete performance results in the linked evidence (the campaigns'
published pages) rather than copying them into the record, and say plainly when a
number is a scan rather than a paired comparison, or when something is a
hypothesis rather than a measurement. A lead nobody has measured yet goes under
"what remains unverified" in the record of the experiment that uncovered it — the
ledger lists what the fork *carries*, not what it suspects.
