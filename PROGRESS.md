# BloodTorch Progress — branch `complete-v1`

Updated: 2026-12-29. This file records the exact current state and handoff steps.

## Toolchain and reference

- Blood: `blood 0.0.26 (#9278c48e, store vintage #33f2e756)`, matching `workspace.blood`
  (`toolchain: "0.0.26"`, compiler/vintage comment, skill snapshot v0.0.26).
- Reference: PyTorch 2.16.0+cpu, release 2026-12-17, revision
  `3136e671b6655d0fc6b0ac390914ce030fdb473c`. Fixture files record
  `"torch_version": "2.16.0+cpu"` and `"seed": 0`.
- Branch: `complete-v1` created from `master` at `afd0547` (prior work preserved). The
  fixture generator lives outside the repository (see CONTRIBUTING.md for regeneration
  details); legacy tooling copies were moved outside the repository. The oracle environment was
  removed from the workspace after generating fixtures.

## Current milestone

**M0 — Tooling** implemented in this session (completion checker, status summarizer, fixture
generator extension, ABI export list generator, benchmark harness, and tests). The checker is
expected to exit nonzero until later milestones satisfy all Section 0 criteria. Next milestone
is M1 (Tier 1 storage/dtypes/creation/elementwise/reductions). Rows promoted this session:
none (no inventory status changes).

## Completed this session

1. Created branch `complete-v1`; verified git history preserved (`84d3362`, `d34c064`,
   `4d576f7`, `6926119`, `5f5e168`, `afd0547`).
2. Moved all interpreter-based tools/tests/examples/frontends out of the repository;
   removed all interpreter source/tests/example/tool files and
   package metadata from the repository, and removed the oracle environments from the working
   folder.
3. Generated **112 golden fixtures** in `fixtures/v1/` plus `index.json` from the pinned oracle
   (`torch == 2.16.0+cpu`) using the external fixture generator (see CONTRIBUTING.md).
   Format v1 is JSON; every fixture records `format_version`, `torch_version`, `seed`,
   `description`, `op`, named inputs, expected outputs (dtype/shape/values), and optional
   expected error category. Fixture coverage: binary ops/comparisons/promotion/broadcast,
   20 unary ops + clamp, reductions (sum/mean/prod/argmax/argmin/all/any incl. dim/keepdim),
   views (reshape/transpose/permute/unsqueeze/squeeze/expand/slice/select/cat/stack/contiguous/
   clone), matmul/mm/bmm/dot, creation (zeros/ones/full/eye/arange/linspace/logspace), 13
   autograd forward+gradient expressions, and 4 error-category cases.
4. Added `packages/bloodtorch-fixtures` with Blood test runner
   (`fixture_tests.blood`) that decodes JSON fixtures and compares native Engine results with
   fixture tolerances (f64 rtol 1e-7/atol 1e-12; f32 1e-5/1e-5; bool/int exact; error category
   match). Added `Engine.stack` Blood-native API and Blood tests replacing removed frontend
   coverage (core dtype/device test, engine creation/grad-mode/random-like tests, RNG normal
   constructor test).
5. Added Blood-native inventory summary tool `tools/inventory/summarize.blood` (parses
   `compat/inventory.csv`, writes `compat/status_summary.md`, updates README/COMPATIBILITY
   status blocks). Regenerated summaries from CSV; no hand-edited counts.
6. Updated `compat/inventory.csv` honestly after frontend removal: Tier 1 differential-tested
   rows reference the golden-fixture test; Tier 1 unit-tested rows reference real Blood tests;
   symbols only implemented in the removed frontend were downgraded to `researched` with
   `legacy frontend removed; Blood-native implementation pending` notes (Tier 2 done = 0).
7. Rewrote documentation for the interpreter-free workflow: README, ARCHITECTURE, DECISIONS
   (ADR-012..015), COMPATIBILITY, CONTRIBUTING, CLAUDE.md, PROGRESS; removed obsolete benchmark
   report that referenced deleted harness; CHANGELOG retains historical notes.
8. Removed both virtual environments, build artifacts, `__pycache__` directories; fixed two
   `unused_local` lint warnings in `packages/bloodtorch-engine/linalg.blood`.

## Inventory counts (source: `blood run tools/inventory/summarize.blood`)

- Total rows: **1,979**; counted CPU public symbols: **1,813**; excluded: **166**
  (150 private/undocumented, 16 accelerator-only).
- Tier 1: 950 total — **99 done (10.4%)** (59 differential-tested, 40 unit-tested); 851
  researched.
- Tier 2: 452 total — **0 done**; 452 researched (legacy frontend removed).
- Tier 3: 411 total — **0 done**; 411 researched.
- Overall status counts: researched 1,714; unit-tested 40; differential-tested 59; designed 0;
  implemented 0; fully-validated 0; excluded 166. **Only implemented/unit-tested/
  differential-tested/fully-validated count as progress (done 99/1,813 = 5.5%); researched
  and designed are not progress.**

## Test and verification results (exact outputs, interpreter-free PATH)

Verification used `PATH=/tmp/nopy-bin` containing symlinks to non-interpreter executables only;
the interpreter command was absent (`command -v` returned none), confirming the Blood test
suite runs without an interpreter on PATH.

- `blood check` -> `ok: check` (exit 0).
- `blood test` -> `ok listed=0 picked=48 executed=3 passed=48 failed=0 skipped=0 refused=0
  cached=45` (exit 0). Includes the golden-fixture test over all 112 fixtures plus 47 existing/
  new Blood tests.
- `blood lint` -> exit 0; no errors or warnings; 154 `needless_clone` advice items remain
  (non-blocking backlog).
- `blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so` -> `ok: built
  bloodtorch.ffi -> build/libbloodtorch.so`; `nm -D build/libbloodtorch.so | grep -c ' bt_'` ->
  `114`.
- `blood run bloodtorch.app.main` -> prints:
  `BloodTorch native autograd: x = [1, 2, 3], (x*x).sum().backward()` and
  `x.grad = [2.0, 4.0, 6.0]`.
- Fixtures: 112 fixture files + `index.json` in `fixtures/v1/` (`ls fixtures/v1/*.json | wc -l`
  -> 113 including index); all reproduce in the fixture test (part of `blood test`, 0 failures).
- `blood run tools/inventory/summarize.blood` -> regenerated `compat/status_summary.md` and
  README/COMPATIBILITY blocks (exit 0).

## Failing tests

None.

## Known bugs, gaps, and limitations

- Tier 1 is only 99/950 done: missing advanced indexing, sorting/topk, full reductions
  (var/std/norm/logsumexp/cumsum/amin/amax), linalg basics beyond matmul (norm/det/inv/solve),
  logical/bitwise/isnan/isfinite ops, `prod(dim=...)`, and many edge-case/error tests.
- Tier 2 and Tier 3 are entirely researched; neural networks, optimizers/schedulers, losses,
  data, serialization, linalg/FFT/special/sparse/quantization/AMP/distributed/JIT/export/
  compile, profiling are not implemented in Blood yet.
- RNG currently uses independent xoshiro256**; PyTorch CPU random-stream matching required by
  the project decision is NOT implemented and has no fixtures yet. RNG rows remain unit-tested
  only for determinism/statistics.
- Dispatch routing is partial (creation/elementwise/reductions); views/copies, matmul, cast,
  RNG, extra reductions remain direct Engine methods. Dispatch argument records clone metadata.
- No tensor storage freeing/reuse; no thread pool/SIMD (perf phase pending after Tier 1);
  complex autograd not conjugate-correct; no higher-order/forward-mode autograd; no serialization.
- C ABI has 114 exports but no published header/full reference yet.
- `blood lint` advice backlog (154 needless_clone items); no warnings/errors.
- PyTorch-style RNG stream, performance benchmarks (Section 6) not started; no benchmark
  numbers claimed this session.

## M0 — Tooling completed (2026-12-29)

- `tools/check_completion.blood`: machine completion checker for the nine Section 0 criteria;
  writes `compat/completion_report.txt` and exits 0 only when all pass. `--skip-spawn` runs
  static inventory checks for tooling tests.
- `tools/gen_abi_exports.blood`: regenerates `compat/abi_exports.txt` from `@export("bt_...")`
  declarations; 114 exports matched against `nm -D` sorted with `LC_ALL=C`.
- `tools/inventory/summarize.blood`: existing Blood-native status summary tool, covered by
  `packages/bloodtorch-tools-tests`.
- Fixture generator extension (external at `~/bloodtorch-oracle/generate_fixtures`, version
  `1.1.0`): every fixture and `index.json` now records `generator_version`; all fixtures
  regenerated from PyTorch 2.16.0+cpu, checksums refreshed, fixture test asserts versions match.
- `packages/bloodtorch-bench`: native benchmark harness (`elementwise`, `reduction`, `matmul`,
  small MLP SGD training loop); external comparison writes `compat/benchmarks_2026-12-29.md`
  with hardware, versions, thread counts, raw medians, ratios, and source hash. Measured
  ratios currently exceed the 10x target (`performance_target_10x: **FAIL**`) — performance
  work is M9.
- `compat/example_expected.txt`: recorded expected output of `blood run bloodtorch.app.main`
  (checked by checker criterion 7).
- `packages/bloodtorch-tools-tests`: Blood tests for summarizer/ABI generator, checker
  `--skip-spawn` report, fixture checksum shell check, and benchmark harness. Blood test suite
  now picked 52 tests (verified in checker output saved in `compat/completion_report.txt`).
- ADR-016..019 recorded in DECISIONS.md; CONTRIBUTING/README/COMPATIBILITY updated for M0
  workflow.

### M0 verification — 2026-12-29-8e19c02

Full outputs saved in `compat/verification/2026-12-29-8e19c02/` (one file per command).
Commit verified: `8e19c02` (M0 implementation commit; evidence committed immediately after).

| Command | Output file | Exit | Key result |
|---|---|---|---|
| `blood check` | `01_blood_check.txt` | 0 | `ok: check` |
| `blood test` | `02_blood_test.txt` | 0 | picked 52, executed 7, passed 52, failed 0, skipped 0, refused 0, cached 45 |
| `blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so` | `03_blood_build.txt` | 0 | `ok: built bloodtorch.ffi -> build/libbloodtorch.so` |
| `nm -D build/libbloodtorch.so \| grep -c ' bt_'` | `04_nm_exports.txt` | 0 | 114 exports |
| `sh tools/check_fixtures.sh` | `05_fixtures_sha256.txt` | 0 | 113 checksum lines, 113 `: OK` |
| `blood lint` | `06_blood_lint.txt` | 0 | 154 advice lines; 0 errors |
| `blood run bloodtorch.bench.main` | `07_bench_harness.txt` | 0 | elementwise 2.961 ms, reduction 1.744 ms, matmul 17.339 ms, mlp 13.210 ms |
| `blood run tools/check_completion.blood` | `08_checker.txt` | 1 | OVERALL FAIL: criteria 1,3,8 FAIL (no fully-validated rows yet; benchmark 10x target FAIL); 2,4,5,6,7,9 PASS |
| `blood run tools/inventory/summarize.blood` | `09_blood_summarize.txt` | 0 | summary regenerated |
| `blood run tools/gen_abi_exports.blood` | `10_gen_abi_exports.txt` | 0 | `compat/abi_exports.txt` regenerated |

Checker output counts (from saved `08_checker.txt` / `compat/completion_report.txt`):
inventory rows 1979; non-excluded not fully-validated 1813; fully-validated 0; excluded rows
166 with 0 bad notes; Tier 1 total 950 (researched 851, unit-tested 40,
differential-tested 59, fully-validated 0); Tier 2 total 452 (researched 452); Tier 3 total
411 (researched 411). Benchmark report current-state check PASS; `performance_target_10x`
FAIL with reported ratios in `compat/benchmarks_2026-12-29.md`.

### Checker status at M0

`blood run tools/check_completion.blood` currently exits 1 (expected; library incomplete).
From `compat/completion_report.txt`: criteria 2,4,5,6,7,9 PASS; criteria 1 and 3 FAIL because
no counted symbol is `fully-validated` yet (inventory still has researched/unit/differential
rows); criterion 8 FAIL because `performance_target_10x: **FAIL**` in the current benchmark
report (existence and current-state checks PASS). Tier counts by status are in that report and
`compat/status_summary.md`.

### Next three tasks

1. Begin M1: extend the external fixture generator with the Section 4 edge-case matrix and
   add fixtures for Tier 1 creation/elementwise/reduction symbols in priority order; implement
   missing ops in Blood through dispatch + C ABI.
2. Route remaining implemented Tier 1 ops (views/copies, matmul, cast, RNG, argmax/argmin/
   all/any) through `bloodtorch.dispatch`, adding edge/error tests and test_ref updates.
3. Implement PyTorch CPU RNG stream matching with fixtures, then promote qualified Tier 1 rows
   to `fully-validated` and rerun the checker; continue Tier 1 indexing/sorting/linalg basics.

### Benchmark ratio changes after reproducible harness (2026-12-29)

Old report (`compat/benchmarks_2026-12-29_superseded.md`) used rounded medians from an external
comparison script; new ratios in `compat/benchmarks_2026-12-29.md` are computed by
`tools/bench/ratio.blood` from raw runs in `compat/bench_raw/2026-12-29-5a6f0b6.json`, with
both matched-thread (Blood 1 vs PyTorch 1) and library-default (Blood 1 vs PyTorch 4) rows.

Ratios changing by more than 20% versus the old report (old -> new final report):

- Matmul matched threads: old 2920.30x -> new 2182.86x (**-25.3%**).
- Matmul library defaults: old 2920.30x -> new 1973.71x (**-32.4%**).
- MLP training loop library defaults: old 20.56x -> new 14.67x (**-28.6%**).
- Below 20%: elementwise matched 528.42x -> 564.40x (+6.8%); elementwise default -> 561.94x
  (+6.3%); sum matched -> 481.60x (+1.5%); sum default -> 488.06x (+2.9%); MLP matched
  20.56x -> 18.46x (-10.2%).

Why: the old numbers came from single-run/rounded timings in the external script, whose PyTorch
MLP recreated weights each run, while the new reproducible harness records individual runs
(median of 5 raw values) with matching shapes/iterations, recorded warmup policy, and explicit
thread settings (PyTorch matched to BloodTorch's single thread and PyTorch's default 4 threads).
The ratio shifts reflect the measurement-method correction and run-to-run variance, not a
library optimization; the 10x target still fails.

## Evidence correction — 2026-12-29

- Evidence target commit: `5a6f0b6` (session start); evidence directory:
  `compat/verification/2026-12-29-5a6f0b6/`.
- Correction commits: `ce25bef` (repair empty summarizer/ABI evidence), `baad0db` (fresh
  evidence directory + superseded README), `0dc458e` (benchmark tools), `7682127` (raw JSON +
  ratio report), `4df5ae7` (superseded old report + ratio-change explanation), plus this docs
  commit.
- Checker reads no evidence directory by name; no checker path update was needed.
- Evidence files fixed/created: `compat/verification/2026-12-29-8e19c02/09_blood_summarize.txt`
  (`no stdout; exit=0`), `10_gen_abi_exports.txt` (`no stdout; exit=0`), and new
  `compat/verification/2026-12-29-5a6f0b6/01..13` outputs; old directory has `README.md`
  marking it superseded.
- Benchmark reproducibility: added `tools/bench/pytorch_bench.py` (sole deliberate PyTorch
  timing exception, documented in `NON_GOALS.md`), `tools/bench/ratio.blood`, raw JSON
  `compat/bench_raw/2026-12-29-5a6f0b6.json`, and regenerated
  `compat/benchmarks_2026-12-29.md` with matched-thread (1 vs 1) and default-thread (1 vs 4)
  rows; old report preserved as `compat/benchmarks_2026-12-29_superseded.md`.

Files changed since `5a6f0b6`:

```text
compat/benchmarks_2026-12-29.md
compat/benchmarks_2026-12-29_superseded.md
compat/bench_raw/2026-12-29-5a6f0b6.json
compat/verification/2026-12-29-5a6f0b6/01_blood_check.txt
compat/verification/2026-12-29-5a6f0b6/02_blood_test.txt
compat/verification/2026-12-29-5a6f0b6/03_blood_build.txt
compat/verification/2026-12-29-5a6f0b6/04_nm_exports.txt
compat/verification/2026-12-29-5a6f0b6/05_fixtures_sha256.txt
compat/verification/2026-12-29-5a6f0b6/06_blood_lint.txt
compat/verification/2026-12-29-5a6f0b6/07_bench_harness.txt
compat/verification/2026-12-29-5a6f0b6/08_checker.txt
compat/verification/2026-12-29-5a6f0b6/09_blood_summarize.txt
compat/verification/2026-12-29-5a6f0b6/10_gen_abi_exports.txt
compat/verification/2026-12-29-5a6f0b6/11_checker_post_evidence.txt
compat/verification/2026-12-29-5a6f0b6/12_pytorch_bench.txt
compat/verification/2026-12-29-5a6f0b6/13_ratio_bench.txt
compat/verification/2026-12-29-8e19c02/09_blood_summarize.txt
compat/verification/2026-12-29-8e19c02/10_gen_abi_exports.txt
compat/verification/2026-12-29-8e19c02/README.md
NON_GOALS.md
packages/bloodtorch-bench/main.blood
packages/bloodtorch-tools-tests/tools_tests.blood
PROGRESS.md
tools/bench/pytorch_bench.py
tools/bench/ratio.blood
tools/check_completion.blood
CONTRIBUTING.md
```

## History — dated records (2026-12-29)

### Initial stale-reference search output (recorded before edits, command:
`git grep -n -i -I 'python\|\.py\b' -- ':!CHANGELOG.md'`)

```text
LIMITATIONS.md:16:| No operator overloading | Native Blood API must use functions/methods (`e.add(a,b)`) | Python frontend provides operators; native API is explicit method-based |
NON_GOALS.md:28:8. **Python-only runtime computation** — Python modules (`nn`, `optim`, etc.) orchestrate native
NON_GOALS.md:29:   Blood ops; implementing tensor math in Python is a non-goal.
PROGRESS.md:19:**Step 1 — Remove all scripting-language tooling, establish golden fixtures, verify Python-free
PROGRESS.md:53:7. Rewrote documentation for the interpreter-free workflow: README, ARCHITECTURE, DECISIONS
PROGRESS.md:72:## Test and verification results (exact outputs, interpreter-free PATH)
ROADMAP.md:68:- [x] Python frontend `nn`: Module/Parameter/buffers/state_dict/parameters/modules/hooks-less
ROADMAP.md:71:- [x] Python `nn.functional`: linear, activations, softmax/log_softmax, MSE/L1/SmoothL1/CE/NLL/
ROADMAP.md:73:- [ ] Native Blood `nn` package (module system and layers in Blood, not only Python orchestration).
ROADMAP.md:80:- [x] Python `optim`: SGD (momentum/dampening/nesterov/weight_decay), Adam, AdamW, RMSprop,
ROADMAP.md:82:- [ ] Python schedulers: not yet implemented.
ROADMAP.md:86:  LBFGS two-loop recursion; ASGD and Rprop are oracle-matched in the Python frontend).
ROADMAP.md:121:- [x] Thin Python frontend + ctypes C ABI with status/error propagation.
ROADMAP.md:123:- [ ] Complete PyTorch-like Python package organization for all documented submodules
ROADMAP.md:126:- [ ] Python packaging (`pyproject.toml` install with bundled/loaded native library).
packages/bloodtorch-core/dtype.blood:104:/// PyTorch's default scalar dtype for Python-like scalars.
packages/bloodtorch-ffi/abi.blood:1:/// C ABI exported for the Python and other-language frontends. All tensor computation
```

### Second stale-reference search output (after edits, command:
`git grep -n -i -I 'python\|\.py\b' -- ':!CHANGELOG.md'`)

Allowed current matches: `CONTRIBUTING.md` generator note and the required plain non-goal
statement in `NON_GOALS.md`; all remaining lines are this dated History section recording the
pre-edit search output.

```text
CONTRIBUTING.md:25:The fixture generator lives outside this repository at `~/bloodtorch-oracle/`. It needs Python
NON_GOALS.md:28:8. **Python bindings and Python runtime computation are excluded from this repository.**
PROGRESS.md:122:`git grep -n -i -I 'python\|\.py\b' -- ':!CHANGELOG.md'`)
PROGRESS.md:125:LIMITATIONS.md:16:| No operator overloading | Native Blood API must use functions/methods (`e.add(a,b)`) | Python frontend provides operators; native API is explicit method-based |
PROGRESS.md:126:NON_GOALS.md:28:8. **Python-only runtime computation** — Python modules (`nn`, `optim`, etc.) orchestrate native
PROGRESS.md:127:NON_GOALS.md:29:   Blood ops; implementing tensor math in Python is a non-goal.
PROGRESS.md:128:PROGRESS.md:19:**Step 1 — Remove all scripting-language tooling, establish golden fixtures, verify Python-free
PROGRESS.md:131:ROADMAP.md:68:- [x] Python frontend `nn`: Module/Parameter/buffers/state_dict/parameters/modules/hooks-less
PROGRESS.md:132:ROADMAP.md:71:- [x] Python `nn.functional`: linear, activations, softmax/log_softmax, MSE/L1/SmoothL1/CE/NLL/
PROGRESS.md:133:ROADMAP.md:73:- [ ] Native Blood `nn` package (module system and layers in Blood, not only Python orchestration).
PROGRESS.md:134:ROADMAP.md:80:- [x] Python `optim`: SGD (momentum/dampening/nesterov/weight_decay), Adam, AdamW, RMSprop,
PROGRESS.md:135:ROADMAP.md:82:- [ ] Python schedulers: not yet implemented.
PROGRESS.md:136:ROADMAP.md:86:  LBFGS two-loop recursion; ASGD and Rprop are oracle-matched in the Python frontend).
PROGRESS.md:137:ROADMAP.md:121:- [x] Thin Python frontend + ctypes C ABI with status/error propagation.
PROGRESS.md:138:ROADMAP.md:123:- [ ] Complete PyTorch-like Python package organization for all documented submodules
PROGRESS.md:139:ROADMAP.md:126:- [ ] Python packaging (`pyproject.toml` install with bundled/loaded native library).
PROGRESS.md:140:packages/bloodtorch-core/dtype.blood:104:/// PyTorch's default scalar dtype for Python-like scalars.
PROGRESS.md:141:packages/bloodtorch-ffi/abi.blood:1:/// C ABI exported for the Python and other-language frontends. All tensor computation
```


### Auditable verification run — 2026-12-29

Saved full outputs under `compat/verification/2026-12-29/`, one file per command, executed on
this machine with `blood` on PATH. Exit codes and key numbers below are taken from those files.

| # | Command | Saved output | Exit | Key number/result |
|---|---|---|---|---|
| 1 | `blood --version` | `01_blood_version.txt` | 0 | `blood 0.0.26 (#9278c48e, store vintage #33f2e756)` |
| 2 | `blood check` | `02_blood_check.txt` | 0 | `ok: check` |
| 3 | `blood test` | `03_blood_test.txt` | 0 | picked 48, executed 3, passed 48, failed 0, skipped 0, refused 0, cached 45 |
| 4 | `blood lint` | `04_blood_lint.txt` | 0 | 154 advice lines; 0 errors/warnings |
| 5 | `blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so` | `05_blood_build.txt` | 0 | `ok: built bloodtorch.ffi -> build/libbloodtorch.so` |
| 6 | `nm -D build/libbloodtorch.so \| grep -c ' bt_'` | `06_nm_exports.txt` | 0 | 114 exports |
| 7 | `blood run bloodtorch.app.main` | `07_app_run.txt` | 0 | prints native autograd example; `x.grad = [2.0, 4.0, 6.0]` |
| 8 | `blood run tools/inventory/summarize.blood` | `08_inventory_summarize.txt` | 0 | empty stdout; summary regenerated |
| 9 | `sha256sum -c fixtures/checksums.sha256` | `09_sha256sum_check.txt` | 0 | 113 checksum lines, all `: OK` |
| 10 | `git grep -n -i -I 'python\|\.py\b' -- ':!CHANGELOG.md' ':!CONTRIBUTING.md'` | `10_git_grep.txt` | 0 | 36 lines: 1 required `NON_GOALS.md` plain non-goal statement; 35 lines inside this dated History section; none elsewhere |

Notes: the generator note in CONTRIBUTING.md is excluded from command 10 by request; the
`NON_GOALS.md` sentence is the plain exclusion statement required by this session's scope; the
remaining matches are the dated History records above.

### Inventory count cross-check — 2026-12-29

- Ran `blood run tools/inventory/summarize.blood` -> exit 0; stdout empty;
  `compat/status_summary.md` SHA-256 unchanged before/after:
  `4edb4ff4e422c216f56665a2503aa39514b67c34ca1021720bf5fb56d5c522eb`.
- Summary tool reconstructed counts: rows 1979; counted public 1813; excluded 166
  (private 150, accelerator-only 16); Tier 1 total 950 done 99 (unit 40, differential 59,
  researched 851); Tier 2 total 452 done 0 (researched 452); Tier 3 total 411 done 0
  (researched 411).
- Direct shell count (no interpreter):
  `awk -F',' 'NR>1 {...}' compat/inventory.csv` over the same public-counting rule
  (`kind != private`, `status != excluded`, `cpu_supported == true`) produced:
  `rows=1979`, `public=1813`, `excluded_status=166`, `private=150`, `accel=16`,
  `tier 1 total=950 done=99 researched=851 unit=40 diff=59`,
  `tier 2 total=452 done=0 researched=452`,
  `tier 3 total=411 done=0 researched=411`.
- Result: summary tool and direct count agree on every number (no differences).

## Branch head evidence — 2026-12-29

- Branch head evidence commit: `49d6456` (`49d64561f4d8cad998310ea05913809074b6da34`),
  pushed to `origin/complete-v1`.
- Documentation-exception removal commit: `c9ef655`; Python reference timer moved out of the
  repository in commit `fb7528f` to `~/bloodtorch-oracle/bench/pytorch_bench.py`
  (SHA-256 `ec7cc54901fe4b04699c24e8ba813cadabd15da92f9293d337ab58dc9f4e3b92`, unchanged).
- Fresh verification evidence: `compat/verification/2026-12-29-c9ef655/` contains
  `00_python_grep.txt`, `00_python_files_find.txt` (no `*.py` files in repository), and
  `01`–`13` outputs for all commands run on branch head `c9ef655`.
- Checker: `blood run tools/check_completion.blood` exits 1; expected failures remain criteria
  1 (1813 non-excluded symbols not fully-validated), 3 (1813 rows with disallowed status), and
  8 (10x performance target FAIL; report existence/current state PASS). All other criteria pass.

## Exact next three tasks

1. Complete Tier 1 fixture generation and Blood implementation in priority order: advanced
   indexing/gather/scatter/masked ops, sort/argsort/topk, remaining reductions, linalg basics,
   logical/bitwise/isnan/isfinite/clamp variants; route each through `bloodtorch.dispatch` and
   export through C ABI with fixture + edge/error tests.
2. Implement PyTorch CPU RNG stream compatibility (MT19937/uniform/normal/integer/permutation
   semantics as used by torch 2.16 CPU) with oracle-generated fixtures; replace xoshiro256**
   where matching is required and document any unmatchable operation in LIMITATIONS.md.
3. Promote validated Tier 1 symbols to `fully-validated` with 0-dim/empty/non-contiguous/
   broadcasting/promotion/error-path fixtures and finite-difference gradient checks; then begin
   Tier 2 Blood-native nn/optim/data/serialization implementation.
