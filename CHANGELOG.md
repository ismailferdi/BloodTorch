# Changelog

## 0.1.0 — 2026-12-29 (development vertical slice, pre-alpha)

### Added
- Blood workspace package (`package.blood`, toolchain pinned to Blood 0.0.26) with native core:
  - DType inventory and PyTorch-compatible type promotion; Device(CPU); BtError.
  - Raw little-endian encoding for integers, floats, f16/bf16, complex.
  - Shapes, strides, broadcasting, contiguity and dimension utilities.
  - Engine-owned storage arena and tensor metadata views.
  - Creation factories: tensor_f64/i64/bool, zeros/ones/empty/full, *_like, eye, arange,
    linspace, logspace.
  - Elementwise binary/unary/comparison ops, reductions (sum/mean/prod with dim/keepdim),
    views/copies (reshape, transpose/t, permute, squeeze/unsqueeze, expand, slice, select, cat,
    contiguous, clone), matmul/mm/bmm/dot, dtype casting.
  - Reverse-mode autograd with first-order VJPs for implemented differentiable ops, broadcast
    gradient reduction, leaf gradient accumulation, no_grad/detach, finite-difference tests.
  - Independent RNG: xoshiro256** + SplitMix64 seeding, uniform/normal/integer/permutation/
    bernoulli sampling and random tensor constructors.
- C ABI cdylib (`ffi/abi.blood`, `ffi/random.blood`, generated `ffi/ops.blood` via
  `tools/codegen/gen_ffi.py`) using `std.hot` Engine handles and status codes.
- Python frontend (`python/bloodtorch`) via ctypes: dtype objects/aliases, Tensor wrapper with
  views/indexing/operators/reductions/autograd, factory functions, grad-mode contexts, `nn`
  module system/layers/losses, `optim` (SGD, Adam, AdamW, RMSprop, Adagrad, Adadelta, Adamax,
  ASGD, Rprop), examples and 23 unit/integration tests.
- Differential test harness comparing 274 cases against PyTorch 2.16.0+cpu (0 failures).
- PyTorch 2.16.0 API/operator inventory extraction tool and JSON catalog
  (`tools/compatibility/extract_inventory.py`, `pytorch_2.16.0.json`).
- Project documentation: README, ARCHITECTURE, ROADMAP, PROGRESS, DECISIONS, COMPATIBILITY,
  CONTRIBUTING, CHANGELOG, CLAUDE.md.

### Known limitations
- Pre-alpha: incomplete PyTorch surface; no serialization/sparse/quantization/AMP/FFT/
  distributions/data/distributed/FX/export/compile/profiler; no in-place ops or per-tensor
  memory freeing; scalar kernels only; first-order autograd only. See `PROGRESS.md`.

## 0.2.0 — 2026-12-29 (M0–Gate 1 session)

### Added
- Blood workspace split (`workspace.blood`) into `bloodtorch.{core,tensor,autograd,dispatch,
  engine,ffi,app,probes}` packages with explicit acyclic dependencies.
- Compiled feature probes package; pinned oracle `.venv-oracle` (torch 2.16.0+cpu).
- Inventory generator `tools/inventory/generate_inventory.py` -> `compat/inventory.csv`
  (1,979 rows; 1,813 counted CPU symbols), docs inventory cross-check
  (`compat/pytorch_2.16_objects.inv`), status summarizer into README/COMPATIBILITY.
- Dispatch subsystem (`bloodtorch.dispatch`): `OpId`, `KernelKey` (op, dtype, device,
  autograd-mode), `KernelRegistry` specificity lookup, Engine dispatch entry and slot handlers;
  creation/elementwise/reductions routed end-to-end through dispatch with tests.
- Extended unary math ops (floor/ceil/round ties-to-even/trunc/sign/reciprocal/square/log1p/
  expm1/erf) and clamp, with VJPs and differential/finite checks.
- Extra reductions argmax/argmin/all/any (full + dim/keepdim).
- Per-storage version counters, saved-version checks in autograd (`SavedTensorModified`,
  FFI -23), and in-place ops (`copy_`, `fill_`, `zero_`, `add_`, `sub_`, `mul_`, `div_`,
  `pow_`) with view aliasing and leaf-grad guards; Python binding/methods/tests.
- Symbol-level differential harness `tests/compatibility/harness.py`; benchmark suite
  `tests/performance/bench_core.py` and measured report `compat/benchmarks_2026-12-29.md`.
- Documentation: ARCHITECTURE rewrite, LIMITATIONS.md, NON_GOALS.md, Gate 1 report in
  PROGRESS.md, ADR-010..015.

### Fixed
- Negative-dimension unsqueeze normalization; round-half-to-even semantics; AdamW parameter
  update bug; grad-mode context stack restore; `seed()` builtin shadowing; ParameterDict length.

### Known limitations
- Tier 1 partial (105/950 done; no fully-validated symbol yet); Tier 3 not started; Tier 2
  paused at Gate 1; scalar-only kernels and large performance gap vs PyTorch; advanced indexing,
  sorting, linalg basics (beyond matmul), and full reductions still missing.

## 0.3.0 — 2026-12-29 (complete-v1 Step 1: interpreter-free repository)

### Changed
- Branch `complete-v1` created from `master`; preserved history.
- Removed all scripting-language frontend, tests, examples, tools, package metadata, and oracle
  environments from the repository; moved legacy tooling copies to `~/bloodtorch-oracle/legacy/`.
- Added versioned JSON golden fixtures `fixtures/v1/` (112 fixtures + `index.json`) generated
  externally from PyTorch 2.16.0+cpu; added `packages/bloodtorch-fixtures` Blood test runner
  decoding fixtures and verifying native Engine results and error categories.
- Added Blood-native `Engine.stack`; added Blood tests for dtypes/device, creation/like
  factories, grad-mode toggle, random-like factories, and normal constructor.
- Added Blood-native inventory summary tool `tools/inventory/summarize.blood`; regenerated
  README/COMPATIBILITY status blocks and `compat/status_summary.md`.
- Updated `compat/inventory.csv`: Tier 1 differential rows reference fixture test, Tier 1 unit
  rows reference Blood tests, removed-frontend rows downgraded to researched; Tier 1 99/950,
  Tier 2 0/452, Tier 3 0/411 done.
- Rewrote README, ARCHITECTURE, DECISIONS (ADR-012..015), COMPATIBILITY, CONTRIBUTING,
  CLAUDE.md, PROGRESS.md for the Python-free workflow; removed obsolete benchmark report.

## 0.4.0 — 2026-12-29 (complete-v1 M0: milestone tooling)

### Added
- `tools/check_completion.blood` machine completion checker and `compat/completion_report.txt`.
- `tools/gen_abi_exports.blood` and generated `compat/abi_exports.txt` (114 exports).
- `packages/bloodtorch-bench` benchmark harness and external comparison report
  `compat/benchmarks_2026-12-29.md` with raw timings, ratios, environment, and source hash.
- `packages/bloodtorch-tools-tests` Blood tests covering summarizer, ABI export generator,
  checker report, fixture checksum shell check, and benchmark harness.
- `compat/example_expected.txt` recorded native example output.
- Fixture generator version field (`1.1.0`) regenerated across 112 fixtures; checksums updated.
- ADR-016..019 in DECISIONS.md; CONTRIBUTING milestone tooling workflow.
