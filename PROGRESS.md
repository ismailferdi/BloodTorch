# BloodTorch Progress

Updated: 2026-12-29. Toolchain: Blood 0.0.26 (`blood --version` #9278c48e, store vintage
#33f2e756); Blood skill snapshot v0.0.26 read from
`~/.blood/toolchains/v0.0.26/share/skill/SKILL.md` and `~/.claude/skills/blood/`.
Oracle: `torch==2.16.0+cpu`, git `3136e671b6655d0fc6b0ac390914ce030fdb473c`, release
2026-12-17, docs version 2.16, in test-only `.venv-oracle/`.

## Current milestone

**M0 — Foundation** (in progress this session; see below for completed items and tests).
M1–M3 to follow in this program; existing commit `c0deb36` is preserved on `master`.

## Completed (M0)

- Read Blood skill completely (SKILL.md, references, examples) and verified compiler 0.0.26.
- Recorded compiler/skill version in `workspace.blood` comment and this file.
- Compiled feature probes in `packages/bloodtorch-probes/feature_probes_tests.blood`:
  structs/enums/derives, generics with bounds, traits/impls, move/mut/borrow ownership, Result/
  Option/failures, inline/capturing/stored closures, structured concurrency (`scope`/`fork`/
  `for_n_bounded`), atomics/mutex/shared, owned-buffer views; `blood test` passes 7 probe tests.
  FFI verified by cdylib build (`blood build bloodtorch.ffi --emit cdylib`); benchmarks tool
  (`blood bench`) examined in CLI help but no benchmark suite yet (deferred to perf work).
- Oracle installed in `.venv-oracle/`; version recorded.
- Inventory generated: `tools/inventory/generate_inventory.py` -> `compat/inventory.csv` (1,979
  rows; 1,813 counted CPU public symbols; 166 excluded: 150 private/undocumented, 16
  accelerator-only). Docs cross-check via `compat/pytorch_2.16_objects.inv` (18,423 documented
  symbols, docs 2.16). Summary: `compat/status_summary.md`, `compat/inventory_meta.json`.
- Workspace split into `packages/bloodtorch-{core,tensor,autograd,engine,ffi,app,probes}` with
  explicit acyclic deps (ADR-010).
- Architecture, decisions, limitations, non-goals, contributing, compat docs updated:
  ARCHITECTURE.md, DECISIONS.md (ADR-010..012), LIMITATIONS.md, NON_GOALS.md, COMPATIBILITY.md,
  CONTRIBUTING.md, CHANGELOG.md, README.md (with generated status block).
- Hostile/differential test coverage extended: 299 differential checks (0 failures) and 40
  Python unit/integration tests pass; Blood workspace tests 36 pass (29 existing + 7 probes).

## In progress / remaining in this program (M1–M3 before GATE 1)

- M1: dispatch registry keyed by (op, dtype, device, autograd-mode) and route creation,
  elementwise, reductions end-to-end; storage/dtype/creation completeness; differential tests.
- M2: views/indexing/broadcasting/linalg basics/RNG routed and expanded (advanced indexing,
  sorting, extra reductions/linalg basics as feasible).
- M3: autograd for Tier 1 ops, version counters/in-place detection, gradient checks in f64.
- GATE 1 report comparing Tier 1 progress against inventory (added at end of session).

## Test results (commands)

- `blood check` -> ok.
- `blood test` -> 36 tests picked/passed (29 engine/core/random + 7 feature probes).
- `PYTHONPATH=python .venv-oracle/bin/python -m unittest discover -s tests/python` -> 40 tests
  passed.
- `PYTHONPATH=python .venv-oracle/bin/python tests/compatibility/diff_core.py` -> 299 checks,
  0 failures.
- `blood lint` -> no errors; 95 `needless_clone` advice items remain (backlog).
- `blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so` -> ok (91 exports).

## Failing tests

None at present.

## Known bugs / limitations / blocked items

- In-place mutation, version counters, allocator free/reuse, dispatch registry, thread pool,
  advanced indexing, sorting, extra reductions/linalg/FFT/special/sparse/quantization/distributed/
  serialization/JIT/export/compile are **not implemented yet** (see ROADMAP and inventory).
- Floating kernels compute in f64 then cast; f16/bf16 differential tests not added yet.
- Complex autograd not conjugate-correct; `item`/`tolist`/numpy complex extraction limited.
- Python frontend has partial `nn`/`optim` from prior commit (Tier 2/4 early work); not the focus
  of M0–M3 and marked honestly in inventory (`unit-tested`/partial notes, LBFGS `designed`,
  NAdam/RAdam/SparseAdam `implemented` with notes).
- Blood limitations captured in LIMITATIONS.md (no fails on stored fn pointers, method namespace
  binding, no operator overloading, linear Shared, etc.).
- `blood lint --fix` did not apply `needless_clone` advice; cleanup backlog.
- Python packaging not installed via pyproject; frontend loaded with `PYTHONPATH=python`.

## Exact next tasks

1. Land dispatch subsystem (`packages/bloodtorch-dispatch`: OpId/KernelKey/KernelRegistry) and
   route M1 creation/elementwise/reduction ops through `Engine.dispatch`; add unit + differential
   tests and register entries for CPU wildcard/exact dtype/autograd-mode keys.
2. Add version counters + basic in-place ops (`copy_`, `fill_`, `zero_`, `add_`, etc.) with
   PyTorch-compatible saved-tensor modification error behavior; add autograd tests.
3. Expand M1/M2 Tier 1 operator inventory: remaining elementwise unary/clamp/logical/bitwise,
   reductions (amin/amax/argmin/argmax/var/std/norm/all/any/logsumexp/cumsum), sort/topk,
   advanced indexing (index_select/gather/scatter/masked), linalg basics (norm/det/inv/solve),
   then run Gate 1 inventory comparison and stop for review.
