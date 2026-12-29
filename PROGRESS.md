# BloodTorch Progress — GATE 1 session report (2026-12-29)

Toolchain: Blood **0.0.26** (`blood --version` output recorded exactly: `blood 0.0.26
(#9278c48e, store vintage #33f2e756)`), pinned in `workspace.blood`; Blood skill snapshot
**v0.0.26** (`share/skill/SKILL.md` and all references `language.md`, `errors.md`, `traps.md`,
`packages.md` re-read on 2026-12-29 before fixes). Oracle: `torch==2.16.0+cpu`, git
`3136e671b6655d0fc6b0ac390914ce030fdb473c`, release 2026-12-17, docs version 2.16, installed in
test-only `.venv-oracle/` (gitignored). Local commit `c0deb36` preserved; M0 committed as
`e1a8489`; M1–M3 + Gate 1 changes committed separately. Nothing pushed.

## Current milestone

**GATE 1 — Tier 1 comparison and design review (stopped for review before Tier 2).**
M0 complete; M1/M2/M3 partially complete as detailed below. Tier 2 (M4–M6) work is paused at
this gate; existing early Python-frontend `nn`/`optim` from `c0deb36` is preserved and reported
honestly in the inventory, not expanded in this session.

## Inventory snapshot (from compat/status_summary.md, 2026-12-29)

- Total rows: **1,979**; counted CPU public symbols: **1,813**; excluded: **166**
  (150 private/undocumented, 16 accelerator-only).
- By tier and status (counted symbols):

| Tier | Total | researched | designed | implemented | unit-tested | differential-tested | fully-validated | done (impl+) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 950 | 845 | 0 | 0 | 46 | 59 | 0 | 105 (11.1%) |
| 2 | 452 | 384 | 4 | 0 | 64 | 0 | 0 | 64 (14.2%) |
| 3 | 411 | 411 | 0 | 0 | 0 | 0 | 0 | 0 (0%) |

- Overall status counts: researched 1,640; unit-tested 110; differential-tested 59;
  designed 4; implemented 0; fully-validated 0; excluded 166. **Only
  implemented/unit-tested/differential-tested/fully-validated count as progress (done = 169/1,813 =
  9.3%); researched and designed are inventory state, not progress.** No symbol is
  fully-validated yet (edge-case, 0-dim/empty/non-contiguous/promotion/error-path matrices are
  still incomplete per symbol).
- Inventoried modules: torch, nn, nn.functional, optim, optim.lr_scheduler, utils.data,
  autograd, linalg, fft, special, sparse, quantization, distributed, jit, export (+ top-level
  torch.compile row). Docs cross-check: `compat/pytorch_2.16_objects.inv` (18,423 names).
- Every implemented+ row has a `test_ref` validated by the generator against a real test file
  and test name.

## Milestone status

### M0 — Foundation: COMPLETE
- Skill read, toolchain pinned/recorded, feature probes compiled and passing
  (`packages/bloodtorch-probes/feature_probes_tests.blood`, 7 tests: generics, traits/impls,
  move/mut/borrow, Result/Option/failures, inline/capturing/stored closures, structured
  concurrency `scope`/`fork`/`for_n_bounded`, atomics/mutex/shared, buffer views; FFI verified by
  cdylib build; `blood bench` CLI verified, no benchmark suite existed at M0 — added in M1–M3).
- Oracle installed in `.venv-oracle/`; inventory generator under `tools/inventory/`, outputs
  `compat/inventory.csv` + `compat/inventory_meta.json`; status summaries generated into README
  and COMPATIBILITY.
- Workspace split into packages `bloodtorch.{core,tensor,autograd,dispatch,engine,ffi,app,probes}`
  with acyclic explicit deps; commands updated (`blood build bloodtorch.ffi`,
  `blood run bloodtorch.app.main`).
- ARCHITECTURE.md, DECISIONS.md (ADR-010..015), LIMITATIONS.md, NON_GOALS.md,
  COMPATIBILITY.md, CONTRIBUTING.md, README.md, CHANGELOG.md maintained.
- Symbol-level differential harness: `tests/compatibility/harness.py` (`--symbol`, `--grad`,
  `--all`, `--list`).

### M1 — Storage, dtypes, creation, elementwise, reductions: PARTIAL
- Existing core (preserved): DType inventory + promotion table verified against oracle, Device
  CPU, Storage arena, raw little-endian encoding, shapes/strides/broadcasting, creation ops.
- **Dispatch subsystem landed:** `packages/bloodtorch-dispatch` (`OpId`, `AutogradMode`,
  `KernelKey { op, dtype: Option<DType>, device, grad: Option<AutogradMode> }`,
  `KernelRegistry` with specificity scoring). `Engine` owns a registry; `Engine.dispatch`
  resolves exact/wildcard matches and invokes slot handlers; tests verify exact dtype/grad
  overrides beat wildcards (`packages/bloodtorch-engine/dispatch_tests.blood`).
- **Routed end-to-end through dispatch:** creation (`tensor_f64/i64/bool`, `zeros`, `ones`,
  `full`, `empty`, `eye`, `arange`, `linspace`, `logspace`), elementwise binary/unary/comparison,
  reductions `sum_dim`/`mean_dim`/`prod`.
- **Added elementwise ops:** floor, ceil, round (ties-to-even matching PyTorch), trunc, sign,
  reciprocal, square, log1p, expm1, erf, clamp (composed maximum/minimum, differentiable), all
  with VJPs and differential/finite checks.
- **Added reductions (not yet routed through dispatch):** argmax, argmin, all, any (full and
  dim/keepdim); `prod(dim=...)` still missing.
- Not done in M1: full Tier 1 elementwise inventory (bitwise/logical, isnan/isinf/isfinite,
  logical ops, where, masked ops, floor_divide/remainder edge validation), full reduction
  inventory (amin/amax, var/std, norm, logsumexp, cumsum/cumprod, median/quantile), sorting.

### M2 — Views, indexing, broadcasting, linalg basics, RNG: PARTIAL
- Implemented/preserved and differentially tested: reshape, transpose/t, permute, unsqueeze
  (negative dims fixed this session), squeeze/squeeze_dim, expand, slice, select, cat, stack,
  contiguous, clone; broadcasting shapes/strides; matmul/mm/bmm/dot (1-D/2-D/batched); cast.
  Views/copies/linalg/RNG are **not yet routed through dispatch**.
- RNG implemented independently (xoshiro256** + SplitMix64 seed, uniform, Box-Muller normal,
  rejection integers, bernoulli, randperm, random tensor constructors); statistical and
  determinism tests pass; not bitstream-compatible with PyTorch (documented).
- Not done: advanced indexing (index_select/gather/scatter/masked_select/indexing with index
  tensors, boolean masks, __getitem__ advanced paths), sorting/topk/kthvalue, linalg basics
  (norm/det/inv/solve/lstsq/triangular), strided Python indexing beyond step support.

### M3 — Autograd for Tier 1 ops, gradient checks: PARTIAL
- First-order reverse-mode autograd with VJPs for all implemented differentiable ops including
  new unary ops, clamp, matmul (vector/2-D/batched), views/slice/select/cat, maximum/minimum
  ties, remainder; differential gradient tests vs oracle + central finite differences in f64.
- **Version counters + in-place ops landed:** `Engine.storage_versions`; in-place `copy_`,
  `fill_`, `zero_`, `add_`, `sub_`, `mul_`, `div_`, `pow_` writing through strides (views alias
  visible updates), bumping shared storage version; leaf-requires-grad in-place guard;
  `GraphNode.saved_versions` checked in backward -> `BtError.SavedTensorModified` (FFI -23).
  Python/Blood tests cover view aliasing and saved-tensor modification error.
- Not done: explicit seed gradient argument, retain/create_graph, higher-order/forward-mode
  (Tier 2 scope), custom Function/hooks/checkpointing, complex conjugate-aware autograd,
  in-place against saved non-leaf exact allow/deny matrix, index assignment.

## Test results (commands and actual outcomes, fix-up clean rebuild 2026-12-29)

Clean rebuild: removed `build/` and every `__pycache__/` directory; no `.so` remained outside
`.venv*`; then ran the commands below in order. Outputs are from this run, not copied from the
previous report.

- `rm -rf build && find . -type d -name __pycache__ -not -path './.venv*' -prune -exec rm -rf {} +`
  -> clean (no stale `.so` found outside `.venv*`).
- `blood check` -> `ok: check` (exit 0).
- `blood test` -> `ok listed=0 picked=42 executed=2 passed=42 failed=0 skipped=0 refused=0
  cached=40` (**42 passed**; same as previous 42).
- `blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so` -> `ok: built
  bloodtorch.ffi -> build/libbloodtorch.so`; fresh `build/libbloodtorch.so` 623,672 bytes;
  `nm -D build/libbloodtorch.so | grep -c ' T bt_'` -> **114** exports.
- `PYTHONPATH=python .venv-oracle/bin/python -m unittest discover -s tests/python` ->
  `Ran 43 tests in 2.430s` `OK` (**43 tests passed**; previous report had 42 — +1 because
  Section 2 replaced `TestOptim.test_other_optimizers_step` with two tests:
  `test_reference_matches_oracle` and `test_unimplemented_optimizers_raise`).
- `PYTHONPATH=python .venv-oracle/bin/python tests/compatibility/diff_core.py` ->
  `differential checks: 334, failures: 0` (same 334 as previous report).
- `PYTHONPATH=python .venv-oracle/bin/python tests/compatibility/harness.py --all` ->
  `harness: 60 symbols, 0 failures` (same 60 as previous report).
- `blood lint` (not run after clean rebuild this section; previous run had no errors and
  `needless_clone` advice items tracked as backlog).
- Benchmarks measured (full environment/table in `compat/benchmarks_2026-12-29.md`; Intel
  i5-8350U, 8 logical CPUs, torch 2.16.0+cpu, 4 torch threads, float32): elementwise mul
  n=200k bt 5.52 ms vs torch 0.02 ms; sum n=200k bt 3.37 ms vs 0.01 ms; matmul 128x128 bt
  34.78 ms vs 0.02 ms; MLP 16-32-4 batch 64 3 Adam steps bt 10.50 ms vs torch 1.88 ms. These
  are baseline measurements, not estimates; scalar kernels and ctypes overhead explain the gap.

## Failing tests

None.

## Broken, unverified, or blocked

- **Not implemented / unverified:** most of Tier 1 (845 researched symbols), all of Tier 3
  (411 researched), and most of Tier 2 (beyond inherited early Python nn/optim subset). No
  symbol has reached `fully-validated`; differential coverage is core-op focused, f16/bf16 and
  complex autograd have no differential gradient tests.
- **RNG compatibility:** independent generator; statistical tests only, no oracle bitstream
  comparison (explicit non-goal).
- **Known semantic gaps:** `prod(dim=...)` unsupported; Python indexing lacks advanced/boolean
  index tensors; complex autograd non-conjugate; `GELU` uses tanh approximation only; inherited
  optimizers NAdam/RAdam/SparseAdam inherit Adam step and LBFGS raises NotImplementedError
  (marked designed/implemented with notes); Python packaging via pyproject not installed;
  `Tensor.numpy()` copies.
- **Performance:** scalar loops + f64 accumulation/casting; dispatch clones metadata into
  argument records; no SIMD, BLAS optional path, or thread pool. Measured baseline is far
  slower than PyTorch.
- **Lint:** 107 `needless_clone` advice warnings (non-blocking; `blood lint --fix` did not
  apply them).
- **Blocked by gate:** Tier 2 work (M4–M6) intentionally not started/continued pending review
  before Tier 2.

## Blood limitations discovered (also in LIMITATIONS.md)

- Function-pointer fields cannot be embedded in `std.hot`-boxed Engine (`Portable + Storable`
  rejects closure/function-pointer elements) -> dispatch uses `u64` slot ids matched in
  `dispatch_invoke_slot`; backend extensions will add slots/branches.
- Stored function pointers cannot carry `fails` rows -> kernel handlers return
  `Result<Tensor, BtError>` values.
- Method dispatch/method declaration is namespace-bound; Engine methods must remain in
  `bloodtorch.engine`.
- No operator overloading, `use` imports, type aliases (without `where`), statics/globals, or
  destructors; `std.sync.Shared` is linear; workspace toolchain is root-only.
- `match` moves need explicit `move` for affine payloads; `??` not applicable to plain Result
  values from no-fails functions.
- Dispatch argument records currently clone Tensor metadata (ownership constraint), a
  correctness-first tradeoff.

## GATE 1 report — Tier 1 comparison and recommendation

**Progress:** Tier 1 has 105/950 counted symbols with done status (11.1%): 59 differential-tested
(core ops/creation/reductions/views/autograd) and 46 unit-tested (dtypes/API wrappers/RNG).
845 remain researched. The foundational design (Engine-owned storage arena, affine metadata
views, raw byte encoding, promotion table, dispatch registry, autograd graph with version
counters) is implemented in Blood with 42 Blood tests, 43 Python tests, 334 differential checks
and 60 harness symbols passing. The vertical slice, extended unary/activation/clamp ops,
arg/all/any reductions, in-place ops with autograd guards, and M0 infrastructure are working.

**What blocked Tier 1:** The remaining Tier 1 work is mostly breadth (operator inventory:
advanced indexing, sorting, more reductions/linalg basics, logical/bitwise, dtype-native
f16/bf16/f32 kernel parity) plus performance engineering (SIMD/threading/BLAS optional), not
architectural blockers. Blood's function-pointer limitations forced a slot-id dispatch design
rather than function-pointer tables, but the keying/registration design still isolates future
GPU backends from frontend code. The dispatch argument cloning and scalar-byte kernels are
known performance constraints.

**Should the design continue as is?** Yes, with these adjustments before/while continuing
Tier 1:
1. Route the remaining implemented subsystems (views/copies, matmul/linalg, RNG, cast, extra
   reductions) through dispatch so future device backends cover all Tier 1 ops.
2. Add the remaining Tier 1 operator families prioritized by PyTorch inventory frequency
   (advanced indexing, sorting/topk, missing reductions/linalg basics, logical/bitwise), with
   edge-case/0-dim/empty/non-contiguous/error tests so symbols can progress from
   differential-tested to fully-validated.
3. Add dtype-native kernels and the structured thread pool (`set_num_threads`), eliminate
   dispatch metadata cloning for hot paths, and re-run the benchmark suite; only then revisit
   performance claims.
No Tier boundary/public API/license change is requested at this gate.

## Session report (Section 10)

1. **Milestone and inventory counts:** Gate 1 reached after M0 complete and M1–M3 partial;
   Tier 1 105/950 done (59 differential-tested, 46 unit-tested); Tier 2 64/452 done (64
   unit-tested; 4 designed, 384 researched; inherited early frontend subset, paused at gate);
   Tier 3 0/411 done (411 researched); total counted 1,813, overall done 169 (9.3%), excluded
   166. Researched/designed rows are not counted as progress. Source:
   `python3 tools/inventory/summarize.py` (reads `compat/inventory.csv`).
2. **Test results:** commands above — `blood check` ok; 42 Blood tests pass; 43 Python tests
   pass; 334 differential checks 0 failures; 60 harness symbols 0 failures; cdylib builds (110
   exports); benchmarks measured and recorded.
3. **Broken/unverified/blocked:** no failing tests; remainder of Tier 1/Tier 3 unimplemented and
   researched; no fully-validated symbols yet; perf far behind PyTorch; lint advice backlog;
   Tier 2 paused at Gate 1.
4. **Blood limitations discovered:** see LIMITATIONS.md and above (Storable fn-pointer field
   restriction, no fails on stored fn pointers, namespace-bound methods, no operator
   overloading/type aliases/globals/destructors, linear Shared, workspace root-only toolchain,
   match-move semantics).
5. **Exact next three tasks:**
   1. Route views/copies, matmul/mm/bmm/dot, RNG, cast, argmax/argmin/all/any through
      `bloodtorch.dispatch` (add OpIds + slots + differential/dispatch tests).
   2. Implement the next Tier 1 operator tranche with oracle+edge-case tests: advanced indexing
      (index_select/gather/scatter/masked_select), sort/argsort/topk, missing reductions
      (amin/amax/var/std/norm/logsumexp/cumsum/all-dim variants), linalg basics (norm/det/inv/
      solve), logical/bitwise/isnan/isfinite; promote qualifying symbols to fully-validated.
   3. Build dtype-native f32/f16/bf16 scalar/SIMD kernels and the structured thread pool with
      `set_num_threads`, remove dispatch argument cloning on hot paths, fix lint backlog, and
      rerun measured benchmarks.
