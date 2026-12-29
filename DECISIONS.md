# BloodTorch Architecture Decisions

Records decisions, alternatives considered, and consequences. Add new entries at the bottom.

## ADR-001 — Pin Blood 0.0.26 and skill snapshot (2026-12-29)
Blood is pre-alpha; syntax/std APIs verified against the installed compiler. Decision: pin
`toolchain: "0.0.26"` in `workspace.blood`; consult the matching skill snapshot under
`~/.blood/toolchains/v0.0.26/share/skill/`.

## ADR-002 — Reference target PyTorch 2.16.0 CPU (2026-12-29)
Target PyTorch 2.16.0 (released 2026-12-17, revision
`3136e671b6655d0fc6b0ac390914ce030fdb473c`), CPU. Differential oracle is installed only in a
test-only environment outside the repository; the shipped library has no PyTorch dependency.

## ADR-003 — Engine-owned storage arena, metadata-only Tensor (2026-12-29)
`std.sync.Shared` is linear and would force all Tensors linear; raw-pointer refcounting would
need unsafe code. Decision: `Engine` owns `Vec<Storage>` (raw little-endian bytes) and
`Vec<GraphNode>`; `Tensor` is affine metadata (storage index, offset, shape/strides, dtype,
device, requires_grad, grad_fn, id). Views share storage ids; lifetime is tied to the Engine.
Alternatives rejected: linear shared handles, manual refcount via raw pointers, deep-copy views.
Consequence: no unsafe; per-tensor storage freeing/memory planning deferred.

## ADR-004 — Raw little-endian byte storage (2026-12-29)
Elements are stored as bytes in `Vec<u8>` with explicit encode/decode helpers (integers,
f16/bf16, f32/f64, complex pairs). Alternatives rejected: typed Vec per dtype (borrow conflicts
and duplicated dispatch). Consequence: uniform views/dtype-agnostic kernels; typed/SIMD fast
paths planned.

## ADR-005 — Workspace package split (2026-12-29)
One Blood package per subsystem with explicit acyclic `.Path` deps:
`core -> tensor -> autograd/dispatch -> engine -> ffi/app/fixtures` (plus probes). Commands use
package names (`blood build bloodtorch.ffi`, `blood run bloodtorch.app.main`).

## ADR-006 — Autograd saves input metadata + storage version counters (2026-12-29)
`GraphNode.inputs` stores input Tensor metadata; backward reads live storage. Per-storage
`storage_versions` are bumped by in-place ops and saved at node creation; backward fails
`BtError.SavedTensorModified` (C ABI -23) when a saved input changed. Leaf tensors requiring
grad reject in-place mutation (`AutogradNotApplicable`). Consequence: saved tensors are
zero-copy; in-place coverage is partial (no index assignment yet).

## ADR-007 — C ABI via std.hot handles (2026-12-29)
Build `bloodtorch.ffi` as a cdylib exporting `bt_*` functions; Engines live in `std.hot` shared
boxes addressed by opaque `u64` handles; functions return `i32` status codes (0 ok, 1 absent,
negative BtError codes) with scalar out-params and slice buffers. No scripting-language binding
layer exists in the repository (Tier 4 is Blood API + C ABI only). Consequence: FFI marshals
only handles/scalars/buffers; all computation stays in Blood.

## ADR-008 — Portable scalar kernels before SIMD/threading (2026-12-29)
Scalar portable kernels first for correctness/fixture validation; SIMD/threading planned for
the performance phase with scalar fallback preserved. Tolerances/fixture checks gate any
optimization.

## ADR-009 — Tolerances and gradient policy (2026-12-29)
Differential fixture tolerances: f64 rtol 1e-7/atol 1e-12; f32 rtol 1e-5/atol 1e-5; f16/bf16
rtol 1e-2/atol 1e-2 when tested (not yet). Gradient checks compare fixtures and central finite
differences in f64 (`eps=1e-6`, tolerance 1e-5). Floating kernels currently compute in f64 then
cast to output dtype.

## ADR-010 — Dispatch registry with kernel slot ids (2026-12-29)
Blood function-pointer fields cannot be stored in `std.hot`-boxed Engine (`Portable + Storable`
rejects closure/function-pointer elements) and stored pointers cannot have `fails` rows.
Decision: `bloodtorch.dispatch` defines `OpId`, `AutogradMode`, `KernelKey { op, dtype: Option,
device, grad: Option }`, and `KernelRegistry` mapping keys to `u64` slots with specificity
scoring; `dispatch_invoke_slot` maps built-in CPU slots to handler functions returning
`Result<Tensor, BtError>`. Creation/elementwise/reductions are routed; views/matmul/RNG/cast/
extra reductions pending routing.

## ADR-011 — Optimizer fail-loud policy (historical, 2026-12-29 fix-up)
The legacy optimizer surface was removed from the repository in ADR-016/ADR-017; NAdam, RAdam,
SparseAdam, and LBFGS had been marked designed and raised NotImplementedError rather than
silently running Adam; ASGD/Rprop/Adamax were corrected to oracle-matched reference values
before removal. Blood-native reimplementation must preserve fail-loud behavior for any
unimplemented algorithm.

## ADR-012 — Fixture-based verification and oracle separation (2026-12-29)
Decision: Verification uses committed golden fixtures in `fixtures/v1/` generated once from
PyTorch 2.16.0+cpu by an external generator outside the repository (see CONTRIBUTING.md).
Fixtures are JSON format version 1, each recording `format_version`, `torch_version`, `seed`,
`description`, `op`, named inputs/outputs (dtype, shape, values), and optional expected error
category. Blood tests load fixtures and compare with the ADR-009 tolerances. The oracle
environment and generator live outside the repository; the shipped repository has no
interpreter-dependent tooling. Regenerating fixtures requires only the external generator and
the pinned PyTorch CPU build; never edit fixtures to match an implementation.

## ADR-013 — Blood-native inventory summary tool (2026-12-29)
Decision: `tools/inventory/summarize.blood` is the repository's summary tool; it parses
`compat/inventory.csv` (including quoted CSV fields) and regenerates
`compat/status_summary.md` plus the `<!-- BEGIN/END INVENTORY STATUS -->` blocks in README.md
and COMPATIBILITY.md. Status counts in documentation must come from this tool, never typed by
hand. Only implemented/unit-tested/differential-tested/fully-validated count as progress;
researched/designed do not.

## ADR-014 — Removal of scripting frontend and Tier boundary impact (2026-12-29)
Decision: Remove all scripting frontend code, tests, examples, tools, and environments from the
repository; Tier 4 consists of the Blood-native API and C ABI only. Existing Tier 1 Blood core
remains and is verified by fixtures/Blood tests; Tier 2 symbols previously validated only
through the removed frontend are downgraded to `researched` with notes "legacy frontend
removed; Blood-native implementation pending". Inventory test references now point only to
Blood test files and test names.

## ADR-015 — RNG stream matching requirement (2026-12-29)
Decision (project decision): PyTorch CPU random-stream compatibility is required so seeded
results are reproducible and fixture-verifiable. The current independent xoshiro256**
generator is unit-tested for determinism/statistics but does not match PyTorch's stream; it is
marked as a known gap and must be replaced (or documented where matching is impossible) with
fixtures before RNG symbols can advance. Alternatives: retaining the independent stream
(rejected by project decision). Consequence: RNG rows remain unit-tested/not
differential-tested until fixtures exist.

## ADR-016 — Completion checker and evidence rules (2026-12-29, M0)

Decision: `tools/check_completion.blood` evaluates the nine Section 0 criteria and writes
`compat/completion_report.txt`; it exits 0 only when all pass. It validates inventory statuses
and approved exclusion notes, test_ref file/test-name existence, runs `blood check`/`test`/
`lint`, verifies fixture checksums with `sha256sum -c`, builds the C ABI and compares actual
`nm` exports to regenerated `compat/abi_exports.txt`, compares example output to
`compat/example_expected.txt`, and requires a current-state benchmark report. A `--skip-spawn`
mode runs static inventory checks only so tooling tests can execute the checker without
recursive test execution. Alternatives considered: external shell checker (rejected: repository
must be Blood-only); trusting hand-maintained counts (rejected: counts must be tool-generated).

## ADR-017 — ABI export list generator (2026-12-29, M0)

Decision: `tools/gen_abi_exports.blood` scans `@export("bt_...")` declarations in
`packages/bloodtorch-ffi/*.blood`, sorts them with Blood byte ordering, and writes
`compat/abi_exports.txt`. The checker regenerates it and compares against actual `nm -D`
exports sorted with `LC_ALL=C` so locale ordering cannot cause false mismatches.

## ADR-018 — Benchmark harness and current-state binding (2026-12-29, M0)

Decision: `packages/bloodtorch-bench` measures Blood elementwise, reduction, matmul, and a
manual 2-layer MLP SGD training loop using `std.perf.now_ns()` medians. An external oracle
comparison harness runs the Blood benchmark, measures equivalent PyTorch 2.16.0+cpu operations
on the same machine, and writes `compat/benchmarks_<date>.md` with CPU model, core count, OS,
thread counts, Blood/PyTorch versions, raw timings, ratios, and a source hash computed over
`workspace.blood` plus all `packages/**/*.blood` files. The checker recomputes that source hash
so the report must be regenerated after any package source change; the 10x performance target
is explicitly marked PASS/FAIL in the report and checked. Alternatives: storing timings only
outside repo (rejected: not auditable in repo); estimates (forbidden).

## ADR-019 — Fixture generator versioning (2026-12-29, M0)

Decision: extend the external fixture generator to record `generator_version` (`1.1.0`) in
every fixture and `index.json` alongside `format_version`, `torch_version`, `seed`,
`description`, `op`, inputs, outputs, and error. Fixtures were regenerated by the external
generator, checksums regenerated, and the fixture test asserts generator/format version match.
