# BloodTorch Architecture Decisions

Records decisions, alternatives considered, and consequences. Add new entries at the bottom with
a date.

## ADR-001 — Pin Blood 0.0.26 and the matching skill snapshot (2026-12-29)

- Context: Blood is pre-alpha and breaking changes are expected; syntax and std APIs must be
  verified against the real compiler.
- Decision: Pin `toolchain: "0.0.26"` in `package.blood`; consult the installed skill under
  `~/.blood/toolchains/v0.0.26/share/skill/` and `~/.claude/skills/blood/`.
- Consequences: Builds request the pinned toolchain; upgrades require `blood rewrite` and
  re-verifying docs/tests.

## ADR-002 — Reference target PyTorch 2.16.0 CPU (2026-12-29)

- Context: Compatibility must be measured against a concrete stable release.
- Decision: Target PyTorch 2.16.0 (released 2026-12-17, source revision
  `3136e671b6655d0fc6b0ac390914ce030fdb473c`), CPU execution. Inventory stored in
  `tools/compatibility/pytorch_2.16.0.json`.
- Consequences: Differential tests run against `torch==2.16.0+cpu` in an optional venv; CUDA/ROCm
  paths are out of first-release scope.

## ADR-003 — Engine-owned storage arena, metadata-only Tensor (2026-12-29)

- Context: PyTorch needs shared storage, views, and aliasing, but Blood's only built-in
  refcounted handle (`std.sync.Shared`) is linear and would make every `Tensor` linear.
- Decision: `Engine` owns `Vec<Storage>` and `Vec<GraphNode>`; `Tensor` is affine metadata
  (`storage` index + offset + shape/strides/dtype/requires_grad/grad_fn/id). Views share the
  storage id. Lifetime is tied to the Engine. The Engine also keeps a tensor metadata table for
  FFI/frontend handles, synced when grad nodes attach.
- Alternatives rejected: `Shared<Mutex<Storage>>` (linear ergonomics, lock overhead), manual
  raw-pointer refcounting via `std.Unsafe`/FFI (unsafe, duplicates memory management), deep-copy
  views (breaks aliasing semantics).
- Consequences: No `unsafe`; deterministic drop on Engine free. Per-tensor storage freeing and
  memory reuse are deferred to a later allocator/refcount or graph memory-planning phase.

## ADR-004 — Raw little-endian byte storage (2026-12-29)

- Context: Dtype support must cover many numeric formats; Blood has no safe trans-mutation.
- Decision: Store elements as bytes in `Vec<u8>` with explicit encode/decode helpers in
  `core/encode.blood` (u16/u32/u64 LE, f16 via std.f16, bf16 RNE, complex as pairs).
- Alternatives rejected: enum of typed `Vec<T>` per dtype (borrow conflicts when reading two
  inputs and writing an output; complex dispatch duplication).
- Consequences: Uniform indexing/views and dtype-agnostic kernels; scalar decode/encode overhead
  now, typed/SIMD fast paths later.

## ADR-005 — Single Blood package at repository root (2026-12-29)

- Context: Blood workspaces group packages with `workspace.blood`; a single package needs only
  `package.blood` and can use subfolders with matching namespaces.
- Decision: Keep one package `bloodtorch` at the root with namespaces `bloodtorch.core`,
  `bloodtorch.tensor`, `bloodtorch.engine`, `bloodtorch.autograd`, `bloodtorch.ffi`, plus the
  Python frontend in `python/bloodtorch`.
- Consequences: `blood check`/`blood test` cover everything; no workspace member overhead yet.
  Split into workspace members when optional deps/capability boundaries require it.

## ADR-006 — Autograd saves input tensor metadata, assumes immutability (2026-12-29)

- Context: PyTorch saves tensors (or versions) for backward; in-place mutation invalidates saved
  values.
- Decision: `GraphNode.inputs` stores input `Tensor` metadata; backward reads storage directly.
  In-place mutation is not exposed, so saved values remain valid. Gradient computation runs with
  grad disabled; leaf gradients are accumulated in `Engine.grads`.
- Consequences: Zero-copy saved tensors and simple implementation. When in-place ops are added,
  either clone saved tensors or add version counters and raise the PyTorch-style error.

## ADR-007 — C ABI via std.hot handles, ctypes frontend, generated wrappers (2026-12-29)

- Context: Python must call into the Blood cdylib without moving math into C/Python.
- Decision: Build a cdylib (`blood build bloodtorch.ffi --emit cdylib`), store Engines in
  `std.hot` shared boxes addressed by `u64` handles, export `bt_*` functions returning status
  codes with scalar out-params and slice buffers, and load them with `ctypes`. Generate
  repetitive operator wrappers with `tools/codegen/gen_ffi.py`.
- Consequences: Pure Blood core, thin binding, explicit error propagation. ctypes adds per-call
  overhead; a C extension module or batched ABI can replace it later without changing the core.

## ADR-008 — Python `nn`/`optim` orchestrate native ops; native Blood packages later (2026-12-29)

- Context: PyTorch's public API has both native and Python frontends; modules/optimizers are
  orchestration over tensor ops.
- Decision: For the vertical slice, implement `nn` and `optim` in Python using only native Blood
  tensor operations (forward/backward math executes in Blood). Keep `ARCHITECTURE.md` and
  `ROADMAP.md` explicit that native Blood `nn`/`optim` is planned.
- Consequences: Faster convergence on the required Python-like surface; all compute stays in the
  engine. Must mirror semantics in native Blood later and keep the two consistent via tests.

## ADR-009 — Portable scalar kernels before SIMD/parallel optimization (2026-12-29)

- Context: Correctness and compatibility come first; SIMD/threading can obscure semantics.
- Decision: Implement scalar kernels for every operator, validate numerically and differentially
  against PyTorch, then add SIMD/parallel paths behind runtime detection with scalar fallback.
- Consequences: Slower than PyTorch today; optimization must pass existing tests and be
  benchmarked before/after.

## ADR-010 — Workspace split with one Blood package per subsystem (2026-12-29)

- Context: The project spans core types, tensor metadata, autograd, dispatch, engine, FFI and an
  app. A single package at the repository root became hard to keep dependency boundaries
  explicit.
- Decision: Convert to a Blood workspace (`workspace.blood`, toolchain root-only `0.0.26`) with
  packages `bloodtorch.core`, `bloodtorch.tensor`, `bloodtorch.autograd`,
  `bloodtorch.engine`, `bloodtorch.ffi`, `bloodtorch.app`, `bloodtorch.probes`; each lists
  explicit `.Path` deps. `bloodtorch.dispatch` will be added when the registry lands in M1.
- Consequences: `blood check`/`blood test` cover the whole workspace; commands target package
  names (`blood build bloodtorch.ffi`, `blood run bloodtorch.app.main`). Dependencies are
  acyclic: core -> tensor -> autograd -> engine -> ffi/app.

## ADR-011 — Pinned oracle environment and generated inventory (2026-12-29)

- Context: Compatibility claims need a reproducible reference and auditable symbol statuses.
- Decision: Install `torch==2.16.0+cpu` (revision `3136e671b6655d0fc6b0ac390914ce030fdb473c`,
  release 2026-12-17) into `.venv-oracle/` (ignored, test-only). Generate
  `compat/inventory.csv` from `tools/inventory/generate_inventory.py` by introspecting the
  listed public modules, cross-checking documented names against the official Sphinx inventory
  `compat/pytorch_2.16_objects.inv` (docs version 2.16), and mapping implemented symbols to real
  test references. `tools/inventory/summarize.py` regenerates status tables in README.md and
  COMPATIBILITY.md.
- Consequences: Private/undocumented and accelerator-only rows are excluded from completion
  counts; every implemented+ symbol has a validated `test_ref`. `bloodtorch.ffi` has no
  runtime dependency on PyTorch.

## ADR-012 — Numerical tolerances and gradient policy (2026-12-29)

- Context: Kernels currently compute floating arithmetic in f64 and cast to output dtype; own
  reduction order can differ from PyTorch.
- Decision: Differential tolerances: f64 `rtol=1e-7, atol=1e-12` (tests may use stricter 1e-9
  for simple ops); f32 `rtol=1e-5, atol=1e-5` (current binary/matmul tests use up to 1e-4/1e-5
  in diff_core — to be tightened as dtype-native kernels land); f16/bf16 `rtol=1e-2` with
  justified `atol` once differential tests are added (currently they are not differentially
  tested, so no compatibility claim is made). Gradient checks compare against central finite
  differences in f64 (`eps=1e-6`, tolerance 1e-5) and against the oracle.
- Consequences: Statuses remain `differential-tested` rather than `fully-validated` until edge
  cases, promotion behavior and error categories are covered per symbol.

## ADR-013 — Dispatch registry with slot ids inside Storable Engine (2026-12-29)

- Context: M1 requires an operator registry keyed by (op, dtype, device, autograd-mode) so a
  future GPU backend can register kernels without frontend changes. Blood function pointer
  fields cannot be boxed in `std.hot` because `Engine` must satisfy `Portable + Storable` and
  closure/function-pointer elements fail that structural constraint; stored function pointers
  also cannot carry `fails` rows.
- Decision: `bloodtorch.dispatch` owns `OpId`, `AutogradMode`, `KernelKey`, and
  `KernelRegistry` (entry key -> `u64` kernel slot; lookup scores exact dtype/grad matches over
  wildcards). `Engine.dispatch` resolves the slot and `dispatch_invoke_slot` maps built-in CPU
  slots (binary/compare/unary/creation/reduce) to kernel handlers returning
  `Result<Tensor, BtError>`. Creation, elementwise, and reductions route through dispatch in
  this milestone; other subsystems remain direct Engine methods until routed.
- Consequences: Engine remains Storable/Portable for FFI; key selection is testable (exact key
  overrides wildcard in `dispatch_tests.blood`); GPU backend integration extends slot invocation
  with device dispatch rather than changing frontend methods. Dispatch argument records
  currently clone tensor metadata; fusing that is a planned performance optimization.

## ADR-014 — In-place ops and per-storage version counters (2026-12-29)

- Context: PyTorch views alias storage; in-place mutation must be visible through views and
  must invalidate saved tensors used by autograd.
- Decision: `Engine.storage_versions` is a parallel vector to `storages`; in-place ops
  (`copy_`, `fill_`, `zero_`, `add_`, `sub_`, `mul_`, `div_`, `pow_`) write through the
  destination's strides and bump its storage version. In-place on a leaf requiring grad fails
  (`AutogradNotApplicable`); binary in-place rejects promoted result dtype mismatch
  (`InvalidDTypeConversion`). `GraphNode.saved_versions` records input storage versions;
  backward raises `BtError.SavedTensorModified` (FFI status -23) on mismatch. Versions are
  storage-wide so aliases/views share detection, matching PyTorch's observable behavior.
- Consequences: Adds a small per-storage counter and per-node version vector; index assignment
  and in-place on saved non-leaf tensors with PyTorch's exact allow/deny matrix remain to be
  refined.

## ADR-015 — Inventory generation and status evidence (2026-12-29)

- Decision: `tools/inventory/generate_inventory.py` introspects the pinned oracle modules,
  cross-checks documented public names with `compat/pytorch_2.16_objects.inv` (Sphinx inventory
  for docs 2.16), classifies private/undocumented and accelerator-only rows as excluded, and
  fills implemented statuses/test references from an explicit registry validated against real
  test files/names. Regenerate with `.venv-oracle/bin/python
  tools/inventory/generate_inventory.py`; then `python3 tools/inventory/summarize.py` updates
  README/COMPATIBILITY status blocks.
- Consequences: Status changes require updating the evidence registry and rerunning generator;
  `compat/inventory_meta.json` records counts and missing mapping checks. Tolerances and test
  evidence policy follow ADR-012.

## ADR-016 — Optimizer status correction and fail-loud policy (2026-12-29, fix-up)

- Context: Before this fix-up, NAdam, RAdam, and SparseAdam inherited Adam's update rule and
  returned incorrect values while marked `implemented`. An oracle audit of every implemented
  optimizer found the same class of silent error in ASGD and Rprop, plus an ignored `maximize`
  flag in Adamax.
- Decision: Current behavior: NAdam, RAdam, and SparseAdam raise `NotImplementedError` from
  `step()` with a clear "not implemented / not usable for training" message and are marked
  `designed` in `compat/inventory.csv` (LBFGS already does the same and remains `designed`).
  ASGD and Rprop were rewritten to match PyTorch's reference formulas (verified against torch
  2.16.0+cpu and recorded reference values in `TestOptim.test_reference_matches_oracle`);
  Adamax now applies `maximize`. Optimizer rows in inventory reference the oracle-backed test;
  no unimplemented optimizer may silently run a different algorithm.
- Consequences: `TestOptim.test_other_optimizers_step` (which only checked that a step ran) was
  replaced by `test_reference_matches_oracle` and `test_unimplemented_optimizers_raise`.
  Scheduler rows remain `researched` (no scheduler implementation exists).
