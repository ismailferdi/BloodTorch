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
- Decision: Build a cdylib (`blood build bloodtorch --emit cdylib`), store Engines in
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
