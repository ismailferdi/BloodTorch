# BloodTorch Architecture

Status: branch `complete-v1`; Blood-native CPU library, no scripting-language bindings.
Items marked **(planned)** are not implemented yet.

## 1. Layers and package boundaries

BloodTorch is a Blood workspace (`workspace.blood`, toolchain `0.0.26`) with one package per
subsystem and explicit acyclic dependencies:

```
packages/bloodtorch-core       bloodtorch.core       no deps
  dtypes, Device, errors, byte encoding, shapes/strides/broadcast, Storage
packages/bloodtorch-tensor     bloodtorch.tensor     -> core
  Tensor metadata (storage handle/offset/shape/strides/dtype/device/grad fields)
packages/bloodtorch-autograd   bloodtorch.autograd   -> core, tensor
  OpKind/GraphNode definitions
packages/bloodtorch-dispatch   bloodtorch.dispatch   -> core
  OpId, AutogradMode, KernelKey, KernelRegistry
packages/bloodtorch-engine     bloodtorch.engine     -> core, tensor, autograd, dispatch
  Engine arena, creation, kernels, views, reductions, linalg basics, autograd, RNG,
  in-place ops, dispatch glue
packages/bloodtorch-ffi        bloodtorch.ffi        -> core, tensor, autograd, engine
  C ABI exports (`bt_*`); generated operator wrappers in ops.blood
packages/bloodtorch-app        bloodtorch.app        -> core, engine
  Native example program (`blood run bloodtorch.app.main`)
packages/bloodtorch-probes     bloodtorch.probes     -> core
  Compiled language-feature verification tests
packages/bloodtorch-fixtures   bloodtorch.fixtures   -> core, tensor, engine
  Golden fixture test runner (loads fixtures/v1/*.json)
```

Dependencies flow core -> tensor -> autograd/dispatch -> engine -> ffi/app/fixtures. There are no
circular dependencies. Core computation lives in Blood; Tier 4 consists of the Blood-native API
and a documented C ABI only.

## 2. Storage, ownership and views

Blood has affine ownership, explicit borrows (`mut`/`move`), and linear types
(`std.sync.Shared` is linear). BloodTorch uses an Engine-owned arena instead of linear refcounted
storage:

- `Engine.storages: Vec<Storage>` owns raw little-endian `Vec<u8>` element buffers.
- `Tensor` is affine metadata: `{ id, storage, storage_offset, shape, strides, dtype, device,
  requires_grad, grad_fn }`. It owns no bytes.
- **Views** (`reshape` when contiguous, `transpose`, `permute`, `unsqueeze`, `squeeze`, `expand`,
  `slice`, `select`) share the storage index with adjusted offset/shape/strides. `clone` and
  `contiguous` allocate copies.
- `Engine.tensors: Map<u64, Tensor>` keeps metadata for C ABI handles; `Engine.attach_node`
  updates it when autograd nodes attach.
- Lifetime is tied to the Engine; per-tensor allocator reuse/freeing is planned.
- **In-place ops** (`copy_`, `fill_`, `zero_`, `add_`, `sub_`, `mul_`, `div_`, `pow_`) write
  through the target's strides (view aliases observe updates), reject leaf tensors requiring grad
  (`AutogradNotApplicable`), reject incompatible promoted dtypes (`InvalidDTypeConversion`), and
  bump a per-storage version counter. `GraphNode.saved_versions` records input storage versions;
  backward raises `BtError.SavedTensorModified` (C ABI status -23) if a saved tensor changed.
- Index assignment and full in-place indexing are not implemented yet.

## 3. Device abstraction and dispatch

`core/device.blood` defines `Device { Cpu }`; tensors/storages carry a device. Future accelerators
add device variants and register kernels/allocators without changing tensor metadata or frontend
entry points; no accelerator stubs exist.

`bloodtorch.dispatch` defines `OpId`, `AutogradMode { NoGrad, Grad }`, and
`KernelKey { op, dtype: Option<DType>, device, grad: Option<AutogradMode> }`.
`KernelRegistry` maps keys to kernel slots (`u64`) and lookup prefers exact dtype/autograd matches
over wildcards. `Engine.dispatch` resolves the slot; `dispatch_invoke_slot` maps built-in CPU
slots (binary/compare/unary/creation/reduce) to kernel handlers returning
`Result<Tensor, BtError>`. Creation, elementwise, and reductions route through dispatch today;
views/copies, matmul, cast, RNG, and argmax/argmin/all/any still call Engine methods directly and
are pending routing. Tests in `packages/bloodtorch-engine/dispatch_tests.blood` verify key
specificity and routing.

## 4. Autograd

- `autograd/graph.blood` defines `OpKind` and `GraphNode { output_id, op, inputs, saved_versions }`.
- Forward ops record a node when `grad_enabled` and an input requires grad. Input tensor metadata
  acts as saved tensors; inputs are immutable so backward can read live storage, guarded by
  per-storage version counters for in-place mutation.
- `Engine.backward` seeds with `ones_like(output)`, builds a post-order over reachable nodes,
  verifies saved versions, computes VJPs with grad disabled, accumulates multiple paths, and
  stores leaf gradients in `Engine.grads`.
- First-order VJPs exist for implemented differentiable ops (binary/unary math, extended unary,
  clamp, sum/mean, matmul/mm/bmm/dot, views/slice/select/cat, maximum/minimum ties, remainder,
  clone/contiguous, cast). Not implemented: explicit seed gradient, retain/create_graph,
  higher-order, forward-mode/JVP, hooks, checkpointing, functional transforms, conjugate-aware
  complex gradients.

## 5. Threading and parallelism (planned)

- `Engine.set_num_threads(n)` / `Engine.num_threads()` will configure worker count to mirror
  `torch.set_num_threads`; default is available CPUs.
- Pool via Blood structured concurrency (`std.tasks.PoolTasks`, `scope`, `for_n_bounded`,
  `par_for_chunks_mut`) writing disjoint output slices with immutable input reads.
- Parallel reductions merge deterministic per-worker accumulators.
- Current state: scalar single-threaded kernels; `std.tasks`/`std.sync` primitives are verified in
  `packages/bloodtorch-probes`.

## 6. Numerical kernels

One kernel implementation per operation in `engine/*.blood`, dispatching by dtype category
(floating/integer/bool/complex) with little-endian encode/decode helpers. Integer arithmetic uses
`@overflow(wrap)` where PyTorch wraps; bool and complex paths are explicit. Floating kernels
compute in f64 and cast to the output dtype; dtype-native f32/f16/bf16 and SIMD kernels are
planned. Tier 1 operations currently implemented are listed in `compat/inventory.csv` and
verified by `packages/bloodtorch-fixtures/fixture_tests.blood` against fixtures generated from
PyTorch 2.16.0+cpu.

## 7. Serialization (planned Tier 2)

A versioned native BloodTorch binary format (magic header, format version `u16`, tensor
dtype/device/shape/strides plus little-endian payload, state-dict section) is planned. A
PyTorch-compatible checkpoint reader/writer for common CPU state dicts is a separate documented
format with an explicit trust boundary. Current fixtures use JSON format v1 (`fixtures/v1/`)
recorded in DECISIONS.md.

## 8. C ABI

`packages/bloodtorch-ffi` exports `bt_*` functions as a cdylib
(`blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so`). Engines live in
`std.hot` shared boxes addressed by opaque `u64` handles; functions return `i32` status codes
(0 ok, 1 absent, negative `BtError` codes) and use slice parameters/out-params. Currently 114
exports cover engine/tensor creation, elementwise/reduction/view/matmul/cast/autograd/in-place
and RNG. `ffi/ops.blood` contains generated operator wrappers (regeneration tooling is kept
outside the repository in `~/bloodtorch-oracle/legacy/`). A published C header and full API
reference are planned.

## 9. Unsafe code

No `std.Unsafe`, raw pointer arithmetic, or foreign memory casts are used in the Blood core. The
only boundary is the C ABI export table; callers pass plain scalar arguments and buffers that
exported functions copy into Engine-owned storages. Future `unsafe` use must carry a `SAFETY:`
comment and review; none exists today.
