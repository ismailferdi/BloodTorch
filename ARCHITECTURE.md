# BloodTorch Architecture

Status: reflects workspace package split and M0–M3 design. Items marked **(planned)** are not
implemented yet and are listed in `PROGRESS.md`/`ROADMAP.md`.

## 1. Layers and package boundaries

BloodTorch is a Blood workspace (`workspace.blood`, toolchain pinned `0.0.26`) with one Blood
package per subsystem and explicit acyclic dependencies:

```
packages/bloodtorch-core      bloodtorch.core      no deps
   dtypes, Device, errors, byte encoding, shapes/strides/broadcast, Storage
packages/bloodtorch-tensor    bloodtorch.tensor    -> core
   Tensor metadata (storage handle/offset/shape/strides/dtype/device/grad fields)
packages/bloodtorch-autograd  bloodtorch.autograd  -> core, tensor
packages/bloodtorch-dispatch  bloodtorch.dispatch  -> core            (dispatch keys/registry)
   OpKind/GraphNode definitions
packages/bloodtorch-engine    bloodtorch.engine    -> core, tensor, autograd, dispatch
   Engine (storage arena, tensor table, grads, RNG), creation, kernel implementations,
   view ops, reductions, linalg basics, autograd backward, dispatch glue
packages/bloodtorch-ffi       bloodtorch.ffi       -> core, tensor, autograd, engine
   C ABI @export wrappers (`bt_*`); generated operator wrappers
packages/bloodtorch-app       bloodtorch.app       -> core, engine
   Native Blood example program (`blood run bloodtorch.app.main`)
packages/bloodtorch-probes    bloodtorch.probes    -> core
   Compiled language-feature verification tests (generics, ownership, closures, concurrency)
```

`python/bloodtorch` is the optional Tier-4 Python frontend; it loads the FFI cdylib via
`ctypes`. It is an orchestration layer only: every tensor operation, storage mutation, and
gradient computation runs in Blood.

No circular dependencies: dependencies flow core -> tensor -> autograd/dispatch -> engine ->
ffi/app.
All package names/namespaces match (`bloodtorch.core`, etc.).

## 2. Storage, ownership and views

### Implemented model (Engine arena)

Blood has affine ownership, explicit borrows (`mut`/`move`), and linear types. `std.sync.Shared`
is linear, so embedding it in every tensor would force the whole public API to be linear. Instead
an **Engine** owns all memory:

- `Engine.storages: Vec<Storage>`, where `Storage { data: Vec<u8>, dtype, device }` holds raw
  elements encoded little-endian (`core/encode.blood`).
- `Tensor` is affine metadata:
  `{ id, storage, storage_offset, shape, strides, dtype, device, requires_grad, grad_fn }`.
  It never owns bytes directly, so copying/cloning metadata is cheap and no `unsafe` is needed.
- **Views** (`reshape` when contiguous, `transpose`, `permute`, `unsqueeze`, `squeeze`, `expand`,
  `slice`, `select`) share the same `storage` index with adjusted `storage_offset`/shape/strides.
  `clone`/`contiguous` allocate a new storage with copied elements.
- The Engine also owns `tensors: Map<u64, Tensor>` (metadata lookup for FFI/frontends),
  `grads` (leaf gradients), `nodes` (autograd graph), RNG state, and (planned) storage version
  counters and dispatch table. `Engine.attach_node` is the single path that sets `grad_fn` and
  keeps the metadata table in sync.
- **Lifetime:** a tensor value/handle is valid while its Engine lives. Per-tensor buffer
  reclamation and allocator reuse are planned (storage refcounts or graph memory planning); today
  storage is freed when the Engine is freed.

### Aliasing / mutation rules

PyTorch's observable aliasing behavior: views alias base storage; in-place ops on a view mutate
the base and are visible through all aliases; autograd rejects mutation of tensors saved for
backward via version counters. Current BloodTorch state (honest gap, listed in PROGRESS):

- Reads through views alias base storage (verified: slice/select/transpose/expand values match).
- **In-place ops** (`copy_`, `fill_`, `zero_`, `add_`, `sub_`, `mul_`, `div_`, `pow_`) mutate
  the target tensor's storage through its shape/strides (so views alias and observe updates).
  Leaf tensors that require grad are rejected (PyTorch-equivalent error category), and each
  in-place mutation increments a per-storage version counter.
- Graph nodes store `saved_versions` for their inputs; backward fails with
  `BtError.SavedTensorModified` (FFI code -23) if a saved tensor's storage version changed,
  matching PyTorch's saved-tensor modification detection.
- Index assignment and advanced in-place indexing are not yet implemented.

## 3. Device abstraction and dispatch

### Device

`core/device.blood` defines `Device { Cpu }`; every `Tensor` and `Storage` carries a `Device`.
A future accelerator adds device variants and registers kernels/allocators for that device
without changing tensor metadata or frontend code. CPU is a first-class backend; there are no
fake CUDA stubs.

### Dispatch design (implemented for M1 categories)

`bloodtorch.dispatch` provides the registry key type and registry:

```
KernelKey { op: OpId, dtype: Option<DType>, device: Device, grad: Option<AutogradMode> }
AutogradMode { Grad, NoGrad }
KernelRegistry { entries: Vec<KernelKey> }  // lookup scores exact dtype/grad matches
```

`Engine` owns a `KernelRegistry` plus a table of kernel function pointers keyed by registered
slot. Public operation methods compute the result dtype/device/autograd-mode key and call
`Engine.dispatch`, which selects the kernel (exact dtype/autograd matches preferred, wildcard
entries as fallback) and invokes it. A future GPU backend registers `(op, dtype, GPU, mode)`
entries; frontend methods do not change. The registry also enables dtype-specific specialization
without duplicating frontend validation.

**Current state:** operations call Engine methods directly; the registry/dispatch routing is
scheduled for M1 and is reported as not implemented in `PROGRESS.md` until landed.

## 4. Autograd

- `autograd/graph.blood` defines `OpKind` and `GraphNode { output_id, op, inputs, saved_versions }`.
  `Engine.storage_versions` holds per-storage counters, bumped by in-place ops; `push_node`
  records input versions; backward checks them before computing VJPs.
- Forward ops record a node when `grad_enabled` and an input requires grad; input metadata acts as
  saved tensors. A future in-place implementation increments a per-storage `version` counter; the
  node stores the versions at save time and backward raises the PyTorch-equivalent error category
  when a saved tensor's storage version changed (`BtError.SavedTensorModified` / status mapping).
- `Engine.backward` seeds with `ones_like(output)`, builds a post-order over reachable nodes,
  walks in reverse, verifies saved input versions, computes VJPs with grad disabled, accumulates
  along multiple paths, and stores leaf gradients in `Engine.grads`.
- Supported first-order VJPs: add/sub/mul/div/pow/neg/abs/exp/log/sqrt/sin/cos/tanh/relu/sigmoid,
  sum/mean, matmul/mm/bmm/dot (vector/2-D/batched), reshape/transpose/permute/expand/unsqueeze/
  squeeze/slice/select/cat, clone/contiguous, cast, maximum/minimum (including tie splitting 0.5),
  remainder. Not yet: explicit seed grad, retain/create_graph, higher-order, forward-mode/JVP,
  hooks, checkpointing, `torch.func`, conjugate-aware complex autograd, in-place version errors.

## 5. Threading and parallelism

Designed interface (planned; no kernels use it yet):

- `Engine.set_num_threads(n)` / `Engine.num_threads()` store the configured worker count,
  mirroring `torch.set_num_threads` semantics (default = available CPUs; `1` disables pooling).
- A thread pool based on Blood structured concurrency (`std.tasks.PoolTasks`, `scope`,
  `for_n_bounded`) partitions output ranges with `par_for_chunks_mut` so workers write disjoint
  output slices while reading immutable input storage.
- Parallel reductions use per-worker accumulators merged deterministically (order-stable sums).
- `std.sync` primitives (`Atomic`, `Mutex`, `Shared`, `Barrier`) are available and verified by
  `bloodtorch-probes`; Engine state that crosses threads must use them and be `Shareable`.
- Current status: scalar single-threaded kernels; `std.tasks` verified in probes; threading
  backend is planned for the CPU acceleration milestone.

## 6. Numerical kernels

One kernel implementation per operation in `engine/*.blood`, parameterized by dtype category
(floating, integer, bool, complex) with single-element encoding helpers in `core/encode.blood`.
Specializations exist only for dtype semantics (integer wrapping via `@overflow(wrap)`, bool
logical ops, complex arithmetic, NaN-propagating max/min). Floating kernels currently compute in
f64 and cast to output dtype; dtype-native f32/f16/bf16 SIMD kernels are planned and must keep
the scalar fallback. Core operations:
- elementwise binary/unary/comparison (broadcast via zero-stride effective strides),
- reductions sum/mean/prod (dim/keepdim, PyTorch reduction dtype rules),
- views/copies (strided reads/writes; contiguous materialization),
- matmul with 1-D promotion and batched broadcasting, mm/bmm/dot,
- casting, RNG (xoshiro256**).

## 7. Serialization

Planned (M6, Tier 2): a safe versioned binary format owned by BloodTorch:
magic `"BLOODTORCH"`, format version `u16` (`serialization/` module), dtype/device/shape/strides
+ raw little-endian payload, plus a metadata state_dict section for modules/optimizers/RNG.
Torch `torch.save`/`torch.load` compatibility is a goal for common CPU state dicts/checkpoints;
unsafe pickle content is never deserialized without an explicit trust boundary. Native format
and PyTorch-compatible interop will be documented separately in COMPATIBILITY.md.

## 8. FFI and Python interop

- C ABI exports live in `packages/bloodtorch-ffi`; Engines are stored in `std.hot` shared boxes
  addressed by `u64` handles; functions return `i32` statuses (`0` ok, `1` absent, negative
  `BtError` codes) and use slice parameters/out-params. `tools/codegen/gen_ffi.py` generates
  repetitive operator wrappers; handwritten wrappers cover engine/metadata/RNG.
- `python/bloodtorch` is a thin Tier-4 ctypes frontend: dtype objects, Tensor wrapper, creation
  factories, autograd contexts, `nn` and `optim` orchestration over native ops. No PyTorch
  dependency; the oracle PyTorch lives only in `.venv-oracle/` for tests.

## 9. Unsafe code

No `std.Unsafe`, raw pointer arithmetic, or FFI memory casts are used in the Blood core. The only
FFI boundary is the C ABI export table; Python/ctypes owns no Blood memory and passes buffers
that the exported functions copy into Engine-owned storages. Every future `unsafe` use must be
justified with a `SAFETY:` comment and reviewed; none exists today.
