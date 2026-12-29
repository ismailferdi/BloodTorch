# BloodTorch Architecture

This document describes how BloodTorch is structured and why. It reflects the code and tests in
this repository; future work is labeled as planned.

## Layers

```
Python frontend (python/bloodtorch)      thin wrapper: nn.Module, optimizers, functional helpers
        |  ctypes
C ABI  (ffi/abi.blood, ffi/ops.blood, ffi/random.blood)  handles + scalar args + raw buffers
        |
Blood Engine (engine/*.blood, autograd/graph.blood)      storage arena, ops, autograd, RNG
        |
Core (core/*.blood, tensor/tensor.blood)                 dtypes, shapes, encoding, storage, Tensor
```

- **Computational core is Blood.** Storage, encoding, kernels, broadcasting, autograd and RNG live
  in `.blood` files. Python never performs tensor math.
- **The FFI is a marshalling layer.** It converts handles/scalars/slices to Engine calls and maps
  errors to status codes. It contains no numerical logic.

## Ownership and memory model

Blood has affine values, explicit borrows (`mut`/`move`) and linear types. Using `Shared<T>`
(which is `linear`) for tensor storage would force every `Tensor` to be linear, which is hostile
to the PyTorch-style API. Instead BloodTorch uses an **Engine-owned arena**:

- `Engine.storages: Vec<Storage>` owns every byte buffer. `Storage { data: Vec<u8>, dtype, device }`
  stores raw elements in little-endian encoding.
- A `Tensor` is lightweight metadata:
  `{ id, storage, storage_offset, shape, strides, dtype, device, requires_grad, grad_fn }`.
  It holds no buffer pointer, so it is affine and cheap to copy/clone.
- **Views share storage** by referencing the same `storage` index with different
  offset/shape/strides. In-place mutation of a view is not implemented yet; until it is, tensors
  are treated as immutable so saved tensors in autograd can safely reference live storage.
- `Engine.tensors: Map<u64, Tensor>` keeps the authoritative metadata for FFI/frontend handles
  and diagnostics. Every tensor-creating path registers/updates metadata there (see
  `Engine.attach_node`).
- The Engine drops all storage when freed. Per-tensor storage reclamation/refcounting and
  allocator reuse are planned (phase 3/9); currently storage lives for the Engine's lifetime.
- `Tensor.id` is a monotonically increasing per-Engine identifier. Leaf gradients are stored in
  `Engine.grads` keyed by tensor id.

### Why not reference-counted storage?

- `std.sync.Shared<T>` is explicitly linear in Blood; embedding it makes `Tensor` linear and
  requires consuming every tensor at scope exit.
- A manual refcount over raw allocations would need `std.Unsafe`/FFI and would duplicate memory
  management that Blood already gives the Engine.
- The arena model is deterministic, avoids unsafe code, and maps cleanly to future graph memory
  planning (phase 9). Its cost is explicit lifetime: a tensor handle is valid only while its
  Engine is alive.

## Tensor layout and addressing

- Shapes and strides are `Vec<i64>`, following PyTorch conventions (row-major contiguous strides,
  stride 1 innermost). A 0-D tensor has an empty shape and one element.
- Logical element `linear` (row-major over `shape`) maps to storage offset:
  `storage_offset + Σ coord_k * stride_k`, implemented in `core/shape.blood::storage_index`.
- Broadcasting uses `broadcast_shapes` and `broadcast_strides`: missing/misaligned dimensions and
  size-1 dimensions get stride 0. Operators iterate the output shape with effective input strides.
- `is_contiguous` ignores size-1 dimensions; `contiguous()`/`clone()` materialize row-major data.
- Element encoding/decoding is in `core/encode.blood` (little-endian u16/u32/u64, f16 via
  `std.f16`, bf16 round-to-nearest-even, complex as pairs of f32/f64).

## Data types and promotion

`core/dtype.blood` defines the full PyTorch CPU dtype inventory plus quantized dtype codes.
`promote_types` implements PyTorch 2.16's promotion table (verified against it by differential
tests for all non-quantized pairs). Quantized dtypes are recognized but rejected by arithmetic
until the quantization subsystem lands. Autograd requires floating or complex dtypes, matching
PyTorch's `NotDifferentiable` rule.

## Engine and operators

`engine/` files extend `Engine` with methods:

- `engine/engine.blood`: construction, storage/tensor registration, creation factories, element
  reads/writes, `get_tensor`/`must_tensor`, grad-mode and detach.
- `engine/elementwise.blood`: binary ops, comparisons, unary ops. Internally a typed kernel
  dispatch on floating / integer / bool / complex output handles wrapping integer arithmetic,
  bool semantics, NaN-propagating maximum/minimum, and complex formulas.
- `engine/reductions.blood`: sum/mean/prod with dimension/keepdim support and PyTorch reduction
  dtype rules (bool/int -> int64; mean rejects integer/bool).
- `engine/views.blood`: contiguous/clone, reshape, transpose/t, permute, squeeze/unsqueeze,
  expand, slice, select, cat.
- `engine/linalg.blood`: matmul with 1-D promotion, 2-D mm, batched broadcasting, bmm, dot.
- `engine/cast.blood`: dtype conversion.
- `engine/backward.blood`: topological backward traversal, VJP implementations, `sum_to`
  broadcast-gradient reduction, and leaf-gradient accumulation.
- `engine/random.blood`: xoshiro256** RNG and random tensor constructors.

Operator dispatch is currently direct method dispatch. The planned **dispatcher subsystem**
(phase 2/9) will add typed operator schemas, overload selection and a CPU kernel registry without
changing the tensor metadata model.

### CPU execution

Kernels are portable scalar loops in Blood. They intentionally favor clarity and exactness first.
`std.cpu` runtime feature probes and `std.simd` vector types are available for the planned
SIMD/threaded backend (phase 3); any optimized path must keep the scalar fallback and pass the
differential and numerical tests before and after optimization. No third-party BLAS is required.

## Autograd

- `autograd/graph.blood` defines `OpKind` and `GraphNode { output_id, op, inputs }`.
- When `Engine.grad_enabled` is true and an input requires grad, an op attaches a node via
  `Engine.attach_node` and sets the output's `grad_fn` to the node index.
- Input tensor metadata in a node acts as **saved tensors**: values are read from storage when
  needed. This is valid while inputs are immutable (no in-place ops yet); when in-place mutation
  arrives it must bump version counters or clone saved tensors.
- `Engine.backward(output)` seeds with `ones_like`, builds a post-order over reachable nodes,
  walks in reverse, computes input gradients with grad disabled, accumulates along multiple paths
  in a local map, and stores leaf gradients in `Engine.grads`. Repeated `backward` calls
  accumulate; `zero_grad` clears the table.
- Gradients for add/sub/mul/div/pow/neg/abs/exp/log/sqrt/sin/cos/tanh/relu/sigmoid, sum/mean,
  matmul (vector/matrix/batched), reshape/transpose/permute/expand/unsqueeze/squeeze/slice/select/
  cat, clone/contiguous, cast and maximum/minimum (including tie splitting of 0.5) are
  implemented and differentially checked against PyTorch finite/direct references.
- Not yet implemented: first-order with explicit seed gradient, `retain_graph`/create_graph,
  higher-order differentiation, forward-mode/JVP, functional transforms (`torch.func`), hooks,
  checkpointing, noise/perturbation tricks, and conjugate-aware complex autograd.

## RNG

`engine/random.blood` implements xoshiro256** seeded with SplitMix64 (four state words in
`Engine.rng_state`), 53-bit uniform f64, Box-Muller normals with a spare cache, rejection-sampled
integers, permutations, and tensor constructors (`rand`, `randn`, `normal`, `randint`,
`bernoulli`, `randperm`, `*_like`). It is deterministic per seed and statistically tested; it is
not intended to reproduce PyTorch's MT19937 bitstream.

## C ABI and Python frontend

- The Blood library is built as a cdylib (`blood build bloodtorch --emit cdylib`) exporting
  `bt_*` functions (`package.blood` `ffi.symbols`). Engines are stored in `std.hot` shared boxes
  addressed by opaque `u64` handles. Exported functions return `i32` statuses (`0` ok, `1` absent,
  negative `BtError` codes); scalar outputs use pointer out-params and buffers use slice
  parameters.
- `tools/codegen/gen_ffi.py` generates repetitive wrappers in `ffi/ops.blood` from an operator
  table; hand-written engine/metadata/RNG wrappers live in `ffi/abi.blood` and `ffi/random.blood`.
- `python/bloodtorch/_native.py` declares ctypes signatures for every export and translates
  statuses into `BloodTorchError`. `_context.py` manages the default Engine handle.
- `tensor.py` wraps a tensor id as a Python `Tensor` with shape/dtype/strides properties,
  indexing/views, arithmetic/comparison operators, reductions and backward; `_creation.py`
  contains factory functions; `dtype.py` mirrors PyTorch dtype objects; `autograd` provides
  grad-mode contexts.
- `nn` and `optim` are Python-side orchestration over native tensor ops: modules track
  parameters/buffers/modules and call Blood ops; optimizers compute updates with Blood ops under
  `no_grad`. This keeps the computational core in Blood while matching PyTorch's module/optimizer
  frontend shape. A native Blood `nn`/`optim` package is planned (phases 5–6).

## Future GPU/backend extension

The first release is CPU-only. `core/device.blood` defines `Device` (currently `Cpu`) and every
tensor carries `device`. Future accelerator support will add device variants, a backend interface
for storage allocation/kernels, and dispatcher key selection; tensor metadata and autograd graph
structures do not depend on CPU-specific details. No CUDA stubs are included.
