# BloodTorch Compatibility Matrix

Pinned reference: **PyTorch 2.16.0+cpu**, release 2026-12-17, upstream revision
`3136e671b6655d0fc6b0ac390914ce030fdb473c`. Docs version 2.16; documented names were
cross-checked against the official Sphinx inventory `compat/pytorch_2.16_objects.inv` (18,423
names). Blood toolchain **0.0.26**, skill snapshot **v0.0.26**. Machine-readable catalog:
`compat/inventory.csv` + `compat/inventory_meta.json`. Status tables are generated from
`compat/inventory.csv` by the Blood-native tool `tools/inventory/summarize.blood`. Golden
fixtures live in `fixtures/v1/` (JSON format v1, generated outside the repository from the
pinned oracle; the fixture set is enumerated in `fixtures/v1/index.json`).

Only `implemented`, `unit-tested`, `differential-tested`, and `fully-validated` count as
progress/done; `researched` and `designed` are inventory states and are not counted as progress.
No symbol is `fully-validated` yet.

## Subsystem status

| Subsystem | Status | Implemented now | Major gaps |
|---|---|---|---|
| c10 equivalent | Implemented / unit + fixture-tested (partial) | DType inventory, promotion, Device(CPU), BtError, encoding, storage arena | allocator free/reuse/stats, threads, full dispatcher registration |
| Tensor engine | Implemented / fixture-tested (partial) | strided Tensor, views, shared storage, broadcasting, slice/select/cat/stack, in-place ops with version counters | advanced indexing, memory layout options, storage freeing |
| Creation APIs | Implemented / fixture-tested | tensor_f64/i64/bool, zeros/ones/empty/full(+like), eye, arange, linspace, logspace, rand/randn/normal/randint/bernoulli/randperm(+like) | from_file, meshgrid, full random API, PyTorch RNG stream matching |
| Elementwise operators | Implemented / fixture-tested (subset) | add/sub/mul/div/pow/floor_divide/remainder/maximum/minimum/neg/abs/exp/log/sqrt/sin/cos/tanh/relu/sigmoid/floor/ceil/round/trunc/sign/reciprocal/square/log1p/expm1/erf/clamp/eq/ne/lt/le/gt/ge | bitwise/logical ops, where, nan/isfinite, remaining unary ops |
| Reductions | Implemented / fixture-tested (subset) | sum/mean/prod (full + dim/keepdim), argmax/argmin, all/any | var/std, amin/amax, norms, logsumexp, cumsum/cumprod, median/quantile |
| Linear algebra | Implemented partial / fixture-tested | matmul (1-D/2-D/batched), mm, bmm, dot | norm/det/inv/solve/lstsq, decompositions, matrix_rank/cond |
| Other operators | Not started | — | conv/pool/pad/interpolate, sort/topk, scatter/gather/masking, unique, FFT, windows, distance |
| Dtypes | Implemented storage/encoding for non-quantized subset | bool, u8, i8/i16/i32/i64, f16/bf16/f32/f64, complex64/128; quantized codes reserved | quantized runtime, native f16/bf16/f32 kernels |
| CPU execution engine | Scalar portable fallback | scalar kernels for implemented ops | SIMD, threading, cache-aware matmul/conv, BLAS optional path/reuse |
| Dispatcher | Partial | registry keyed by (op, dtype, device, autograd-mode); creation/elementwise/reductions routed | route views/matmul/RNG/cast/extra reductions; schemas/overloads |
| Autograd (reverse) | Implemented partial / fixture + finite-diff tested | dynamic graph, first-order VJPs for implemented differentiable ops, version counters, saved-tensor modification error, no-grad via Engine.set_grad_enabled, detach | explicit seed gradient, retain/create_graph, higher-order, complex conjugate correctness, hooks, checkpointing, in-place allow/deny matrix |
| Autograd (forward/func) | Not started | — | JVP, jacrev/jacfwd, functional transforms |
| Neural networks | Not started (legacy frontend removed) | — | Module/Parameter/layers/functional/losses/initializers in Blood |
| Optimizers / schedulers | Not started (legacy frontend removed) | — | SGD/Adam/AdamW/RMSprop/Adagrad/Adadelta/Adamax/ASGD/Rprop and exact NAdam/RAdam/SparseAdam/LBFGS in Blood; all LR schedulers |
| Data subsystem | Not started | — | Dataset/IterableDataset/DataLoader/samplers/collate/wrappers/workers |
| Sparse tensors | Not started | — | COO/CSR/CSC/BSR/BSC construction, ops, autograd |
| Quantization | Not started (dtype codes reserved) | — | quantized storage, q/dq, quantized linear/conv, observers, QAT, conversion |
| AMP | Not started | — | autocast policies, GradScaler (CPU capabilities) |
| FFT / special | Not started | — | transforms/normalization/special functions |
| Distributions | Not started | — | distributions/constraints/transforms/sampling |
| Random | Independent generator unit-tested | xoshiro256** + SplitMix64 seed, uniform, normal, randint, bernoulli, randperm, tensor factories | PyTorch CPU stream matching (required by decision), Generator objects, state save/restore |
| Serialization | Not started | — | native versioned format, state_dict/optimizer/RNG/checkpoints, PyTorch-compatible interop with trust boundary |
| Distributed CPU | Not started | — | process groups, CPU transport, collectives, p2p |
| Graph systems / export / compile | Not started | — | FX-style graph, JIT CPU surface, export capture, graph optimization, CPU codegen/execution |
| Profiling / benchmarking | Not started | — | operator/memory/thread profiling, trace, benchmark suite |
| C ABI (Tier 4) | Implemented partial | 114 `bt_*` exports in `bloodtorch.ffi` cdylib; documented in ARCHITECTURE.md | published C header/reference, full API coverage, stable versioning |

## Validated behaviors

The golden-fixture test `packages/bloodtorch-fixtures/fixture_tests.blood` loads every JSON
fixture listed in `fixtures/v1/index.json` and checks native Blood results against recorded
PyTorch 2.16.0+cpu outputs (tolerances per DECISIONS.md ADR-012). Coverage includes:

- binary arithmetic/comparisons (float64, float32 promotion, int64, broadcasting),
- unary math (20 ops incl. floor/ceil/round ties-to-even/trunc/sign/reciprocal/square/log1p/
  expm1/erf), clamp,
- reductions sum/mean/prod (full/dim/keepdim), argmax/argmin, all/any,
- views reshape/transpose/permute/unsqueeze/squeeze/expand/slice/select/cat/stack/contiguous/
  clone,
- matmul/mm/bmm/dot,
- creation zeros/ones/full/eye/arange/linspace/logspace with dtypes,
- autograd forward+gradient fixtures for 13 expressions (elementwise, broadcast, matmul,
  maximum ties, activations, select, cat, permute, extended unary, clamp, floor/sign),
- four error-category fixtures (invalid reshape, invalid dimension, broadcast mismatch,
  integer requires-grad).

Blood tests (48 total) additionally cover core types/promotion/encoding, dispatch key
specificity, in-place aliasing/version guards, RNG determinism/statistics, and feature probes.

## Explicit exclusions (documented in NON_GOALS.md)

- Accelerator-only APIs (CUDA/ROCm/HIP/MPS/XPU/MTIA/NCCL/cuDNN/etc.): out of scope; device and
  dispatch abstractions remain in place.
- Private/undocumented symbols (leading underscore, imported typing/stdlib artifacts,
  callables absent from the official docs inventory, module `__all__`, and docstring): excluded
  from completion counts (`kind=private`).
- Bit-identical floating-point results across kernel orders: tolerances apply.
- Third-party domain packages (vision/audio) and scripting-language bindings: out of scope.

## Known gaps to complete

1. Remaining Tier 1 operator inventory (851 researched), advanced indexing, sorting/topk, full
   reductions/linalg basics, logical/bitwise ops, error-path/edge-case promotion matrices.
2. Tier 2 neural networks, optimizers, schedulers, losses, data, serialization in Blood.
3. Tier 3 linalg/FFT/special/sparse/quantization/AMP/distributed/JIT/export/compile/profiler.
4. PyTorch CPU RNG stream matching with fixtures.
5. SIMD/threaded kernels and metadata-clone-free dispatch hot paths; measure performance.
6. Promote symbols from `differential-tested` to `fully-validated` with edge/error coverage.

## Generated inventory summary

<!-- BEGIN INVENTORY STATUS -->
# Compatibility Status Summary

Generated from `compat/inventory.csv` by `tools/inventory/summarize.blood`.

- Total inventory rows: **1979**
- Counted CPU public symbols (tiers 1-3): **1813**
- Excluded rows: **166** (private/undocumented: 150, accelerator-only: 16)

## By tier and status (counted CPU public symbols)

| Tier | Total | not-researched | researched | designed | implemented | unit-tested | differential-tested | fully-validated | excluded | Done (implemented+) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 950 | 0 | 851 | 0 | 0 | 40 | 59 | 0 | 0 | 99 |
| 2 | 452 | 0 | 452 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3 | 411 | 0 | 411 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## By module (counted CPU public symbols)

| Module | Total | Researched | Unit tested | Differential tested | Other done |
|---|---|---|---|---|---|
| torch | 979 | 880 | 40 | 59 | 0 |
| torch.autograd | 35 | 35 | 0 | 0 | 0 |
| torch.distributed | 102 | 102 | 0 | 0 | 0 |
| torch.export | 28 | 28 | 0 | 0 | 0 |
| torch.fft | 26 | 26 | 0 | 0 | 0 |
| torch.jit | 28 | 28 | 0 | 0 | 0 |
| torch.linalg | 45 | 45 | 0 | 0 | 0 |
| torch.nn | 178 | 178 | 0 | 0 | 0 |
| torch.nn.functional | 155 | 155 | 0 | 0 | 0 |
| torch.optim | 21 | 21 | 0 | 0 | 0 |
| torch.optim.lr_scheduler | 18 | 18 | 0 | 0 | 0 |
| torch.quantization | 89 | 89 | 0 | 0 | 0 |
| torch.sparse | 14 | 14 | 0 | 0 | 0 |
| torch.special | 59 | 59 | 0 | 0 | 0 |
| torch.utils.data | 36 | 36 | 0 | 0 | 0 |

Status ladder: not-researched -> researched -> designed -> implemented -> unit-tested -> differential-tested -> fully-validated, or excluded.
<!-- END INVENTORY STATUS -->
