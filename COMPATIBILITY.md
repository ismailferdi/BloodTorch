# BloodTorch Compatibility Matrix

Reference: **PyTorch 2.16.0** (CPU), release 2026-12-17, upstream revision
`3136e671b6655d0fc6b0ac390914ce030fdb473c` (see `tools/compatibility/pytorch_2.16.0.json`, extracted
from the installed `torch 2.16.0+cpu` reference).

Statuses: Not researched · Researched · Designed · Implemented · Unit tested · Differential
tested · Fully validated · Explicitly excluded.

A function with the right name is **not** marked implemented until it performs real native
computation and has tests. Native Blood API and Python frontend statuses are called out
separately where they differ.

## Inventory summary (extracted from reference)

- Public names per module (from `dir()` excluding `_`): torch 1,030; nn 182; nn.functional 166;
  optim 21; optim.lr_scheduler 37; linalg 45; fft 26; special 60; autograd 45; func 15;
  distributions 114; utils.data 36; sparse 30; ao.quantization 160; amp 7; distributed 124;
  fx 28; export 40; compiler 44; profiler 24; testing 4; serialization 69; random 13;
  backends 16; onnx 25; utils.benchmark 25.
- Operator schemas: 4,413 `aten`/other schemas (`torch._C._jit_get_all_schemas`).
- CPU dispatch registrations: 1,189 entries for dispatch key `CPU`.
- The full name lists and schema strings are in the machine-readable JSON catalog.

## Subsystem status

| Subsystem | Status | Implemented now | Major gaps |
|---|---|---|---|
| c10 equivalent | Implemented / unit + differential tested (partial scope) | DType inventory, promotion, Device(CPU), BtError, encoding, storage arena | allocator stats/reuse/free, threads, dispatcher registry/schemas, full type utilities |
| Tensor engine (ATen metadata) | Implemented / unit + differential tested (partial) | strided Tensor, views, shared storage, broadcasting, indexing via slice/select, shape ops, cat | in-place mutation, advanced indexing, memory layout options, storage freeing |
| Creation APIs | Implemented / unit + differential tested | tensor, tensor_*, zeros/ones/empty/full(+like), eye, arange, linspace, logspace, rand/randn/normal/randint/bernoulli/randperm(+like) | from_numpy/from_file, meshgrid, full random constructors, torch.tensor edge dtype inference, quantized creators |
| Elementwise operators | Implemented / differential tested | add/sub/mul/div/pow/floor_divide/remainder/maximum/minimum/neg/abs/exp/log/sqrt/sin/cos/tanh/relu/sigmoid/eq/ne/lt/le/gt/ge (float/int/bool/complex basics) | bitwise/logical ops, clamp, where, erf, floor/ceil/round, reciprocal, square, log1p/expm1, full unary set |
| Reductions | Implemented / differential tested | sum/mean/prod (full, dim/keepdim combos, dtype rules) | var/std, amin/amax, argmax/argmin, norms, logsumexp, cumsum/cumprod, all/any |
| Linear algebra | Implemented partial / differential tested | matmul (1-D/2-D/batched broadcast), mm, bmm, dot | decompositions (SVD/QR/Cholesky/Eigh), solve/inv/det/lstsq, matrix ranks, norms, cond |
| Other operators | Not started | — | conv/pool/pad/interpolate, sort/topk, scatter/gather/masking, unique, FFT, windows, distance |
| Dtypes | Implemented storage/encoding; arithmetic for non-quantized subset | bool, u8, i8/i16/i32/i64, f16, bf16, f32, f64, complex64/128; quantized enum codes only | quantized arithmetic/storage metadata, bf16/f16 arithmetic precision matching (compute in f64), f16/bf16 native kernels |
| CPU execution engine | Implemented scalar portable fallback | scalar kernels for all listed operators | SIMD (SSE/AVX/AVX2/AVX-512/NEON), runtime feature dispatch, threading, cache-aware matmul/conv, BLAS optional path/reuse |
| Dispatcher | Not started (direct Engine methods for now) | — | typed schemas, overload registration, kernel selection, metadata |
| Autograd (reverse) | Implemented partial / finite-diff + differential tested | dynamic graph, first-order VJPs for implemented ops, broadcast reduction, accumulation, no_grad/detach | explicit seed grad, retain/create_graph, higher-order, complex conjugate correctness, in-place restrictions, hooks, checkpointing |
| Autograd (forward/func) | Not started | — | JVP, vmap, jacrev/jacfwd, functional transforms |
| Neural networks (Python frontend) | Implemented partial / unit + integration tested | Module/Parameter/buffers/state_dict/train-eval/traversal, Sequential/ModuleList/ModuleDict/ParameterList/ParameterDict, Linear, Bilinear, activations, dropout, Embedding, Flatten/Unflatten, losses | Conv/RNN/Transformer/Attention/Norm/adaptive pooling/upsampling/pixel shuffle/lazy/sparse/quantized modules, hooks, module-level device/dtype conversion |
| Neural networks (native Blood) | Not started (Python orchestrates native ops) | — | native module/layer system |
| nn.functional | Implemented partial | linear, relu/sigmoid/tanh/leaky_relu/elu/gelu, softmax/log_softmax, mse/l1/smooth_l1/cross_entropy/nll/bce/kl | full documented functional surface |
| Loss functions | Implemented partial / differential-tested CE/MSE-like via ops | MSE, L1, SmoothL1, CrossEntropy, NLL, BCE, KL modules/functions, reductions none/mean/sum | weights, label smoothing, ignore_index, Huber, margin/triplet/cosine/embedding/Poisson/NLL variants |
| Optimizers (Python) | Implemented partial / integration tested | SGD, Adam, AdamW (core variants with param groups/state), RMSprop, Adagrad, Adadelta, Adamax, ASGD, Rprop; NAdam/RAdam/SparseAdam inherit Adam step; LBFGS raises NotImplementedError | exact NAdam/RAdam/SparseAdam/LBFGS/ASGD semantics, closures/maximize everywhere, foreach/fused, optimizer state deep serialization |
| LR schedulers | Not started | — | all schedulers |
| Data subsystem | Not started | — | Dataset/IterableDataset/DataLoader/samplers/collate/wrappers/multiprocessing/prefetch/reproducibility |
| Sparse tensors | Not started | — | COO/CSR/CSC/BSR/BSC construction, ops, autograd |
| Quantization | Not started (dtype codes reserved) | — | quantized storage, q/dq, quantized linear/conv, observers, fake quant, QAT, conversion |
| AMP | Not started | — | autocast policies, GradScaler (CPU capabilities) |
| FFT | Not started | — | rfft/fft/ifft variants/normalization |
| Special functions | Not started (basic math only) | — | torch.special full inventory |
| Distributions | Not started | — | distributions/constraints/transforms/sampling/log_prob |
| Random | Implemented independent RNG / unit + statistical tests | xoshiro256** seeded, uniform, normal, randint, bernoulli, randperm, tensor factories | PyTorch bitstream compatibility not targeted, Generator objects, state save/restore, full random API |
| Serialization | Not started | — | native safe format, state_dict/optimizer/RNG/checkpoint, PyTorch checkpoint interop with trust boundary |
| Distributed CPU | Not started | — | process groups, CPU backend, collectives, p2p, init/rank/world |
| Graph systems (fx/jit) | Not started | — | graph representation/nodes/transforms/graphmodule/tracing/JIT CPU surface |
| Export / Compiler | Not started | — | export capture, graph optimization, kernel fusion, memory planning, CPU codegen/execution, cache/diagnostics |
| Profiling / benchmarking | Not started | — | operator/memory/thread profiling, trace, benchmark utilities, reports |
| Testing utilities | Not started | — | torch.testing/assert_close/gradient checks etc. (internal tests exist) |
| Python frontend | Implemented partial | ctypes bridge, dtype objects/aliases, Tensor API subset, factory functions, autograd contexts, nn/optim partial | full module organization (func/utils/distributed/fft/linalg/sparse/distributions/serialization/compiler/profiler), NumPy zero-copy, packaging |
| C ABI | Implemented partial | cdylib with exported bt_* handles/ops; status codes | published header, stability/versioning doc, C++/LibTorch thin interop layer |

## Validated behaviors (differential tests vs PyTorch 2.16.0)

`tests/compatibility/diff_core.py` currently checks 274 cases with 0 failures:

- Full dtype promotion table across 12 non-quantized dtypes (144 pairs).
- Creation: zeros/ones/full/eye/arange (asc/desc)/linspace/logspace, dtype/shape/values.
- Binary float32/float64: add/sub/mul/div/maximum/minimum/remainder/floor_divide and pow
  (positive bases), broadcasting.
- Binary int64: add/sub/mul/floor_divide/remainder/maximum/minimum; true division dtype/value.
- Unary float64: neg/abs/exp/log/sqrt/sin/cos/tanh/relu/sigmoid; int abs/neg.
- Reductions float32/float64/int64/bool: sum/mean/prod, dim 0/1/-1, keepdim both.
- Views/copies: reshape/transpose/permute/unsqueeze/squeeze/contiguous/clone/expand, slice,
  select, narrow, cat, stack (values; strides for reshape/transpose/permute/unsqueeze).
- Matmul: 2-D, rectangular, vec·vec, mat·vec, vec·mat, batched.
- Autograd: elementwise composite, exp/log, pow, broadcast, matmul, maximum (ties), activation
  chain, slice/select backward, cat, reshape/transpose/permute/unsqueeze backward.

Python-side unit tests (23) additionally cover creation/inference, casting, indexing, cat/stack/
chunk/split, linear algebra, autograd accumulation/no_grad/detach/finite differences, a training
step, nn/optim integration, state_dict round trip, Embedding/Dropout.

## Explicit exclusions (first release / current scope)

- CUDA, ROCm, MPS and other accelerator backends: out of scope for the CPU-first release; no
  fake implementations.
- Private/undocumented APIs and internal implementation details are not compatibility targets.
- PyTorch C++ LibTorch full API: only a thin (planned) interop layer; no computation moved to C++.
- Bit-identical floating-point reducibility to PyTorch's kernel order is not guaranteed;
  tolerances apply (f32 rtol/atol in tests, f64 ~1e-9/1e-12).

## Known behavioral gaps to resolve

1. Complex autograd is algebraically implemented but not conjugate-Wirtinger-correct like
   PyTorch; complex reductions/order comparisons limited.
2. f16/bf16/f32 computation accumulates in f64 before casting.
3. Integer pow with negative exponent currently raises `InvalidArgument`; PyTorch returns
   truncated/saturated results in some cases — align after differential edge-case tests.
4. Floor-divide gradient returns zeros (matches PyTorch for ordinary differentiable float cases
   to verify edge cases); remainder gradient implemented for a/b.
5. No in-place ops; many PyTorch modules/optimizers rely on them (Python frontend reassigns
   parameter tensor ids instead).
6. No memory freeing per tensor; Engine lifetime owns storage.
7. Python `Tensor.__repr__` is simplified; complex extraction unsupported; `numpy()` copies.

Update this file and PROGRESS.md whenever compatibility status changes; never mark a subsystem
validated without passing tests.

## Generated inventory summary

<!-- BEGIN INVENTORY STATUS -->
# Compatibility Status Summary

Generated from `compat/inventory.csv` by `tools/inventory/summarize.py`.

- Total inventory rows: **1979**
- Counted CPU public symbols (tiers 1-3): **1813**
- Excluded rows: **166** (private/undocumented: 150, accelerator-only: 16)

## By tier and status (counted CPU public symbols)

| Tier | Total | not-researched | researched | designed | implemented | unit-tested | differential-tested | fully-validated | excluded | Done (implemented+) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 950 | 0 | 860 | 0 | 0 | 46 | 44 | 0 | 0 | 90 |
| 2 | 452 | 0 | 384 | 1 | 3 | 64 | 0 | 0 | 0 | 67 |
| 3 | 411 | 0 | 411 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## By module (counted CPU public symbols)

| Module | Total | Researched | Unit tested | Differential tested | Other done |
|---|---|---|---|---|---|
| torch | 979 | 886 | 49 | 44 | 0 |
| torch.autograd | 35 | 29 | 6 | 0 | 0 |
| torch.distributed | 102 | 102 | 0 | 0 | 0 |
| torch.export | 28 | 28 | 0 | 0 | 0 |
| torch.fft | 26 | 26 | 0 | 0 | 0 |
| torch.jit | 28 | 28 | 0 | 0 | 0 |
| torch.linalg | 45 | 45 | 0 | 0 | 0 |
| torch.nn | 178 | 149 | 29 | 0 | 0 |
| torch.nn.functional | 155 | 139 | 16 | 0 | 0 |
| torch.optim | 21 | 7 | 10 | 0 | 3 |
| torch.optim.lr_scheduler | 18 | 18 | 0 | 0 | 0 |
| torch.quantization | 89 | 89 | 0 | 0 | 0 |
| torch.sparse | 14 | 14 | 0 | 0 | 0 |
| torch.special | 59 | 59 | 0 | 0 | 0 |
| torch.utils.data | 36 | 36 | 0 | 0 | 0 |

Status ladder: not-researched -> researched -> designed -> implemented -> unit-tested -> differential-tested -> fully-validated, or excluded.
<!-- END INVENTORY STATUS -->
