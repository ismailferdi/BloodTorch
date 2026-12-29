# BloodTorch Roadmap

Phases follow the project brief. Each subsystem lists its completion definition: an item is
complete only when its APIs exist, are implemented with native Blood computation (except the
allowed thin frontends), and pass unit + numerical + differential tests where applicable.
Status as of 2026-12-29.

Legend: `[ ]` not started, `[~]` partial/early, `[x]` complete for CPU scope.

## Phase 0 — Research and project establishment  [~]
- [x] Read the official Blood skill (v0.0.26 snapshot and references) and verify toolchain.
- [x] Pin Blood toolchain `0.0.26` in `package.blood`.
- [x] Select reference PyTorch `2.16.0` (CPU, git `3136e671b6655d0fc6b0ac390914ce030fdb473c`,
  released 2026-12-17) and extract a machine-readable API/operator inventory
  (`tools/compatibility/pytorch_2.16.0.json`: 4,413 schemas, 1,189 CPU dispatch registrations).
- [x] Establish repository structure, documentation set, codegen script, test suites.
- [x] Optional differential environment against pinned PyTorch CPU.
- [ ] Complete per-API compatibility matrix population for every public API (initial subsystem
  matrix exists in `COMPATIBILITY.md`; full name-by-name statuses remain to be filled as
  subsystems land).

## Phase 1 — Foundational runtime  [~]
- [x] DType enum (bool, signed/unsigned ints, f16, bf16, f32, f64, complex64/128, quantized codes).
- [x] PyTorch type promotion (differentially verified for all non-quantized pairs).
- [x] Device abstraction (CPU; future-ready enum).
- [x] Raw byte storage, little-endian encode/decode (integers, floats, f16/bf16, complex).
- [x] Shapes, strides, broadcasting, contiguity, dimension normalization.
- [x] Tensor metadata and shared-storage views.
- [x] Engine-owned storage arena and tensor table.
- [x] Errors (`BtError`) and creation factories (zeros/ones/full/empty/eye/arange/linspace/logspace).
- [x] Independent RNG (xoshiro256**, normal, integer, permutation, bernoulli).
- [ ] Per-tensor storage lifetime/freeing, allocator reuse, memory statistics.
- [ ] Thread pool, atomics integration, CPU capability-aware dispatch (runtime probes exist in std).
- [ ] Dispatcher/operator registry with schemas and overloads.

## Phase 2 — Mathematical engine  [~]
- [x] Elementwise arithmetic, comparisons, unary math (set listed in README).
- [x] Full and dimension reductions sum/mean/prod.
- [x] Views: reshape/transpose/permute/unsqueeze/squeeze/expand/slice/select/cat; clone/contiguous.
- [x] Matmul (1-D/2-D/batched broadcast), mm, bmm, dot.
- [x] Dtype casting.
- [ ] Complete operator inventory: advanced indexing (gather/scatter/masking, index_select),
  logical/bitwise ops, cumulative ops, var/std/norm/logsumexp/amin/amax/argmax/argmin/median/
  topk/sort/unique/histogram, einsum, conv/pool/pad/interpolate, FFT, window functions, etc.
- [ ] Complete complex operation surface (beyond basic arithmetic/unary).
- [ ] Full special math surface (`torch.special`).
- [ ] Linear algebra decompositions/solvers/eig/SVD/QR/Cholesky/lstsq/cholesky/norm/cond.
- [ ] Advanced indexing, in-place ops, aliasing/version counters.

## Phase 3 — CPU acceleration  [ ]
- [ ] Typed/SIMD kernels (SSE/AVX/AVX-512/NEON) with runtime detection and scalar fallback.
- [ ] Multithreaded parallel elementwise/reductions/matmul (std.tasks PoolTasks).
- [ ] Cache-aware matmul/convolution; optional BLAS acceleration path.
- [ ] Benchmark harness comparing against pinned PyTorch CPU with documented machine/settings.
- [ ] Performance regression gates.

## Phase 4 — Autograd  [~]
- [x] Dynamic reverse-mode graph, first-order VJPs for all implemented differentiable ops.
- [x] Broadcasting gradient reduction, multiple-path accumulation, grad mode, detach.
- [x] Finite-difference and PyTorch differential gradient tests.
- [ ] Explicit seed gradient, retain_graph, create_graph, higher-order differentiation.
- [ ] Forward-mode/JVP, torch.func transforms (vmap/grad/jacrev/jacfwd).
- [ ] Hooks, saved-tensor hooks, custom autograd.Function, checkpointing.
- [ ] Conjugate-aware complex autograd; in-place operation restrictions.
- [ ] Gradient transforms and full `torch.autograd` / `torch.func` surfaces.

## Phase 5 — Neural networks  [~]
- [ ] Blood-native `nn`: Module/Parameter/buffers/state_dict/parameters/module traversal/
  train-eval, Sequential/ModuleList/ModuleDict/ParameterList/ParameterDict, Linear, Bilinear,
  activations, dropout, Embedding, Flatten/Unflatten, loss modules (legacy frontend
  implementation removed in complete-v1 Step 1).
- [ ] Blood-native `nn.functional`: linear, activations, softmax/log_softmax, MSE/L1/SmoothL1/
  CE/NLL/BCE/KL losses.
- [ ] Complete Blood-native `nn` package (module system and layers in Blood).
- [ ] Conv1d/2d/3d, transposed conv, unfold/fold, pooling/adaptive pooling/padding, upsampling/
  pixel shuffle, ChannelShuffle, RNN/LSTM/GRU, MultiheadAttention, Transformer layers,
  BatchNorm/LayerNorm/GroupNorm/InstanceNorm/LocalResponseNorm/RMSNorm, PReLU/ELU/Mish/etc,
  sparse/quantized modules, lazy modules, hooks.

## Phase 6 — Training framework  [~]
- [ ] Blood-native `optim`: SGD (momentum/dampening/nesterov/weight_decay), Adam, AdamW,
  RMSprop, Adagrad, Adadelta, Adamax, ASGD, Rprop; param groups; state tracking; state_dict
  skeleton (legacy frontend implementation removed in complete-v1 Step 1).
- [ ] Blood-native schedulers: not yet implemented.
- [ ] Blood-native loss functions (functional + module wrappers listed above).
- [ ] Native Blood optimizers and full optimizer/scheduler semantics (closures, maximize,
  complex/float16 states, AMSGrad, foreach/fused, exact NAdam/RAdam/SparseAdam algorithms,
  LBFGS two-loop recursion; ASGD and Rprop previously verified against oracle reference values
  in the removed frontend).
- [ ] LR schedulers: StepLR/MultiStep/Exponential/Cosine/WarmRestarts/ReduceLROnPlateau/
  OneCycle/Cyclic/Lambda/Sequential/Chained/Warmup.
- [ ] Data subsystem: Dataset/IterableDataset/DataLoader/samplers/collate/wrappers/workers/
  multiprocessing/prefetching/reproducibility/error propagation.
- [ ] DistributedSampler and training helpers.

## Phase 7 — Advanced computation  [ ]
- [ ] Sparse tensors (COO/CSR/CSC/BSR/BSC construction, ops, conversions, autograd).
- [ ] Quantization (dtypes storage, quantize/dequantize, quantized linear/conv, observers,
  fake quantization, QAT, conversion, serialization).
- [ ] Automatic mixed precision (`torch.amp.autocast`, policies, GradScaler where applicable).
- [ ] FFT forward/inverse transforms and normalization.
- [ ] Special functions.
- [ ] Distributions + constraints/transforms/sampling/log_prob/entropy/KL.
- [ ] Extended random (full torch.random API, generator objects, state save/restore).

## Phase 8 — Persistence and distribution  [~]
- [x] RNG state is deterministic per engine (seed API); save/restore state API pending.
- [ ] Serialization: native format (versioned, safe), tensor/state_dict/optimizer/RNG/checkpoint
  save/load, partial loading, map-location semantics, PyTorch checkpoint interoperability with
  documented trust boundary.
- [ ] Multiprocessing data loading.
- [ ] Distributed CPU training: process groups, CPU backend, broadcast/reduce/allreduce/
  allgather/reduce-scatter/p2p/barrier/init/rank/world_size/error handling.

## Phase 9 — Graphs and compiler  [ ]
- [ ] `torch.fx`-style graph representation/nodes/transformations/graph module/tracing.
- [ ] `torch.jit` CPU surface study/implementation where applicable.
- [ ] `torch.export` and `torch.compiler`-compatible tracing/capture.
- [ ] Compilation: shape/type reasoning, constant folding, DCE, CSE, fusion, memory planning,
  scheduling, specialization, native execution strategy/codegen, caching, diagnostics.

## Phase 10 — Public interfaces  [~]
- [x] Native Blood API (Engine methods, module namespaces).
- [x] Native Blood API + C ABI exports (`bloodtorch.ffi` cdylib, 114 `bt_*` exports) with
  status/error propagation.
- [ ] C ABI export header emission (`--emit-header`; header not yet shipped).
- [ ] Complete Blood-native module organization for all documented submodules (`autograd`,
  `func`, `nn`, `optim`, `utils`, `distributed`, `fft`, `linalg`, `sparse`, `distributions`,
  `serialization`, `compiler`, `profiler`).
- [ ] Packaging of the Blood workspace and C ABI library.
- [ ] C ABI API reference and C++/LibTorch interoperability layer (thin; no computation in C++).
- [ ] Foreign array interoperability (zero-copy where safe).

## Phase 11 — Compatibility and stabilization  [~]
- [x] Golden-fixture verification (112 fixtures in `fixtures/v1/` matching PyTorch 2.16.0+cpu; `blood test`).
- [ ] Comprehensive differential suite across full CPU operator/module surface.
- [ ] Resolve behavioral differences and document every known limitation.
- [ ] Performance benchmarks and optimization pass with reproducible reports.
- [ ] Release checklist and final validation.
