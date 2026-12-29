# BloodTorch Progress

Updated: 2026-12-29. This file is the session handoff record. Keep it accurate.

## Current milestone

**Milestone 0.1 — foundational vertical slice:** complete and working.
`(x * x).sum().backward()` produces `[2, 4, 6]` through the native Blood engine both from the
native Blood API (`blood run main`) and through the Python frontend
(`examples/autograd_vertical.py`). A two-layer MLP trains through `nn`/`optim` on the Blood
runtime (`examples/train_mlp.py`).

## Completed

- Blood skill reviewed (toolchain 0.0.26 at `~/.blood/toolchains/v0.0.26/share/skill`), toolchain
  pinned in `package.blood`.
- Reference PyTorch 2.16.0+cpu installed in `.venv`; API/operator inventory extracted to
  `tools/compatibility/pytorch_2.16.0.json` (4,413 schemas, 1,189 CPU dispatch entries).
- Core: DType inventory + promotion, Device, BtError, raw LE encoding (ints/uints/f32/f64/f16/
  bf16/complex), shapes/strides/broadcast/normalize/contiguity.
- Storage/Engine: storage arena, tensor metadata table, creation APIs, read/write helpers,
  views, tensor id registry, detach, requires_grad, grad mode, zero_grad.
- Operators: elementwise binary/unary/comparison (float/int/bool/complex paths), reductions
  (sum/mean/prod, dims/keepdim, reduction dtype rules), views/copies (reshape, transpose/t,
  permute, unsqueeze, squeeze, squeeze_dim, expand, slice, select, cat, contiguous, clone),
  matmul/mm/bmm/dot (1-D, 2-D, batched broadcast), cast.
- Autograd: graph nodes/OpKinds, first-order VJPs for all implemented differentiable ops,
  broadcast sum_to, topological backward, leaf accumulation, no_grad/detach, finite-diff and
  PyTorch differential checks.
- RNG: xoshiro256** + SplitMix64 seed, uniform/normal(Box-Muller)/integer rejection/randint/
  bernoulli/randperm + tensor constructors; statistical and determinism tests.
- C ABI: `ffi/abi.blood`, generated `ffi/ops.blood` via `tools/codegen/gen_ffi.py`,
  `ffi/random.blood`; `std.hot` shared Engine handle; status codes; scalar out params; slice I/O.
- Python frontend (`python/bloodtorch`): ctypes native binding, dtype objects with PyTorch
  aliases, Tensor wrapper (metadata, views, indexing, arithmetic/comparison operators, reductions,
  cast, item/tolist/numpy copy, backward/grad), creation/factory module functions, normal
  distribution helpers, `autograd` grad-mode contexts, `nn` module system/layers/losses,
  `optim` optimizers.
- Examples: `examples/autograd_vertical.py`, `examples/train_linear.py`,
  `examples/train_mlp.py`; native `main.blood` demo.
- Documentation set: README, ARCHITECTURE, ROADMAP, PROGRESS, DECISIONS, COMPATIBILITY,
  CONTRIBUTING, CHANGELOG, LICENSE, CLAUDE.md.

## Test status (verified 2026-12-29)

- `blood check`: ok.
- `blood test`: 29 tests, 29 passed, 0 failed.
- `PYTHONPATH=python .venv/bin/python -m unittest discover -s tests/python`: 23 tests passed.
- `PYTHONPATH=python .venv/bin/python tests/compatibility/diff_core.py`: 274 differential checks,
  0 failures against PyTorch 2.16.0+cpu.
- `blood lint`: no errors; reports 95 non-blocking `needless_clone` advice items (mostly
  `Vec` clones passed to constructors in hot kernels). Cleanup backlog.

## Known limitations / failure points (not hidden)

- No in-place tensor mutation; tensors are immutable after creation (views share storage for
  reads; autograd saved tensors rely on immutability).
- Storage is never freed per tensor; everything lives until Engine drop. No memory reuse.
- Autograd is first-order only; no explicit seed gradient argument, `retain_graph`,
  `create_graph`, hooks, forward-mode, higher-order, or `torch.func`.
- Complex autograd uses non-conjugate calculus (not PyTorch-conjugate-correct); complex
  `item`/`tolist`/numpy limited; complex pow/exp formulas basic.
- Floating kernels accumulate in f64 then cast to the output dtype; results match PyTorch within
  tolerance but are not bit-identical for f32/f16/bf16. f16/bf16 and quantized storage exist but
  arithmetic support for quantized dtypes is intentionally rejected.
- Python frontend indexing supports ints/slices/None sequentially; no advanced indexing, no
  boolean/index tensor indexing, no strided slice indexing through `__getitem__` with step != 1
  (the native `slice` op supports positive step).
- Python `nn`: no Conv/RNN/Transformer/Normalization modules, no hooks, Dropout padding index not
  applied, Bilinear implemented with Python output-dim loop, GELU erf branch falls back to tanh
  approximation because `erf` is not yet exposed in the Blood API/Python wrapper.
- Python `optim`: NAdam/RAdam currently inherit Adam step (not their exact algorithms); SparseAdam
  inherits Adam; LBFGS raises NotImplementedError; ASGD simplified; Rprop update formula needs
  audit; state_dict serialization of optimizer state returns live tensors, not deep copies.
- Python packaging not installed via pyproject yet; frontend uses `PYTHONPATH=python` and
  `BLOODTORCH_LIB`/`build/libbloodtorch.so` discovery.
- No native Blood `nn`/`optim`; those live in Python orchestration over native ops.
- No serialization, sparse, quantization runtime, AMP, FFT, distributions, data loader,
  distributed, FX/export/compiler, profiler; see ROADMAP/COMPATIBILITY.
- Kernels are scalar; no SIMD/parallel acceleration or benchmarks yet.

## Next implementation tasks (in order)

1. Fix `blood lint` advice: remove needless `Vec` clones in engine kernels (verify ownership
   constraints with `blood check` after each file).
2. Add native in-place tensor updates and storage version counters (or copy-on-save autograd) to
   unlock `Tensor.copy_`, `zero_`, optimizers updating parameters in place, and view mutation.
3. Expand operator inventory: argmax/argmin, amin/amax, var/std, norms, logsumexp, cumsum/cumprod,
   sort/topk, gather/scatter/index_select/advanced indexing, logical/bitwise ops, where, clamp,
   masked_fill, einsum, conv2d/pooling/pad.
4. Implement linalg: svd, qr, cholesky, inverse, det, solve, lstsq, matrix_rank, eigh/eigvals,
   norms, condition number (with differential tests).
5. Implement FFT/special/distributions Basic APIs and add missing RNG APIs (generators, state
   save/restore, randn/rand integer variants).
6. Serialization subsystem (safe native format + PyTorch checkpoint interop for state_dicts) and
   `Tensor.save/load`, optimizer state deep copy.
7. Data loading (Dataset/DataLoader/samplers/collate, then multiprocessing workers).
8. Sparse tensors (COO first, then CSR/CSC/BSR/BSC) and quantization subsystem.
9. Forward-mode + higher-order autograd, custom Function, hooks, checkpointing; complex autograd
   conjugate correctness.
10. CPU performance phase: typed kernels, SIMD, threading, benchmark harness vs pinned PyTorch.
11. Python packaging (`pyproject.toml`), C header emission, NumPy zero-copy/shared memory where
    safe.
12. Native Blood `nn`/`optim` implementation to mirror Python frontend semantics.
