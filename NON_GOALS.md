# Non-Goals and Explicit Exclusions

These items are intentionally out of scope for the current CPU-first program, or excluded from
completion counts with documented reasons. They are also tagged in `compat/inventory.csv`
(`cpu_supported=false`, notes `accelerator-only`, or `kind=private`).

1. **Accelerator-only APIs** — CUDA, ROCm/HIP, MPS, XPU, MTIA, NCCL, cuDNN, cuBLAS, cuFFT,
   Triton/flash-attention integrations and other GPU-only symbols. Reason: first release is
   CPU-only; device/dispatch abstractions are designed for later backends but no fake
   implementations are shipped. (`status=excluded`, `cpu_supported=false`.)
2. **Private / undocumented symbols** — names starting with `_`, imported typing/stdlib
   artifacts, and callables/classes absent from the official Sphinx inventory
   (`compat/pytorch_2.16_objects.inv`), module `__all__`, and their own docstring. Reason: not
   part of the documented public API; excluded from completion counts (`kind=private`).
3. **Bit-identical floating-point results** — BloodTorch uses its own kernel order and computes
   floating kernels in f64 before casting; tolerances (see DECISIONS.md) apply. Exact bitwise
   equality with PyTorch or specific SIMD library outputs is not a goal.
4. **Bit-identical RNG streams** — BloodTorch implements an independent xoshiro256** generator;
   reproducibility within BloodTorch is guaranteed, matching PyTorch's MT19937 stream is not a
   goal.
5. **Using PyTorch/ATen/LibTorch as a runtime dependency** — forbidden; the pinned PyTorch CPU
   build is used only in an external fixture-generation environment, never shipped.
6. **Full LibTorch C++ frontend** — only a thin optional C ABI interop layer is planned (Tier 4);
   no computation moved into C++.
7. **Deprecated/removed APIs not present in the pinned reference** — only the pinned PyTorch
   2.16.0 public surface is inventoried. Deprecated symbols present in the reference are marked
   `deprecated=true` in inventory and scheduled after non-deprecated equivalents.
8. **Python bindings and Python runtime computation are excluded from this repository.**
9. **Third-party BLAS as a required dependency** — optional acceleration providers may be added
   later, but BloodTorch must retain complete native Blood fallback kernels.

Domain libraries (torchvision/torchaudio equivalents) are Tier 4 and deferred until core
stability; they will be separate packages.

## Deliberate repository exception

`tools/bench/pytorch_bench.py` is the sole exception to the Blood-only repository rule. It
exists only to measure PyTorch 2.16.0+cpu reference timings for benchmark comparison; it is not
library code, is never imported by BloodTorch, and no fixture, inventory, or library logic
depends on it.
