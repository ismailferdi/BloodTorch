# Changelog

## 0.1.0 — 2026-12-29 (development vertical slice, pre-alpha)

### Added
- Blood workspace package (`package.blood`, toolchain pinned to Blood 0.0.26) with native core:
  - DType inventory and PyTorch-compatible type promotion; Device(CPU); BtError.
  - Raw little-endian encoding for integers, floats, f16/bf16, complex.
  - Shapes, strides, broadcasting, contiguity and dimension utilities.
  - Engine-owned storage arena and tensor metadata views.
  - Creation factories: tensor_f64/i64/bool, zeros/ones/empty/full, *_like, eye, arange,
    linspace, logspace.
  - Elementwise binary/unary/comparison ops, reductions (sum/mean/prod with dim/keepdim),
    views/copies (reshape, transpose/t, permute, squeeze/unsqueeze, expand, slice, select, cat,
    contiguous, clone), matmul/mm/bmm/dot, dtype casting.
  - Reverse-mode autograd with first-order VJPs for implemented differentiable ops, broadcast
    gradient reduction, leaf gradient accumulation, no_grad/detach, finite-difference tests.
  - Independent RNG: xoshiro256** + SplitMix64 seeding, uniform/normal/integer/permutation/
    bernoulli sampling and random tensor constructors.
- C ABI cdylib (`ffi/abi.blood`, `ffi/random.blood`, generated `ffi/ops.blood` via
  `tools/codegen/gen_ffi.py`) using `std.hot` Engine handles and status codes.
- Python frontend (`python/bloodtorch`) via ctypes: dtype objects/aliases, Tensor wrapper with
  views/indexing/operators/reductions/autograd, factory functions, grad-mode contexts, `nn`
  module system/layers/losses, `optim` (SGD, Adam, AdamW, RMSprop, Adagrad, Adadelta, Adamax,
  ASGD, Rprop), examples and 23 unit/integration tests.
- Differential test harness comparing 274 cases against PyTorch 2.16.0+cpu (0 failures).
- PyTorch 2.16.0 API/operator inventory extraction tool and JSON catalog
  (`tools/compatibility/extract_inventory.py`, `pytorch_2.16.0.json`).
- Project documentation: README, ARCHITECTURE, ROADMAP, PROGRESS, DECISIONS, COMPATIBILITY,
  CONTRIBUTING, CHANGELOG, CLAUDE.md.

### Known limitations
- Pre-alpha: incomplete PyTorch surface; no serialization/sparse/quantization/AMP/FFT/
  distributions/data/distributed/FX/export/compile/profiler; no in-place ops or per-tensor
  memory freeing; scalar kernels only; first-order autograd only. See `PROGRESS.md`.
