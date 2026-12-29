# BloodTorch

**BloodTorch** is an independent, CPU-first rewrite of the PyTorch framework in the
[Blood](https://blood-lang.org/) programming language. The computational core — tensor storage,
strided views, kernels, autograd, neural-network operations and the runtime — is implemented in
Blood. Python is a thin frontend over a C ABI; it never implements tensor math.

> **Status: pre-alpha / work in progress.** BloodTorch is not a complete PyTorch replacement yet.
> The current tree provides a working vertical slice: tensor storage and metadata, dtype
> promotion, creation APIs, elementwise/reduction/view/matmul operators, reverse-mode autograd,
> an independent RNG, a C ABI, and a PyTorch-like Python frontend with `nn` and `optim` built on
> native ops. See [ROADMAP.md](ROADMAP.md), [PROGRESS.md](PROGRESS.md) and
> [COMPATIBILITY.md](COMPATIBILITY.md) for the exact state.

Reference target: **PyTorch 2.16.0** (CPU), pinned in
[`tools/compatibility/pytorch_2.16.0.json`](tools/compatibility/pytorch_2.16.0.json).
Toolchain: **Blood 0.0.26** (pinned in `package.blood`).

## Install and build

Requirements:

- Blood toolchain 0.0.26 on `PATH` (`blood --version`), Clang 16+.
- Python 3.10+ (only for the Python frontend and optional differential tests).

```sh
blood check
blood test
blood run main
blood build bloodtorch --emit cdylib -o build/libbloodtorch.so
```

For the Python frontend:

```sh
export PYTHONPATH="$PWD/python"
# or: tools/build_ffi.sh  (builds and copies libbloodtorch into python/bloodtorch/lib)
python examples/autograd_vertical.py
```

Reference PyTorch for differential tests lives in an optional virtual environment (currently
`.venv` in this workspace); ordinary builds and tests do not require PyTorch.

## Quick example (Python frontend)

```python
import bloodtorch as bt

x = bt.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x * x).sum()
y.backward()
print(x.grad)          # tensor([2.0, 4.0, 6.0])
```

## Quick example (native Blood API)

Because Blood has ownership rules and no operator overloading, the native API is explicit:
an `Engine` owns all tensor storage and autograd graph nodes, and tensors are metadata values
referencing that storage.

```blood
let e = bloodtorch.engine.Engine.new()
let x = e.tensor_f64([1.0, 2.0, 3.0], [3i64], .F64, true)?
let y = e.mul(x, x)?
let z = e.sum(y)?
e.backward(z)?
let g = e.grad(x)?
```

Run `blood run main` to see this example execute.

## Implemented subsystems today

- **Core runtime**: `DType` inventory (bool, integers, f16/bf16/f32/f64, complex, quantized
  codes), PyTorch type promotion (differentially verified), `Device` (CPU), `BtError`, raw
  little-endian encoding, shapes/strides/broadcasting.
- **Tensor engine**: Engine-owned storage arena, strided `Tensor` metadata, views, contiguous/
  non-contiguous layouts, reshape, transpose, permute, squeeze/unsqueeze, expand, slice, select,
  concatenation, cloning, detaching.
- **Operators (CPU scalar kernels)**: add, sub, mul, div (true division), pow, floor_divide,
  remainder, maximum, minimum, neg, abs, exp, log, sqrt, sin, cos, tanh, relu, sigmoid,
  comparisons, sum/mean/prod (full and dim/keepdim), matmul/mm/bmm/dot (batched with
  broadcasting), dtype casting, complex arithmetic for basic ops.
- **Creation**: tensor/tensor_f64/tensor_i64/tensor_bool, zeros, ones, empty, full, zero/one/
  full_like, eye, arange, linspace, logspace, rand, randn, normal, randint, bernoulli, randperm.
- **Autograd**: dynamic reverse-mode graph, first-order VJPs for implemented differentiable ops,
  broadcasting reduction, gradient accumulation, `no_grad`, `detach`.
- **RNG**: independent xoshiro256** generator with SplitMix64 seeding, Box-Muller normals,
  rejection-sampled integers and permutations.
- **C ABI + Python frontend**: 91 exported functions, ctypes binding, `bloodtorch` package
  with tensor API, `autograd`, `nn` (Module/Parameter/Linear/Sequential/losses/layers) and
  `optim` (SGD, Adam, AdamW, RMSprop, Adagrad, Adadelta, Adamax, ASGD, Rprop).

## Not yet implemented

Sparse tensors, quantization runtime, AMP, FFT/special, linalg decompositions/solvers,
distributions, serialization, data loading/multiprocessing, distributed training, FX/export/JIT,
graph compilation (`compile`), profiler/tracing, forward-mode and higher-order autograd,
in-place mutation and memory reuse/freeing, SIMD and multithreaded kernels, and a native Blood
`nn`/`optim` package (the current `nn`/`optim` orchestrate native ops from the Python frontend).
CUDA/GPU backends are out of scope for the first release; the device/backend design leaves room
for them.

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — subsystems, execution paths, ownership and memory model.
- [ROADMAP.md](ROADMAP.md) — phases, subsystems and completion definitions.
- [PROGRESS.md](PROGRESS.md) — current milestone, test status, known limitations, next steps.
- [DECISIONS.md](DECISIONS.md) — architecture decision records.
- [COMPATIBILITY.md](COMPATIBILITY.md) — PyTorch compatibility inventory and statuses.
- [CONTRIBUTING.md](CONTRIBUTING.md) — build, test, benchmark and extension workflow.
- [CHANGELOG.md](CHANGELOG.md) — notable changes.
