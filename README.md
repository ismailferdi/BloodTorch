# BloodTorch

**BloodTorch** is an independent, CPU-first rewrite of the PyTorch framework in the
[Blood](https://blood-lang.org/) programming language. The computational core — tensor storage,
strided views, kernels, autograd, neural-network operations and the runtime — is implemented in
Blood. Python is a thin frontend over a C ABI; it never implements tensor math.

> **Status: pre-alpha / Gate 1 review.** BloodTorch is not a complete PyTorch replacement yet.
> Tier 1 progress is 105/950 counted CPU public symbols (59 differential-tested, 46 unit-tested);
> Tier 2 is 64/452 done (64 unit-tested; 4 designed classes are not usable for training); Tier 3
> is 0/411. Overall done is 169/1,813 (9.3%); researched/designed rows are not counted as
> progress and no symbol is fully-validated yet. The workspace contains the Blood core (storage arena, dtypes,
> promotion, shapes/strides, byte encoding), a dispatch registry for creation/elementwise/
> reductions, elementwise/reduction/view/matmul operators, first-order autograd with per-storage
> version counters and in-place ops, independent RNG, a 114-function C ABI, and an early Python
> frontend (`nn`/`optim` partial, paused at Gate 1). See [PROGRESS.md](PROGRESS.md) for the Gate 1
> report, [COMPATIBILITY.md](COMPATIBILITY.md), [ROADMAP.md](ROADMAP.md) and
> `compat/inventory.csv`.

Reference target: **PyTorch 2.16.0** (CPU), pinned in
[`tools/compatibility/pytorch_2.16.0.json`](tools/compatibility/pytorch_2.16.0.json).
Toolchain: **Blood 0.0.26** (pinned in `workspace.blood`).

## Install and build

Requirements:

- Blood toolchain 0.0.26 on `PATH` (`blood --version`), Clang 16+.
- Python 3.10+ (only for the Python frontend and optional differential tests).

```sh
blood check
blood test
blood run bloodtorch.app.main
blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so
```

For the Python frontend:

```sh
export PYTHONPATH="$PWD/python"
# or: tools/build_ffi.sh  (builds and copies libbloodtorch into python/bloodtorch/lib)
python examples/autograd_vertical.py
```

Reference PyTorch for differential tests lives in the test-only `.venv-oracle/` virtual
environment; ordinary builds and tests do not require PyTorch.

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

Run `blood run bloodtorch.app.main` to see this example execute.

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

## Repository layout (workspace)

- Blood packages: `packages/bloodtorch-core`, `bloodtorch-tensor`, `bloodtorch-autograd`,
  `bloodtorch-dispatch`, `bloodtorch-engine`, `bloodtorch-ffi`, `bloodtorch-app`,
  `bloodtorch-probes`.
- Python frontend: `python/bloodtorch`; examples: `examples/`; tests: `tests/`.
- Inventory: `compat/inventory.csv`, generator `tools/inventory/`.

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

## Status summary (generated from inventory.csv)

Only `implemented`, `unit-tested`, `differential-tested`, and `fully-validated` count as done;
`researched` and `designed` are inventory states, not progress. Regenerated with
`python3 tools/inventory/summarize.py` from `compat/inventory.csv`.

<!-- BEGIN INVENTORY STATUS -->
# Compatibility Status Summary

Generated from `compat/inventory.csv` by `tools/inventory/summarize.py`.

- Total inventory rows: **1979**
- Counted CPU public symbols (tiers 1-3): **1813**
- Excluded rows: **166** (private/undocumented: 150, accelerator-only: 16)

## By tier and status (counted CPU public symbols)

| Tier | Total | not-researched | researched | designed | implemented | unit-tested | differential-tested | fully-validated | excluded | Done (implemented+) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 950 | 0 | 845 | 0 | 0 | 46 | 59 | 0 | 0 | 105 |
| 2 | 452 | 0 | 384 | 4 | 0 | 64 | 0 | 0 | 0 | 64 |
| 3 | 411 | 0 | 411 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## By module (counted CPU public symbols)

| Module | Total | Researched | Unit tested | Differential tested | Other done |
|---|---|---|---|---|---|
| torch | 979 | 871 | 49 | 59 | 0 |
| torch.autograd | 35 | 29 | 6 | 0 | 0 |
| torch.distributed | 102 | 102 | 0 | 0 | 0 |
| torch.export | 28 | 28 | 0 | 0 | 0 |
| torch.fft | 26 | 26 | 0 | 0 | 0 |
| torch.jit | 28 | 28 | 0 | 0 | 0 |
| torch.linalg | 45 | 45 | 0 | 0 | 0 |
| torch.nn | 178 | 149 | 29 | 0 | 0 |
| torch.nn.functional | 155 | 139 | 16 | 0 | 0 |
| torch.optim | 21 | 7 | 10 | 0 | 0 |
| torch.optim.lr_scheduler | 18 | 18 | 0 | 0 | 0 |
| torch.quantization | 89 | 89 | 0 | 0 | 0 |
| torch.sparse | 14 | 14 | 0 | 0 | 0 |
| torch.special | 59 | 59 | 0 | 0 | 0 |
| torch.utils.data | 36 | 36 | 0 | 0 | 0 |

Status ladder: not-researched -> researched -> designed -> implemented -> unit-tested -> differential-tested -> fully-validated, or excluded.
<!-- END INVENTORY STATUS -->
