# BloodTorch

**BloodTorch** is an independent, CPU-first rewrite of the PyTorch framework in the
[Blood](https://blood-lang.org/) programming language. The library is Blood-native: storage,
dtypes, dispatch, kernels, autograd, RNG, neural-network/training components and the C ABI are
implemented in Blood. There are no scripting-language bindings in the repository.

> **Status:** tracked mechanically. Run `blood run tools/check_completion.blood`; the machine
> checker writes `compat/completion_report.txt` and exits 0 only when every completion criterion
> passes. Inventory status tables below are generated from `compat/inventory.csv` by
> `tools/inventory/summarize.blood`; counts are not maintained by hand in this file.

Reference target: **PyTorch 2.16.0+cpu**, release 2026-12-17, upstream revision
`3136e671b6655d0fc6b0ac390914ce030fdb473c`. Toolchain: **Blood 0.0.26**, pinned in
`workspace.blood`. Golden fixtures in `fixtures/v1/` are generated outside this repository by
the pinned PyTorch CPU build (see CONTRIBUTING.md).

## Build and test

Requirements: Blood 0.0.26 on `PATH`; Clang 16+ (for native builds). No interpreter runtime is
required for building or testing.

```sh
blood check
blood test
blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so
nm -D build/libbloodtorch.so | grep -c ' bt_'
blood run bloodtorch.app.main
blood run tools/inventory/summarize.blood
```

`blood test` includes the golden-fixture suite in
`packages/bloodtorch-fixtures/fixture_tests.blood`, which reloads every JSON fixture under
`fixtures/v1/` and compares native Blood engine results with recorded PyTorch 2.16.0+cpu output
(tolerances: f64 rtol 1e-7/atol 1e-12, f32 rtol 1e-5/atol 1e-5, f16/bf16 1e-2).

## Native example

```blood
let e = bloodtorch.engine.Engine.new()
let x = e.tensor_f64([1.0, 2.0, 3.0], [3i64], .F64, true)?
let y = e.mul(x, x)?
let z = e.sum(y)?
e.backward(z)?
let g = e.grad(x)?
```

Run `blood run bloodtorch.app.main` to print `x.grad = [2.0, 4.0, 6.0]`.

## Repository layout (Blood workspace)

- `packages/bloodtorch-core` — dtypes, promotion, Device, errors, encoding, shapes/strides,
  Storage.
- `packages/bloodtorch-tensor` — affine Tensor metadata.
- `packages/bloodtorch-autograd` — OpKind/GraphNode definitions.
- `packages/bloodtorch-dispatch` — `OpId`, `KernelKey` (op, dtype, device, autograd-mode),
  `KernelRegistry`.
- `packages/bloodtorch-engine` — Engine arena, creation, elementwise/reduction/view/matmul ops,
  autograd with version counters, in-place ops, RNG, dispatch glue.
- `packages/bloodtorch-ffi` — C ABI `bt_*` exports (cdylib).
- `packages/bloodtorch-app` — native Blood example entry.
- `packages/bloodtorch-probes` — compiled language-feature probes.
- `packages/bloodtorch-fixtures` — golden-fixture test runner.
- `fixtures/v1/` — versioned JSON fixtures generated from PyTorch 2.16.0+cpu.
- `compat/inventory.csv` — compatibility inventory; `tools/inventory/summarize.blood` is the
  Blood-native summary tool that regenerates status tables in README/COMPATIBILITY.
- `tools/inventory/summarize.blood` — Blood-native inventory summary generator.
- `tools/gen_abi_exports.blood` — regenerates `compat/abi_exports.txt` from `@export` source.
- `tools/check_completion.blood` — machine completion checker (writes
  `compat/completion_report.txt`).
- `packages/bloodtorch-bench` — native benchmark harness (`blood run bloodtorch.bench.main`).
- `packages/bloodtorch-tools-tests` — tests for repository tooling.

## Not yet implemented

Most of Tier 1 (851 researched symbols), all of Tier 2 and Tier 3 (452 + 411 researched),
Tier 2 neural-network/optimizer/data/serialization components, Tier 3 linalg/FFT/special/sparse/
quantization/distributed/JIT/export/compile, fixture generation for RNG stream matching,
SIMD/threaded performance kernels, and full C ABI documentation. See [PROGRESS.md](PROGRESS.md)
and [ROADMAP.md](ROADMAP.md).

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — subsystems, ownership, dispatch, autograd, threading plan.
- [ROADMAP.md](ROADMAP.md) — phases and completion definitions.
- [PROGRESS.md](PROGRESS.md) — current milestone, verification outputs, known limitations,
  exact next tasks.
- [DECISIONS.md](DECISIONS.md) — architecture decision records.
- [COMPATIBILITY.md](COMPATIBILITY.md) — PyTorch compatibility inventory and statuses.
- [CONTRIBUTING.md](CONTRIBUTING.md) — build, test, checker, fixture regeneration and
  extension workflow.
- [CHANGELOG.md](CHANGELOG.md) — notable changes (historical notes retained).

## Status summary (generated from inventory.csv)

Only `implemented`, `unit-tested`, `differential-tested`, and `fully-validated` count as done;
`researched` and `designed` are inventory states, not progress. Regenerated with
`blood run tools/inventory/summarize.blood` from `compat/inventory.csv`.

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
