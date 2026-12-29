# Contributing to BloodTorch

BloodTorch is pre-alpha and under active construction. Keep the repository in a compiling,
tested state after every change and update `PROGRESS.md` when you finish a session.

## Build and test

```sh
blood check
blood test                     # Blood unit/integration tests (42 currently)
blood lint                     # no errors; advice backlog tracked in PROGRESS.md
blood run bloodtorch.app.main                 # native Blood vertical-slice example
blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so
```

Python frontend tests (no PyTorch required):

```sh
PYTHONPATH=python python3 -m unittest discover -s tests/python
# or with the workspace venv: PYTHONPATH=python .venv-oracle/bin/python -m unittest discover -s tests/python
```

Differential tests against the pinned reference PyTorch (optional, requires `torch==2.16.0+cpu`
in `.venv-oracle/`):

```sh
PYTHONPATH=python .venv-oracle/bin/python tests/compatibility/diff_core.py
PYTHONPATH=python .venv-oracle/bin/python tests/compatibility/harness.py --all
PYTHONPATH=python .venv-oracle/bin/python tests/compatibility/harness.py --symbol torch.add --grad
PYTHONPATH=python .venv-oracle/bin/python tests/performance/bench_core.py
```

Inventory regeneration (after changing statuses/tests):

```sh
PYTHONPATH=python .venv-oracle/bin/python tools/inventory/generate_inventory.py
python3 tools/inventory/summarize.py
```

Always rebuild the cdylib after changing Blood code before running Python tests.

## Toolchain rules

- Pin and follow Blood 0.0.26; consult `blood guide <topic>`, the official skill references
  (`~/.blood/toolchains/v0.0.26/share/skill/`), and test syntax with the real compiler.
- Idiomatic Blood rules used in this repository:
  - `pub`/`priv` on items and fields; no bare top-level helpers.
  - Locals are mutable by default (`let`, never `let mut`); parameters are read borrows unless
    written `mut`/`move`; call sites must match conventions.
  - `fails { E }` rows and `?` propagation on fallible calls; `try { }` to convert failures.
  - No `use`; reference full paths (`bloodtorch.core.BtError`).
  - One statement per line, no trailing `;`, `//`/`///` comments only.
  - Do not use `std.Unsafe`, raw pointers, or global mutable state without a documented reason.
    Current Engine storage uses a `std.hot` boxed handle for FFI; the Engine owns all memory.

## Adding an operator

1. Add/extend the core implementation in the appropriate `engine/*.blood` file:
   - Validate device/dtype/shape; compute broadcast shape and effective strides.
   - Write output into a fresh local `Vec<u8>` (`store_scalar_*`), then create storage via
     `e.tensor_from_bytes(...)`. Never mutate input storage.
   - If differentiable, extend `autograd/graph.blood::OpKind` and attach the node via
     `e.attach_node(move out, op, inputs)` so the Engine tensor table stays in sync, and add the
     VJP in `engine/backward.blood`.
   - Keep `Integer` semantics wrapping (`@overflow(wrap)` helpers) and bool semantics explicit.
2. Add Blood tests in the matching `*_tests.blood` (normal, edge, empty, non-contiguous,
   broadcasting, dtypes, NaN/inf as relevant).
3. Expose through the C ABI: add to `tools/codegen/gen_ffi.py` when it fits the uniform pattern
   and rerun `python3 tools/codegen/gen_ffi.py`; hand-write special wrappers next to `ffi/abi.blood`.
4. Add ctypes signature/helper in `python/bloodtorch/_native.py` and Tensor/Python API in
   `tensor.py`/`__init__.py`/modules.
5. Add the operator to the dispatch subsystem when within dispatch scope: OpId in
   `packages/bloodtorch-dispatch/registry.blood`, registration in
   `packages/bloodtorch-engine/dispatch_glue.blood`, and a dispatch test verifying key
   selection/routing. For differentiable ops add OpKind + VJP in `engine/backward.blood`; for
   in-place variants bump the storage version and test saved-tensor modification errors.
6. Add Python unit tests and a differential test case against PyTorch in
   `tests/compatibility/diff_core.py` and/or `tests/compatibility/harness.py`.
7. Register the implemented symbol with a real `test_ref` in
   `tools/inventory/generate_inventory.py`, regenerate `compat/inventory.csv`, and run
   `tools/inventory/summarize.py`. Update `PROGRESS.md`; never mark something complete without
   passing tests, and promote status only when edge/error tests exist.

## Correctness and performance policy

- Numerical correctness and PyTorch compatibility come first. Never silently return wrong values;
  return a `BtError` failure instead of faking an implementation.
- Use explicit error handling; add `BtError` variants only when they map to real failure modes and
  update `ffi/abi.blood::status_of` plus `_native.py` error messages.
- Benchmark before and after optimization. Record machine/CPU features/threads/shapes/iterations;
  never invent benchmark results. Keep the scalar fallback and pass differential tests after any
  fast-path change.
- Preserve existing tests: do not delete or weaken a test to make a build pass.
- Do not introduce PyTorch as a runtime dependency, and do not move tensor math into Python or C++.

## Documentation

Maintain `README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `PROGRESS.md`, `DECISIONS.md`,
`COMPATIBILITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md` as the code evolves. When ending a session,
record exact next steps and known limitations in `PROGRESS.md`.
