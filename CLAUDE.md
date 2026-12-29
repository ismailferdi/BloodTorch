# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

- `blood check` — typecheck and ownership check (auto-syncs disk).
- `blood test` — run Blood tests; `blood test -k <substring>` filters, `--list` lists.
- `blood lint` — soundness/style lints (currently non-blocking `needless_clone` advice remains).
- `blood run bloodtorch.app.main` — run the native Blood vertical-slice example.
- `blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so` — build the native library
  used by the Python frontend; rebuild after any `.blood` change before Python tests.
- `PYTHONPATH=python python3 -m unittest discover -s tests/python` — Python frontend tests
  (no PyTorch required).
- `PYTHONPATH=python .venv-oracle/bin/python tests/compatibility/diff_core.py` — optional differential
  tests against the pinned PyTorch 2.16.0+cpu reference in `.venv`.
- `python3 tools/codegen/gen_ffi.py` — regenerate `ffi/ops.blood` after changing the operator
  wrapper manifest.
- `blood guide <topic>` / `blood guide std` — Blood language/stdlib reference for toolchain
  0.0.26 (pinned in `package.blood`).

## Project layout and architecture

BloodTorch is a CPU-first PyTorch rewrite: the computational core is Blood, Python is a thin
ctypes frontend. See `ARCHITECTURE.md`, `PROGRESS.md`, `DECISIONS.md`, `COMPATIBILITY.md` for
current status and decisions.

- `core/` — `DType` inventory/promotion, `Device`, `BtError`, raw little-endian encoding,
  shape/stride/broadcast utilities, `Storage` (raw `Vec<u8>`).
- `tensor/tensor.blood` — affine `Tensor` metadata (storage index + offset + shape/strides +
  dtype/device/requires_grad/grad_fn/id).
- `engine/` — `Engine` owns `storages: Vec<Storage>`, `nodes`, `grads`, `tensors` metadata table,
  RNG state. Files add methods: `engine.blood` (core/creation/access), `elementwise.blood`,
  `reductions.blood`, `views.blood`, `linalg.blood`, `cast.blood`, `backward.blood`,
  `random.blood`. Views share storage by storage index; tensors are currently immutable
  (no in-place ops), so autograd saved inputs reference live storage.
- `autograd/graph.blood` — `OpKind`/`GraphNode`; ops attach nodes with `Engine.attach_node`
  (keeps the Engine tensor table in sync for FFI).
- `ffi/` — exported C ABI (`bt_*`) via `@export`; Engines live in `std.hot` shared boxes with
  `u64` handles; status codes in `ffi/abi.blood::status_of`. `ffi/ops.blood` is generated.
- `python/bloodtorch/` — ctypes binding (`_native.py`), Tensor wrapper (`tensor.py`), creation
  (`_creation.py`), dtypes, `autograd/`, `nn/` (Module/Parameter/layers/losses/functional),
  `optim/` (SGD/Adam/etc., orchestrated over native ops).
- `main.blood` — native Blood example; `examples/` — Python examples; `tests/python/` —
  frontend unit/integration tests; `tests/compatibility/diff_core.py` — differential tests
  against PyTorch; `tools/compatibility/` — pinned reference catalog (PyTorch 2.16.0,
  revision `3136e671b6655d0fc6b0ac390914ce030fdb473c`); `tools/codegen/gen_ffi.py`.
- `README.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `PROGRESS.md`, `DECISIONS.md`,
  `COMPATIBILITY.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `LICENSE`.

## Working rules

- Follow the Blood 0.0.26 skill (`~/.blood/toolchains/v0.0.26/share/skill/`): no `use`, `pub`/
  `priv` everywhere, `let` is mutable (no `let mut`), parameters borrow unless `mut`/`move`,
  explicit `fails`/`?`, one statement per line, full qualified paths.
- Keep tensor computation, kernels, storage and autograd in Blood. Python orchestration may
  call native ops; never move math into Python/C++, never link PyTorch at runtime.
- Update `PROGRESS.md` (current state, tests, known limitations, next steps), `COMPATIBILITY.md`
  statuses, and `CHANGELOG.md` when changing behavior; never claim work is complete without
  actual passing tests.
- Existing project instructions in `AGENTS.md` also apply: run `blood check` and `blood test`
  after edits.
