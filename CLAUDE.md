# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

- `blood check` — typecheck and ownership check (auto-syncs disk).
- `blood test` — run Blood tests including golden fixtures; `blood test -k <substring>` filters.
- `blood lint` — soundness/style lints.
- `blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so` — build the C ABI cdylib;
  count exports with `nm -D build/libbloodtorch.so | grep -c ' bt_'`.
- `blood run bloodtorch.app.main` — run the native Blood example.
- `blood run tools/inventory/summarize.blood` — regenerate inventory status summaries from
  `compat/inventory.csv` (never hand-edit status tables).

## Layout and architecture

BloodTorch is a Blood-native CPU PyTorch rewrite with no scripting-language bindings; see
`ARCHITECTURE.md`, `PROGRESS.md`, `DECISIONS.md`, `COMPATIBILITY.md`.

- `packages/bloodtorch-core` — dtypes/promotion, Device, errors, encoding, shape/stride, Storage.
- `packages/bloodtorch-tensor` — affine Tensor metadata.
- `packages/bloodtorch-autograd` — OpKind/GraphNode.
- `packages/bloodtorch-dispatch` — OpId/KernelKey/KernelRegistry.
- `packages/bloodtorch-engine` — Engine arena, creation, elementwise/reductions/views/linalg
  basics, in-place/version counters, autograd backward, RNG, dispatch glue.
- `packages/bloodtorch-ffi` — C ABI exports (`bt_*`); `ops.blood` generated wrappers.
- `packages/bloodtorch-app`, `bloodtorch-probes`, `bloodtorch-fixtures` — example, feature
  probes, golden-fixture test runner.
- `fixtures/v1/` — JSON fixture format v1 generated outside the repo from PyTorch 2.16.0+cpu;
  generator lives at `~/bloodtorch-oracle/generate_fixtures`.
- `compat/inventory.csv` — compatibility source of truth; `tools/inventory/summarize.blood`
  regenerates status blocks.

## Working rules

- Follow the Blood 0.0.26 skill (`~/.blood/toolchains/v0.0.26/share/skill/`): no `use`, `pub`/
  `priv` on items/fields, `let` mutable (no `let mut`), params borrow unless `mut`/`move`,
  explicit `fails`/`?`, one statement per line, qualified paths.
- Work on branch `complete-v1`; push after each milestone; merge to master only when all
  definition-of-done criteria are met. Never push to master prematurely.
- Keep computation in Blood; never link PyTorch/ATen/LibTorch; never add interpreter
  dependencies. Golden fixtures come from the external oracle generator; never edit a fixture
  to match an implementation.
- Update `PROGRESS.md` with exact verification command output at each session end; update
  `COMPATIBILITY.md` via `blood run tools/inventory/summarize.blood` and DECISIONS/CHANGELOG for
  meaningful decisions/changes. Never count researched/designed as progress or claim
  completion without validated tests.
