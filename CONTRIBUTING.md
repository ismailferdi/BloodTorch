# Contributing to BloodTorch

BloodTorch is pre-alpha and under active construction on branch `complete-v1`. Keep the
repository building, tests passing, and `PROGRESS.md` current after every session.

## Build and test

Requirements: Blood toolchain 0.0.26 on PATH, Clang 16+. No interpreter runtime is required.

```sh
blood check
blood test                     # Blood tests incl. golden fixtures (48 tests currently)
blood lint
blood build bloodtorch.ffi --emit cdylib -o build/libbloodtorch.so
nm -D build/libbloodtorch.so | grep -c ' bt_'
blood run bloodtorch.app.main
```

Golden fixture tests (`packages/bloodtorch-fixtures/fixture_tests.blood`) read `fixtures/v1/`
JSON files. Every fixture records `format_version`, `torch_version` (`2.16.0+cpu`), `seed`,
`description`, `op`, inputs, expected outputs, and optional error category.

## Milestone tooling (M0)

- `blood run tools/inventory/summarize.blood` — regenerates status tables from
  `compat/inventory.csv` (`compat/status_summary.md` and README/COMPATIBILITY markers).
- `blood run tools/gen_abi_exports.blood` — regenerates `compat/abi_exports.txt` from
  `@export("bt_...")` declarations in `packages/bloodtorch-ffi`.
- `blood run tools/check_completion.blood` — machine completion checker for Section 0 criteria;
  writes `compat/completion_report.txt`, exits 0 only when all criteria pass. `--skip-spawn`
  performs only static inventory checks (used by tooling tests).
- `blood run bloodtorch.bench.main` — native benchmark harness for elementwise, reduction,
  matmul, and a small MLP training loop. External comparison against PyTorch uses the oracle
  environment and writes `compat/benchmarks_<date>.md` with raw timings, ratios, source hash,
  and environment metadata.
- `packages/bloodtorch-tools-tests` contains Blood tests for the summarizer, ABI export
  generator, checker report generation, fixture checksum shell check, and benchmark harness.
- Verification runs save one output file per command under
  `compat/verification/<UTC-date>-<short-hash>/`.

## Benchmark reproduction

The benchmark comparison has two parts:

1. Reference timing: run with the external oracle environment interpreter (requires
   torch 2.16.0+cpu; the repository's sole benchmark-timing exception, see NON_GOALS.md):

   ```sh
   ~/bloodtorch-oracle/.venv/bin/python tools/bench/pytorch_bench.py compat/bench_raw/<date>-<hash>.json
   ```

   This runs `blood run bloodtorch.bench.main` (raw per-run nanosecond timings) and the same
   four PyTorch benchmarks (character-level: elementwise mul n=20000, sum reduction n=20000,
   matmul 64x64, 2-layer MLP 16-32-4 batch 32 with 3 SGD steps; float32, 5 runs each, warmup
   policy recorded). It measures PyTorch at the matched thread count (1, matching BloodTorch's
   single-threaded runtime) and at PyTorch's default thread count, recording all raw run times,
   medians, mins, machine info, and versions in JSON.

2. Ratio report: computed by Blood from the raw JSON:

   ```sh
   blood run tools/bench/ratio.blood -- compat/bench_raw/<date>-<hash>.json
   ```

   This writes `compat/benchmarks_<date>.md` with matched-thread and default-thread rows, raw
   timings, and ratios recomputed from the raw runs. Never type ratio numbers by hand.

The fixture generator remains outside this repository at `~/bloodtorch-oracle/`; it needs
Python and torch 2.16.0+cpu (external virtual environment), and regenerated fixtures are
committed with updated `fixtures/checksums.sha256`.

## Fixture regeneration

The fixture generator lives outside this repository at `~/bloodtorch-oracle/`. It needs Python
and torch 2.16.0+cpu (an external virtual environment; the oracle environment is not part of the
repository).
Regenerate fixtures outside the repo and commit the resulting `fixtures/v1/*.json` + `index.json`:

```sh
~/bloodtorch-oracle/generate_fixtures       # run with the external oracle environment
blood test
```

Never edit a fixture by hand to match an implementation; regenerate from the oracle and record
why. Fixture format v1 is documented in DECISIONS.md.

## Inventory summary

`compat/inventory.csv` is the source of truth. Do not hand-edit status tables:

```sh
blood run tools/inventory/summarize.blood
```

This regenerates `compat/status_summary.md` and the `<!-- BEGIN/END INVENTORY STATUS -->` blocks
in README.md and COMPATIBILITY.md. Only `implemented`, `unit-tested`,
`differential-tested`, and `fully-validated` count as progress; `researched` and `designed` do not.

## Blood rules

- Follow the Blood 0.0.26 skill (`~/.blood/toolchains/v0.0.26/share/skill/`): `pub`/`priv` on
  items/fields, `let` is mutable (no `let mut`), parameters borrow unless `mut`/`move`, explicit
  `fails`/`?`, no `use` imports (qualified paths), one statement per line, `//`/`///` comments.
- No `std.Unsafe` or raw pointers in the core without a `SAFETY:` justification.
- Do not link against PyTorch/ATen/LibTorch; an oracle build may exist only in a test-only
  environment outside the repository for fixture generation.
- Never delete or weaken a test to make a build pass; record failures in `PROGRESS.md`.

## Adding an operator

1. Implement it in the suitable `packages/bloodtorch-engine/*.blood` file using Engine storage
   helpers; validate device/dtype/shape, broadcast, and error categories.
2. Add OpId + registration + dispatch routing in `packages/bloodtorch-dispatch` and
   `packages/bloodtorch-engine/dispatch_glue.blood`; add a dispatch test where relevant.
3. For differentiable ops add `OpKind` and a VJP in `engine/backward.blood`; add version-counter
   coverage for in-place variants.
4. Export through the C ABI in `packages/bloodtorch-ffi` (generated `ops.blood` pattern or
   handwritten wrapper) and document status codes.
5. Extend `~/bloodtorch-oracle/generate_fixtures`, regenerate fixtures, and add/extend Blood
   tests covering main path, 0-dim/empty, non-contiguous, broadcasting, dtype promotion, error
   paths, and finite-difference gradient checks in f64 where differentiable.
6. Update the inventory row/test_ref in `compat/inventory.csv` (generator outside repo),
   regenerate summaries with `blood run tools/inventory/summarize.blood`, and update docs
   (`COMPATIBILITY.md`, `PROGRESS.md`). Never promote a status without the test that justifies it.

## Correctness and performance policy

Numerical correctness and PyTorch compatibility come first. Never silently return wrong values;
raise a clear error or leave the row as researched. Benchmarks must be measured, never estimated;
record hardware, thread count, shapes, warmup, iterations, and raw timings in
`compat/benchmarks_<date>.md`. Keep the scalar fallback and fixture tests passing after any
optimization.
