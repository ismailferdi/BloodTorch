# External generators and reference timers

The repository contains no Python or other scripting-runtime code. Generators and reference
timers live outside this repository in `~/bloodtorch-oracle/`.

## PyTorch reference timer

- Path: `~/bloodtorch-oracle/bench/pytorch_bench.py`
- SHA-256: `ec7cc54901fe4b04699c24e8ba813cadabd15da92f9293d337ab58dc9f4e3b92`
- Torch version: `2.16.0+cpu` (external virtual environment `~/bloodtorch-oracle/.venv`)
- Raw JSON generated: `compat/bench_raw/2026-12-29-5a6f0b6.json`
- Date generated: `2026-12-29`
- Command used to produce the raw JSON (run from the repository root before the timer was
  moved out of the repository, with the same unchanged file content now at the path above):

  ```sh
  ~/bloodtorch-oracle/.venv/bin/python tools/bench/pytorch_bench.py compat/bench_raw/2026-12-29-5a6f0b6.json
  ```

The Blood ratio tool (`blood run tools/bench/ratio.blood -- compat/bench_raw/<date>-<hash>.json`)
is the only benchmark command that runs inside this repository, and it consumes the raw JSON.

## Fixture generator

The fixture generator lives outside this repository at `~/bloodtorch-oracle/generate_fixtures`
and requires Python and torch 2.16.0+cpu in the external oracle environment.
