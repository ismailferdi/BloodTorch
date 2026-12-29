# Golden Fixture Generation

- Generated: 2026-12-29.
- Generator location: outside this repository at `~/bloodtorch-oracle/generate_fixtures`
  (external oracle environment details in CONTRIBUTING.md).
- Reference build: PyTorch `2.16.0+cpu` (upstream revision
  `3136e671b6655d0fc6b0ac390914ce030fdb473c`, release 2026-12-17).
- Seeds: generator-level fixed seed `0` (`torch.manual_seed(0)`); all fixture input arrays are
  explicit deterministic constants, so no random sampling is used for the v1 fixture set.
  Every fixture records `"seed": 0` and `"torch_version": "2.16.0+cpu"`.
- Input rules: each fixture describes one operation (`op` string), named input tensors
  (`name`, `dtype`, `shape`, flattened row-major `values`), named expected outputs
  (`out`, or `out`/`grad_*` for autograd expressions), a human-readable `description`, and an
  optional expected `error` category string for failure-path fixtures. Inputs cover float64
  main paths, float32 promotion, int64 arithmetic, bool logic, broadcasting, dimensions/
  keepdim, non-contiguous-transition views, creation parameters, 13 autograd expressions, and
  4 error categories.
- Output format: JSON format version 1, generator version `1.1.0`. Each
  `fixtures/v1/<name>.json` has the fields `format_version` (`1`), `generator_version`,
  `torch_version`, `seed`, `description`, `op`, `inputs`, `outputs`,
  `error`. `fixtures/v1/index.json` lists `format_version`, `torch_version`, and the ordered
  `fixtures` file names.
- Counts: 112 fixture files plus `index.json` (113 JSON files).
- Integrity: `fixtures/checksums.sha256` holds SHA-256 checksums for every file in
  `fixtures/v1/`; verify with `sha256sum -c fixtures/checksums.sha256` (or
  `tools/check_fixtures.sh`).
