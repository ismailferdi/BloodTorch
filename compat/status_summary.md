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
