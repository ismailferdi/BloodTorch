#!/usr/bin/env python3
"""Measured CPU benchmarks: BloodTorch vs pinned PyTorch oracle on this machine.

Run: PYTHONPATH=python .venv-oracle/bin/python tests/performance/bench_core.py
Reports median wall time over repeated runs; never estimates. Hardware/version facts are
captured in the output header.
"""
from __future__ import annotations

import os
import platform
import statistics
import subprocess
import time

import torch
import bloodtorch as bt
import bloodtorch.nn as nn
import bloodtorch.optim as optim

WARMUP = 2
RUNS = 5


def timed(fn, runs=RUNS):
    for _ in range(WARMUP):
        fn()
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def cpu_model():
    try:
        out = subprocess.check_output(["lscpu"], text=True)
        for line in out.splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def main():
    print("BloodTorch benchmark (measured, median of", RUNS, "runs, warmup", WARMUP, ")")
    print("date:", time.strftime("%Y-%m-%d"))
    print("cpu:", cpu_model())
    print("logical_cpus:", os.cpu_count())
    print("python:", platform.python_version())
    print("torch:", torch.__version__, "torch_git:", torch.version.git_version)
    print("torch_num_threads:", torch.get_num_threads())
    print("dtype: float32, CPU")
    print()

    n = 200_000
    a_bt = bt.rand(n, dtype=bt.float32)
    b_bt = bt.rand(n, dtype=bt.float32)
    a_t = torch.tensor(a_bt.tolist(), dtype=torch.float32)
    b_t = torch.tensor(b_bt.tolist(), dtype=torch.float32)
    print(f"elementwise mul n={n}: bt={timed(lambda: a_bt * b_bt)*1e3:.2f} ms  "
          f"torch={timed(lambda: a_t * b_t)*1e3:.2f} ms")
    print(f"reduction sum   n={n}: bt={timed(lambda: a_bt.sum())*1e3:.2f} ms  "
          f"torch={timed(lambda: a_t.sum())*1e3:.2f} ms")

    m = 128
    ma_bt = bt.rand(m, m, dtype=bt.float32)
    mb_bt = bt.rand(m, m, dtype=bt.float32)
    ma_t = torch.tensor(ma_bt.tolist(), dtype=torch.float32)
    mb_t = torch.tensor(mb_bt.tolist(), dtype=torch.float32)
    print(f"matmul {m}x{m}: bt={timed(lambda: ma_bt @ mb_bt)*1e3:.2f} ms  "
          f"torch={timed(lambda: ma_t @ mb_t)*1e3:.2f} ms")

    # small training step: MLP 16->32->4, batch 64, Adam step (forward+backward+step)
    bt.manual_seed(0)
    torch.manual_seed(0)
    xb = bt.randn(64, 16)
    yb = bt.randint(0, 4, (64,))
    xt = torch.tensor(xb.tolist(), dtype=torch.float32)
    yt = torch.tensor(yb.tolist(), dtype=torch.int64)

    def bt_train_step():
        model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
        opt = optim.Adam(model.parameters(), lr=0.01)
        for _ in range(3):
            opt.zero_grad()
            loss = nn.CrossEntropyLoss()(model(xb), yb)
            loss.backward()
            opt.step()

    def torch_train_step():
        model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 4))
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(3):
            opt.zero_grad()
            loss = torch.nn.CrossEntropyLoss()(model(xt), yt)
            loss.backward()
            opt.step()

    # fewer runs for training step
    print(f"training loop MLP(16-32-4) batch=64 3 Adam steps: "
          f"bt={timed(bt_train_step, runs=3)*1e3:.2f} ms  "
          f"torch={timed(torch_train_step, runs=3)*1e3:.2f} ms")


if __name__ == "__main__":
    main()
