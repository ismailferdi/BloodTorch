#!/usr/bin/env python3
# DELIBERATE EXCEPTION to the Blood-only repository rule: this file exists ONLY to measure
# the PyTorch 2.16.0+cpu reference timings for the benchmark comparison. It is not library
# code, is never imported by BloodTorch, and no fixture, inventory, or library logic depends
# on it. Run with an external environment that has torch==2.16.0+cpu installed.
"""Run BloodTorch and PyTorch 2.16.0+cpu reference benchmarks; write raw JSON timings."""
from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
RUNS = 5
N_ELEM = 20000
M_DIM = 64
MLP_BATCH, MLP_IN, MLP_HID, MLP_OUT = 32, 16, 32, 4
MLP_STEPS = 3
SEED = 0


def cpu_model() -> str:
    try:
        for line in subprocess.check_output(["lscpu"], text=True).splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def source_hash() -> str:
    cmd = "(printf '%s\\n' workspace.blood; find packages -type f -name '*.blood' | sort) | xargs sha256sum | sha256sum | cut -d' ' -f1"
    return subprocess.check_output(["sh", "-c", cmd], cwd=ROOT, text=True).strip()


def collect_blood() -> dict[str, list[float]]:
    out = subprocess.check_output(["blood", "run", "bloodtorch.bench.main"], cwd=ROOT, text=True)
    runs: dict[str, list[float]] = {k: [] for k in ("elementwise", "reduction", "matmul", "mlp_train")}
    for line in out.splitlines():
        if line.startswith("BENCH_RAW "):
            tail = line[len("BENCH_RAW "):]
            key, val = tail.split("=", 1)
            ns = int(val)
            name = key[:-3] if key.endswith("_ns") else key
            runs[name].append(ns / 1_000_000.0)
    for k, v in runs.items():
        if len(v) != RUNS:
            raise RuntimeError(f"expected {RUNS} Blood runs for {k}, got {len(v)}")
    return runs


def torch_config(threads: int) -> dict[str, list[float]]:
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    out: dict[str, list[float]] = {}

    a = torch.rand(N_ELEM, dtype=torch.float32)
    b = torch.rand(N_ELEM, dtype=torch.float32)
    _ = a * b  # warmup 1
    r = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        _ = a * b
        r.append((time.perf_counter() - t0) * 1000.0)
    out["elementwise"] = r

    _ = a.sum()  # warmup 1
    r = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        _ = a.sum()
        r.append((time.perf_counter() - t0) * 1000.0)
    out["reduction"] = r

    ma = torch.rand(M_DIM, M_DIM, dtype=torch.float32)
    mb = torch.rand(M_DIM, M_DIM, dtype=torch.float32)
    _ = ma @ mb  # warmup 1
    r = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        _ = ma @ mb
        r.append((time.perf_counter() - t0) * 1000.0)
    out["matmul"] = r

    x = torch.rand(MLP_BATCH, MLP_IN, dtype=torch.float32)
    y = torch.rand(MLP_BATCH, MLP_OUT, dtype=torch.float32)
    w1 = torch.rand(MLP_IN, MLP_HID, dtype=torch.float32, requires_grad=True)
    b1 = torch.rand(MLP_HID, dtype=torch.float32, requires_grad=True)
    w2 = torch.rand(MLP_HID, MLP_OUT, dtype=torch.float32, requires_grad=True)
    b2 = torch.rand(MLP_OUT, dtype=torch.float32, requires_grad=True)
    r = []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        for _s in range(MLP_STEPS):
            h = torch.relu(x @ w1 + b1)
            o = h @ w2 + b2
            d = o - y
            loss = (d * d).mean()
            loss.backward()
            with torch.no_grad():
                w1 -= 0.01 * w1.grad
                b1 -= 0.01 * b1.grad
                w2 -= 0.01 * w2.grad
                b2 -= 0.01 * b2.grad
                w1.grad = None
                b1.grad = None
                w2.grad = None
                b2.grad = None
        r.append((time.perf_counter() - t0) * 1000.0)
    out["mlp_train"] = r
    return out


def summarized(runs: list[float]) -> tuple[float, float]:
    return statistics.median(runs), min(runs)


def main() -> None:
    raw_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "compat" / "bench_raw" / "2026-12-29-5a6f0b6.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    blood = collect_blood()
    default_threads = torch.get_num_threads()
    matched_threads = 1
    torch_matched = torch_config(matched_threads)
    torch_default = torch_config(default_threads)
    torch.set_num_threads(default_threads)

    descriptions = {
        "elementwise": ("Elementwise mul n=20000", 1, 1, 1),
        "reduction": ("Sum reduction n=20000", 1, 1, 1),
        "matmul": ("Matmul 64x64", 1, 1, 1),
        "mlp_train": ("MLP training loop (16-32-4 batch 32, 3 SGD steps)", 0, 0, 0),
    }
    items = []
    for name in ("elementwise", "reduction", "matmul", "mlp_train"):
        desc, bw, twm, twd = descriptions[name]
        b = blood[name]
        bmed, bmin = summarized(b)
        tm = torch_matched[name]
        tmmed, tmmin = summarized(tm)
        td = torch_default[name]
        tdmed, tdmin = summarized(td)
        items.append({
            "name": name,
            "description": desc,
            "blood_warmup": bw,
            "blood_runs": b,
            "blood_median": bmed,
            "blood_min": bmin,
            "torch_matched_warmup": twm,
            "torch_matched_runs": tm,
            "torch_matched_median": tmmed,
            "torch_matched_min": tmmin,
            "torch_default_warmup": twd,
            "torch_default_runs": td,
            "torch_default_median": tdmed,
            "torch_default_min": tdmin,
        })

    blood_version = subprocess.check_output(["blood", "--version"], cwd=ROOT, text=True).strip()
    data = {
        "date": time.strftime("%Y-%m-%d"),
        "source_hash": source_hash(),
        "seed": SEED,
        "machine": {
            "cpu_model": cpu_model(),
            "logical_cores": os.cpu_count() or 0,
            "os": platform.platform(),
        },
        "versions": {
            "blood": blood_version,
            "torch": str(torch.__version__),
        },
        "threads": {
            "blood_default": 1,
            "torch_matched": matched_threads,
            "torch_default": default_threads,
        },
        "benchmarks": items,
    }
    raw_path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {raw_path}")


if __name__ == "__main__":
    main()
