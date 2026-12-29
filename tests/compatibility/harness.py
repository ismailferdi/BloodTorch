#!/usr/bin/env python3
"""Symbol-level differential harness against the pinned PyTorch oracle.

Usage:
  PYTHONPATH=python .venv-oracle/bin/python tests/compatibility/harness.py --list
  PYTHONPATH=python .venv-oracle/bin/python tests/compatibility/harness.py --symbol torch.add
  PYTHONPATH=python .venv-oracle/bin/python tests/compatibility/harness.py --symbol torch.mul --grad
  PYTHONPATH=python .venv-oracle/bin/python tests/compatibility/harness.py --all

Tolerances follow DECISIONS.md ADR-012: f64 rtol 1e-7/atol 1e-12; f32 rtol 1e-5/atol 1e-5.
"""
from __future__ import annotations

import argparse
import math
import random
import sys

import torch
import bloodtorch as bt

TOL = {bt.float64: (1e-7, 1e-12), bt.float32: (1e-5, 1e-5)}

BINARY = {"add", "sub", "mul", "div", "pow", "floor_divide", "remainder",
          "maximum", "minimum", "eq", "ne", "lt", "le", "gt", "ge",
          "matmul", "mm", "bmm", "dot"}
UNARY = {"neg", "abs", "exp", "log", "sqrt", "sin", "cos", "tanh", "relu", "sigmoid",
         "floor", "ceil", "round", "trunc", "sign", "reciprocal", "square",
         "log1p", "expm1", "erf"}
REDUCE = {"sum", "mean", "prod", "argmax", "argmin", "all", "any"}
CREATE = {"zeros", "ones", "full", "eye", "arange", "linspace", "logspace", "tensor"}
VIEWS = {"reshape", "transpose", "permute", "cat", "stack", "clamp"}


def flat(x):
    if isinstance(x, list):
        out = []
        for i in x:
            out.extend(flat(i))
        return out
    return [x]


def compare(name, b, t, bdtype=bt.float64):
    bv, tv = flat(b.tolist()), flat(t.tolist())
    if len(bv) != len(tv):
        raise AssertionError(f"{name}: size {len(bv)} != {len(tv)}")
    if tuple(b.shape) != tuple(t.shape):
        raise AssertionError(f"{name}: shape {b.shape} != {tuple(t.shape)}")
    rtol, atol = TOL.get(bdtype, (1e-5, 1e-5))
    for i, (x, y) in enumerate(zip(bv, tv)):
        if isinstance(x, bool) or isinstance(y, bool):
            if bool(x) != bool(y):
                raise AssertionError(f"{name}[{i}]: {x} != {y}")
            continue
        xf, yf = float(x), float(y)
        if math.isnan(xf) and math.isnan(yf):
            continue
        if abs(xf - yf) > atol + rtol * abs(yf):
            raise AssertionError(f"{name}[{i}]: {xf} != {yf}")


def bpair(name, n=6):
    rng = random.Random(7)
    vals = [rng.uniform(0.2, 2.5) * (1 if i % 2 == 0 else -1) for i in range(n)]
    return vals


def check_binary(sym, grad=False):
    name = sym.split(".")[1]
    vals_a = bpair(name)
    vals_b = [abs(x) + 0.3 if name in ("div", "pow", "floor_divide", "remainder") else x
              for x in vals_a]
    if name in ("eq", "ne", "lt", "le", "gt", "ge"):
        ba = bt.tensor(vals_a, dtype=bt.float64)
        bb = bt.tensor(vals_b, dtype=bt.float64)
        ta = torch.tensor(vals_a, dtype=torch.float64)
        tb = torch.tensor(vals_b, dtype=torch.float64)
        compare(sym, getattr(bt, name)(ba, bb), getattr(torch, name)(ta, tb))
        return f"{sym}: ok"
    if name in ("matmul", "mm"):
        av = [[1.0, 2.0], [3.0, 4.0]]
        bv = [[5.0, 6.0], [7.0, 8.0]]
        ba, bb = bt.tensor(av, dtype=bt.float64), bt.tensor(bv, dtype=bt.float64)
        ta, tb = torch.tensor(av, dtype=torch.float64), torch.tensor(bv, dtype=torch.float64)
        compare(sym, getattr(bt, name)(ba, bb), getattr(torch, name)(ta, tb))
        return f"{sym}: ok"
    if name in ("bmm", "dot"):
        av = [[[1.0, 2.0], [3.0, 4.0]]] if name == "bmm" else [1.0, 2.0]
        bv = [[[5.0, 6.0], [7.0, 8.0]]] if name == "bmm" else [3.0, 4.0]
        ba, bb = bt.tensor(av, dtype=bt.float64), bt.tensor(bv, dtype=bt.float64)
        ta, tb = torch.tensor(av, dtype=torch.float64), torch.tensor(bv, dtype=torch.float64)
        compare(sym, getattr(bt, name)(ba, bb), getattr(torch, name)(ta, tb))
        return f"{sym}: ok"
    ba = bt.tensor(vals_a, dtype=bt.float64, requires_grad=grad)
    bb = bt.tensor(vals_b, dtype=bt.float64, requires_grad=grad)
    ta = torch.tensor(vals_a, dtype=torch.float64, requires_grad=grad)
    tb = torch.tensor(vals_b, dtype=torch.float64, requires_grad=grad)
    bo = getattr(bt, name)(ba, bb)
    to = getattr(torch, name)(ta, tb)
    compare(sym, bo, to)
    if grad:
        bo.sum().backward()
        to.sum().backward()
        compare(sym + ".grad_a", ba.grad, ta.grad)
        compare(sym + ".grad_b", bb.grad, tb.grad)
    return f"{sym}: ok" + (" (grad)" if grad else "")


def check_unary(sym, grad=False):
    name = sym.split(".")[1]
    vals = bpair(name)
    if name in ("log", "sqrt"):
        vals = [abs(x) for x in vals]
    if name in ("log1p",):
        vals = [abs(x) + 0.1 for x in vals]
    if name == "reciprocal":
        vals = [x if x != 0.0 else 1.5 for x in vals]
    ba = bt.tensor(vals, dtype=bt.float64, requires_grad=grad)
    ta = torch.tensor(vals, dtype=torch.float64, requires_grad=grad)
    bo = getattr(bt, name)(ba)
    to = getattr(torch, name)(ta)
    compare(sym, bo, to)
    if grad:
        if name in ("floor", "ceil", "round", "trunc", "sign"):
            # zero gradient; PyTorch also produces zero
            pass
        bo.sum().backward()
        to.sum().backward()
        compare(sym + ".grad", ba.grad, ta.grad)
    return f"{sym}: ok" + (" (grad)" if grad else "")


def check_reduce(sym):
    name = sym.split(".")[1]
    if name in ("argmax", "argmin", "all", "any"):
        vals = [[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]] if name in ("argmax", "argmin") else \
               [[True, False, True], [True, True, True]]
    else:
        vals = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    ba, ta = bt.tensor(vals, dtype=bt.float64), torch.tensor(vals, dtype=torch.float64)
    compare(sym, getattr(bt, name)(ba), getattr(torch, name)(ta))
    if name in ("sum", "mean"):
        compare(sym + "(dim=0)", getattr(bt, name)(ba, dim=0),
                getattr(torch, name)(ta, dim=0))
    return f"{sym}: ok"


def check_create(sym):
    name = sym.split(".")[1]
    if name == "tensor":
        vals = [[1.0, 2.0], [3.0, 4.0]]
        compare(sym, bt.tensor(vals, dtype=bt.float64), torch.tensor(vals, dtype=torch.float64))
    elif name in ("zeros", "ones"):
        compare(sym, getattr(bt, name)(2, 3, dtype=bt.float64),
                getattr(torch, name)(2, 3, dtype=torch.float64))
    elif name == "full":
        compare(sym, bt.full((2, 3), 7.0, dtype=bt.float64),
                torch.full((2, 3), 7.0, dtype=torch.float64))
    elif name == "eye":
        compare(sym, bt.eye(3, dtype=bt.float64), torch.eye(3, dtype=torch.float64))
    elif name == "arange":
        compare(sym, bt.arange(0.0, 5.0, 1.0, dtype=bt.float64),
                torch.arange(0.0, 5.0, 1.0, dtype=torch.float64))
    elif name == "linspace":
        compare(sym, bt.linspace(-1.0, 1.0, 5, dtype=bt.float64),
                torch.linspace(-1.0, 1.0, 5, dtype=torch.float64))
    elif name == "logspace":
        compare(sym, bt.logspace(0.0, 2.0, 3, dtype=bt.float64),
                torch.logspace(0.0, 2.0, 3, dtype=torch.float64))
    return f"{sym}: ok"


def check_view(sym):
    name = sym.split(".")[1]
    vals = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    if name == "reshape":
        compare(sym, bt.tensor(vals).reshape(3, 2), torch.tensor(vals).reshape(3, 2))
    elif name == "transpose":
        compare(sym, bt.tensor(vals).transpose(0, 1), torch.tensor(vals).transpose(0, 1))
    elif name == "permute":
        compare(sym, bt.tensor(vals).permute(1, 0), torch.tensor(vals).permute(1, 0))
    elif name == "cat":
        b = [[7.0, 8.0, 9.0]]
        compare(sym, bt.cat([bt.tensor(vals), bt.tensor(b)], 0),
                torch.cat([torch.tensor(vals), torch.tensor(b)], 0))
    elif name == "stack":
        compare(sym, bt.stack([bt.tensor(vals), bt.tensor(vals)], 0),
                torch.stack([torch.tensor(vals), torch.tensor(vals)], 0))
    elif name == "clamp":
        compare(sym, bt.tensor(vals).clamp(1.5, 5.0), torch.tensor(vals).clamp(1.5, 5.0))
    return f"{sym}: ok"


def run_symbol(sym, grad=False):
    if not sym.startswith("torch."):
        raise ValueError("symbols look like torch.<name>")
    name = sym.split(".", 1)[1]
    if name in BINARY:
        return check_binary(sym, grad)
    if name in UNARY:
        return check_unary(sym, grad)
    if name in REDUCE:
        return check_reduce(sym)
    if name in CREATE:
        return check_create(sym)
    if name in VIEWS:
        return check_view(sym)
    raise ValueError(f"no harness check registered for {sym}")


def all_symbols():
    return (["torch." + n for n in sorted(BINARY | UNARY | REDUCE | CREATE | VIEWS)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol")
    ap.add_argument("--grad", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for s in all_symbols():
            print(s)
        return 0
    symbols = all_symbols() if args.all else ([args.symbol] if args.symbol else [])
    if not symbols:
        ap.error("pass --symbol, --all, or --list")
    failures = 0
    for sym in symbols:
        try:
            print(run_symbol(sym, grad=args.grad))
        except Exception as exc:
            failures += 1
            print(f"FAIL {sym}: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(f"harness: {len(symbols)} symbols, {failures} failures")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
