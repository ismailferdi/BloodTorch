#!/usr/bin/env python3
"""Differential tests comparing BloodTorch against pinned PyTorch (2.16.0+cpu).

Run with the reference venv:  PYTHONPATH=python .venv/bin/python tests/compatibility/diff_core.py
Requires torch; ordinary BloodTorch builds/tests do not need PyTorch.
"""
import math
import random
import sys
import traceback

import torch
import bloodtorch as bt

FAILURES = []
CHECKS = 0


def fail(name, msg):
    FAILURES.append(f"{name}: {msg}")


def values_of(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    return x


def compare_tensor(name, b, t, rtol=1e-4, atol=1e-5, check_dtype=True,
                   check_shape=True, check_stride=False):
    global CHECKS
    CHECKS += 1
    try:
        bs = tuple(b.shape)
        ts = tuple(t.shape)
        if check_shape and bs != ts:
            fail(name, f"shape {bs} != torch {ts}")
            return
        if check_dtype:
            bd = str(b.dtype).split(".")[-1]
            td = str(t.dtype).replace("torch.", "")
            if bd != td:
                fail(name, f"dtype {bd} != torch {td}")
                return
        if check_stride:
            if tuple(b.strides) != tuple(t.stride()):
                fail(name, f"strides {tuple(b.strides)} != torch {tuple(t.stride())}")
        bv = b.tolist()
        tv = t.tolist()

        def walk(bx, tx, path):
            if isinstance(bx, list):
                if not isinstance(tx, list) or len(bx) != len(tx):
                    fail(name, f"shape mismatch at {path}")
                    return
                for i, (bv_i, tv_i) in enumerate(zip(bx, tx)):
                    walk(bv_i, tv_i, path + [i])
            else:
                if isinstance(bx, bool) or isinstance(tx, bool):
                    if bool(bx) != bool(tx):
                        fail(name, f"{path}: {bx} != {tx}")
                    return
                if isinstance(tx, complex) or isinstance(bx, complex):
                    if abs(complex(bx) - complex(tx)) > atol + rtol * abs(complex(tx)):
                        fail(name, f"{path}: {bx} != {tx}")
                    return
                if math.isnan(float(bx)) and math.isnan(float(tx)):
                    return
                if math.isinf(float(bx)) or math.isinf(float(tx)):
                    if float(bx) != float(tx):
                        fail(name, f"{path}: {bx} != {tx}")
                    return
                if abs(float(bx) - float(tx)) > atol + rtol * abs(float(tx)):
                    fail(name, f"{path}: {bx} != {tx} (tol {rtol},{atol})")
        walk(bv, tv, [])
    except Exception as e:
        fail(name, f"exception: {e}\n{traceback.format_exc()}")


def compare_scalar(name, b, t, tol=1e-5):
    global CHECKS
    CHECKS += 1
    bv = float(b.item() if hasattr(b, "item") else b)
    tv = float(t.item() if hasattr(t, "item") else t)
    if math.isnan(bv) and math.isnan(tv):
        return
    if abs(bv - tv) > tol + tol * abs(tv):
        fail(name, f"{bv} != {tv}")


def run(name, fn):
    try:
        fn()
    except Exception as e:
        fail(name, f"raised {type(e).__name__}: {e}\n{traceback.format_exc()}")


# ---- dtype promotion table --------------------------------------------------
def test_promotion():
    dtypes = [
        (bt.bool, torch.bool), (bt.uint8, torch.uint8), (bt.int8, torch.int8),
        (bt.int16, torch.int16), (bt.int32, torch.int32), (bt.int64, torch.int64),
        (bt.float16, torch.float16), (bt.bfloat16, torch.bfloat16),
        (bt.float32, torch.float32), (bt.float64, torch.float64),
        (bt.complex64, torch.complex64), (bt.complex128, torch.complex128),
    ]
    for bd, td in dtypes:
        for bd2, td2 in dtypes:
            global CHECKS
            CHECKS += 1
            try:
                bres = str(bt.add(bt.zeros(1, dtype=bd), bt.zeros(1, dtype=bd2)).dtype).split(".")[-1]
            except Exception as e:
                bres = f"ERR:{e}"
            tres = str(torch.add(torch.zeros(1, dtype=td), torch.zeros(1, dtype=td2))).split("(")[1].split(")")[0] if False else str(torch.promote_types(td, td2)).replace("torch.", "")
            if bres != tres:
                fail(f"promote({bd.name},{bd2.name})", f"{bres} != torch {tres}")


def test_creation():
    compare_tensor("zeros_f32", bt.zeros(2, 3), torch.zeros(2, 3))
    compare_tensor("zeros_i64", bt.zeros(2, 3, dtype=bt.int64), torch.zeros(2, 3, dtype=torch.int64))
    compare_tensor("ones_f64", bt.ones(2, 3, dtype=bt.float64), torch.ones(2, 3, dtype=torch.float64))
    compare_tensor("full_i32", bt.full((2, 2), 5, dtype=bt.int32), torch.full((2, 2), 5, dtype=torch.int32))
    compare_tensor("eye", bt.eye(3, 4), torch.eye(3, 4))
    compare_tensor("arange_i64", bt.arange(0, 10, 2), torch.arange(0, 10, 2))
    compare_tensor("arange_f32", bt.arange(0.0, 1.0, 0.25, dtype=bt.float32),
                   torch.arange(0.0, 1.0, 0.25, dtype=torch.float32))
    compare_tensor("arange_desc", bt.arange(5.0, 0.0, -1.0, dtype=bt.float32),
                   torch.arange(5.0, 0.0, -1.0, dtype=torch.float32))
    compare_tensor("linspace", bt.linspace(-1, 1, 7), torch.linspace(-1, 1, 7))
    compare_tensor("logspace", bt.logspace(0, 3, 4), torch.logspace(0, 3, 4))
    compare_tensor("linspace_f64", bt.linspace(0, 1, 5, dtype=bt.float64),
                   torch.linspace(0, 1, 5, dtype=torch.float64))


def test_binary():
    rng = random.Random(1234)
    af = [rng.uniform(-3, 3) for _ in range(12)]
    bf = [rng.uniform(-3, 3) for _ in range(12)]
    for dtype_b, dtype_t in [(bt.float32, torch.float32), (bt.float64, torch.float64)]:
        for op_name in ["add", "sub", "mul", "div", "maximum", "minimum", "remainder", "floor_divide"]:
            def run_op(op_name=op_name, dtype_b=dtype_b, dtype_t=dtype_t):
                ba = bt.tensor(af, dtype=dtype_b).reshape(3, 4)
                bb = bt.tensor(bf, dtype=dtype_b).reshape(3, 4)
                ta = torch.tensor(af, dtype=dtype_t).reshape(3, 4)
                tb = torch.tensor(bf, dtype=dtype_t).reshape(3, 4)
                bres = getattr(bt, op_name)(ba, bb)
                tres = getattr(torch, op_name)(ta, tb)
                compare_tensor(f"{op_name}_{dtype_b.name}", bres, tres, rtol=1e-4 if dtype_b == bt.float32 else 1e-10, atol=1e-5)
            run(f"binary_{op_name}_{dtype_b.name}", run_op)
    # positive base pow
    ap = [abs(v) + 0.1 for v in af]
    for op_name in ["pow"]:
        run(f"binary_{op_name}_f32", lambda: compare_tensor(
            "pow_f32",
            bt.pow(bt.tensor(ap), bt.tensor([abs(x) + 0.1 for x in bf])),
            torch.pow(torch.tensor(ap), torch.tensor([abs(x) + 0.1 for x in bf])),
        ))
    # integer arithmetic
    ai = [rng.randint(-10, 10) for _ in range(12)]
    bi = [rng.choice([-5, -2, -1, 1, 2, 3, 5]) for _ in range(12)]
    for op_name in ["add", "sub", "mul", "floor_divide", "remainder", "maximum", "minimum"]:
        def run_iop(op_name=op_name):
            compare_tensor(f"{op_name}_i64",
                           getattr(bt, op_name)(bt.tensor(ai, dtype=bt.int64), bt.tensor(bi, dtype=bt.int64)),
                           getattr(torch, op_name)(torch.tensor(ai, dtype=torch.int64), torch.tensor(bi, dtype=torch.int64)),
                           rtol=0, atol=0)
        run(f"int_{op_name}", run_iop)
    # integer true division promotes to float32
    compare_tensor("div_i64", bt.div(bt.tensor([1, 2, 3], dtype=bt.int64), bt.tensor([2, 2, 2], dtype=bt.int64)),
                   torch.div(torch.tensor([1, 2, 3], dtype=torch.int64), torch.tensor([2, 2, 2], dtype=torch.int64)))
    # broadcasting
    run("broadcast_add", lambda: compare_tensor(
        "broadcast_add",
        bt.tensor([[1.0], [2.0], [3.0]]) + bt.tensor([10.0, 20.0, 30.0, 40.0]),
        torch.tensor([[1.0], [2.0], [3.0]]) + torch.tensor([10.0, 20.0, 30.0, 40.0]),
    ))


def test_unary():
    xs = [-2.5, -1.0, -0.2, 0.0, 0.3, 1.0, 2.5]
    for op in ["neg", "abs", "exp", "log", "sqrt", "sin", "cos", "tanh", "relu", "sigmoid",
               "floor", "ceil", "round", "trunc", "sign", "reciprocal", "square",
               "log1p", "expm1", "erf"]:
        def run_u(op=op):
            vals = list(xs)
            if op in ("log", "sqrt"):
                vals = [abs(x) + 0.1 for x in xs]
            if op in ("log1p",):
                vals = [x + 0.5 for x in xs]  # > -1
            if op == "reciprocal":
                vals = [x if x != 0.0 else 1.5 for x in xs]
            compare_tensor(f"unary_{op}_f64",
                           getattr(bt, op)(bt.tensor(vals, dtype=bt.float64)),
                           getattr(torch, op)(torch.tensor(vals, dtype=torch.float64)),
                           rtol=1e-9, atol=1e-12)
        run(f"unary_{op}", run_u)
    # ints abs/neg wrap and relu errors for bool handled elsewhere
    compare_tensor("abs_i64", bt.abs(bt.tensor([-3, 0, 4], dtype=bt.int64)),
                   torch.abs(torch.tensor([-3, 0, 4], dtype=torch.int64)), rtol=0, atol=0)
    compare_tensor("neg_i64", bt.neg(bt.tensor([-3, 0, 4], dtype=bt.int64)),
                   torch.neg(torch.tensor([-3, 0, 4], dtype=torch.int64)), rtol=0, atol=0)


def test_reductions():
    vals = [[1.5, -2.0, 3.0], [4.0, 0.5, -1.5]]
    for dtype_b, dtype_t, tol in [(bt.float32, torch.float32, 1e-5), (bt.float64, torch.float64, 1e-12)]:
        run(f"sum_{dtype_b.name}", lambda: compare_tensor(
            f"sum_{dtype_b.name}",
            bt.sum(bt.tensor(vals, dtype=dtype_b)), torch.sum(torch.tensor(vals, dtype=dtype_t)), tol, tol))
        run(f"mean_{dtype_b.name}", lambda: compare_tensor(
            f"mean_{dtype_b.name}",
            bt.mean(bt.tensor(vals, dtype=dtype_b)), torch.mean(torch.tensor(vals, dtype=dtype_t)), tol, tol))
        for dim in [0, 1, -1]:
            for keepdim in [False, True]:
                run(f"sum_dim_{dtype_b.name}_{dim}_{keepdim}", lambda dim=dim, keepdim=keepdim, dtype_b=dtype_b, dtype_t=dtype_t, tol=tol: compare_tensor(
                    f"sum_dim_{dtype_b.name}_{dim}_{keepdim}",
                    bt.tensor(vals, dtype=dtype_b).sum(dim=dim, keepdim=keepdim),
                    torch.tensor(vals, dtype=dtype_t).sum(dim=dim, keepdim=keepdim), tol, tol))
                run(f"mean_dim_{dtype_b.name}_{dim}_{keepdim}", lambda dim=dim, keepdim=keepdim, dtype_b=dtype_b, dtype_t=dtype_t, tol=tol: compare_tensor(
                    f"mean_dim_{dtype_b.name}_{dim}_{keepdim}",
                    bt.tensor(vals, dtype=dtype_b).mean(dim=dim, keepdim=keepdim),
                    torch.tensor(vals, dtype=dtype_t).mean(dim=dim, keepdim=keepdim), tol, tol))
    compare_tensor("sum_i64", bt.tensor([1, 2, 3], dtype=bt.int64).sum(),
                   torch.tensor([1, 2, 3], dtype=torch.int64).sum(), rtol=0, atol=0)
    compare_tensor("sum_bool", bt.tensor([True, False, True, True]).sum(),
                   torch.tensor([True, False, True, True]).sum(), rtol=0, atol=0)


def test_extra_reductions():
    vals = [[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]
    iv = [[1, 5, 3], [4, 2, 6]]
    for name in ["argmax", "argmin"]:
        run(f"{name}_all", lambda name=name: compare_tensor(
            f"{name}_all",
            getattr(bt, name)(bt.tensor(vals, dtype=bt.float64)),
            getattr(torch, name)(torch.tensor(vals, dtype=torch.float64)), rtol=0, atol=0))
        run(f"{name}_dim0", lambda name=name: compare_tensor(
            f"{name}_dim0",
            getattr(bt, name)(bt.tensor(vals, dtype=bt.float64), dim=0),
            getattr(torch, name)(torch.tensor(vals, dtype=torch.float64), dim=0), rtol=0, atol=0))
        run(f"{name}_dim1_keep", lambda name=name: compare_tensor(
            f"{name}_dim1_keep",
            getattr(bt, name)(bt.tensor(iv, dtype=bt.int64), dim=1, keepdim=True),
            getattr(torch, name)(torch.tensor(iv, dtype=torch.int64), dim=1, keepdim=True), rtol=0, atol=0))
    bv = [[True, False, True], [True, True, True]]
    for name in ["all", "any"]:
        run(f"{name}_all", lambda name=name: compare_tensor(
            f"{name}_all", getattr(bt, name)(bt.tensor(bv)), getattr(torch, name)(torch.tensor(bv)), rtol=0, atol=0))
        run(f"{name}_dim1", lambda name=name: compare_tensor(
            f"{name}_dim1", getattr(bt, name)(bt.tensor(bv), dim=1),
            getattr(torch, name)(torch.tensor(bv), dim=1), rtol=0, atol=0))
        run(f"{name}_dim0_keep", lambda name=name: compare_tensor(
            f"{name}_dim0_keep", getattr(bt, name)(bt.tensor(bv), dim=0, keepdim=True),
            getattr(torch, name)(torch.tensor(bv), dim=0, keepdim=True), rtol=0, atol=0))
    # float truthiness for all/any
    run("all_float", lambda: compare_tensor(
        "all_float", bt.all(bt.tensor([[0.0, 1.0], [0.0, 0.0]])),
        torch.all(torch.tensor([[0.0, 1.0], [0.0, 0.0]])), rtol=0, atol=0))
    run("any_float", lambda: compare_tensor(
        "any_float", bt.any(bt.tensor([[0.0, 1.0], [0.0, 0.0]]), dim=1),
        torch.any(torch.tensor([[0.0, 1.0], [0.0, 0.0]]), dim=1), rtol=0, atol=0))


def test_views():
    vals = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    expect_strides = {
        "reshape": (3, 2),
        "transpose": (2, 0),
        "permute": (2, 0),
        "unsqueeze0": (1, 2, 3),
        "unsqueeze1": (2, 1, 3),
        "unsqueeze2": (2, 3, 1),
    }
    for key, bres, tres in [
        ("reshape", bt.tensor(vals).reshape(3, 2), torch.tensor(vals).reshape(3, 2)),
        ("transpose", bt.tensor(vals).transpose(0, 1), torch.tensor(vals).transpose(0, 1)),
        ("permute", bt.tensor(vals).permute(1, 0), torch.tensor(vals).permute(1, 0)),
        ("unsqueeze0", bt.tensor(vals).unsqueeze(0), torch.tensor(vals).unsqueeze(0)),
        ("unsqueeze1", bt.tensor(vals).unsqueeze(1), torch.tensor(vals).unsqueeze(1)),
        ("unsqueeze2", bt.tensor(vals).unsqueeze(2), torch.tensor(vals).unsqueeze(2)),
        ("unsqueeze_neg1", bt.tensor(vals).unsqueeze(-1), torch.tensor(vals).unsqueeze(-1)),
        ("unsqueeze_neg2", bt.tensor(vals).unsqueeze(-2), torch.tensor(vals).unsqueeze(-2)),
        ("squeeze", bt.tensor(vals).unsqueeze(0).squeeze(), torch.tensor(vals).unsqueeze(0).squeeze()),
        ("contiguous", bt.tensor(vals).t().contiguous(), torch.tensor(vals).t().contiguous()),
        ("clone", bt.tensor(vals).t().clone(), torch.tensor(vals).t().clone()),
        ("expand", bt.tensor([[1.0], [2.0]]).expand(2, 3), torch.tensor([[1.0], [2.0]]).expand(2, 3)),
        ("slice", bt.tensor(vals)[:, 1:3], torch.tensor(vals)[:, 1:3]),
        ("select", bt.tensor(vals)[0], torch.tensor(vals)[0]),
        ("narrow", bt.tensor(vals).narrow(1, 1, 2), torch.tensor(vals).narrow(1, 1, 2)),
    ]:
        run(f"view_{key}", lambda key=key, bres=bres, tres=tres: compare_tensor(
            f"view_{key}", bres, tres, check_stride=(key in expect_strides)))
    run("cat", lambda: compare_tensor(
        "cat", bt.cat([bt.tensor(vals), bt.tensor([[7.0, 8.0, 9.0]])], 0),
        torch.cat([torch.tensor(vals), torch.tensor([[7.0, 8.0, 9.0]])], 0)))
    run("stack", lambda: compare_tensor(
        "stack", bt.stack([bt.tensor(vals), bt.tensor(vals)], 0),
        torch.stack([torch.tensor(vals), torch.tensor(vals)], 0)))


def test_matmul():
    rng = random.Random(42)
    def rv(n, m=None):
        if m is None:
            return [rng.uniform(-1, 1) for _ in range(n)]
        return [[rng.uniform(-1, 1) for _ in range(m)] for _ in range(n)]
    cases = [
        ("2d", [[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]),
        ("rect", [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        ("vec_dot", [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]),
        ("mat_vec", [[1.0, 2.0], [3.0, 4.0]], [5.0, 6.0]),
        ("vec_mat", [1.0, 2.0], [[3.0, 4.0], [5.0, 6.0]]),
    ]
    for name, a, b in cases:
        run(f"matmul_{name}", lambda name=name, a=a, b=b: compare_tensor(
            f"matmul_{name}",
            bt.matmul(bt.tensor(a, dtype=bt.float64), bt.tensor(b, dtype=bt.float64)),
            torch.matmul(torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)),
            rtol=1e-10, atol=1e-12))
    run("matmul_batched", lambda: compare_tensor(
        "matmul_batched",
        bt.matmul(bt.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], dtype=bt.float64),
                  bt.tensor([[[1.0, 0.0], [0.0, 1.0]], [[2.0, 1.0], [0.0, 3.0]]], dtype=bt.float64)),
        torch.matmul(torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]], dtype=torch.float64),
                     torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[2.0, 1.0], [0.0, 3.0]]], dtype=torch.float64)),
        rtol=1e-10, atol=1e-12))


def test_autograd():
    def bgrad(fn_b, fn_t, vals, dtype_b, dtype_t, tol=1e-4, name="grad"):
        global CHECKS
        CHECKS += 1
        bx = bt.tensor(vals, dtype=dtype_b, requires_grad=True)
        tx = torch.tensor(vals, dtype=dtype_t, requires_grad=True)
        bo = fn_b(bx)
        to = fn_t(tx)
        compare_tensor(f"{name}_out", bo, to, rtol=tol, atol=tol)
        bo.sum().backward()
        to.sum().backward()
        compare_tensor(f"{name}_grad", bx.grad, tx.grad, rtol=tol, atol=tol)

    v = [0.7, -1.2, 2.3, 0.0]
    bf = lambda x: x * x + x.sin()
    tf = lambda x: x * x + torch.sin(x)
    run("grad_basic", lambda: bgrad(bf, tf, v, bt.float64, torch.float64, 1e-9, "grad_basic"))
    run("grad_exp_log", lambda: bgrad(
        lambda x: (x * x + 1.0).log(), lambda x: torch.log(x * x + 1.0),
        v, bt.float64, torch.float64, 1e-9, "grad_exp_log"))
    run("grad_pow", lambda: bgrad(
        lambda x: (x + 3.0) ** (x * 0.0 + 3.0), lambda x: (x + 3.0) ** (x * 0.0 + 3.0),
        v, bt.float64, torch.float64, 1e-8, "grad_pow"))
    run("grad_broadcast", lambda: bgrad(
        lambda x: x * bt.tensor([[1.5], [2.0]]), lambda x: x * torch.tensor([[1.5], [2.0]]),
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], bt.float64, torch.float64, 1e-9, "grad_broadcast"))
    run("grad_matmul", lambda: bgrad(
        lambda x: x @ bt.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=bt.float64),
        lambda x: x @ torch.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=torch.float64),
        [[1.0, 2.0], [3.0, 4.0]], bt.float64, torch.float64, 1e-9, "grad_matmul"))
    run("grad_maximum", lambda: bgrad(
        lambda x: bt.maximum(x, bt.tensor([0.0, 0.0, 0.0, 0.0], dtype=bt.float64)),
        lambda x: torch.maximum(x, torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float64)),
        v, bt.float64, torch.float64, 1e-9, "grad_maximum"))
    run("grad_relu_sigmoid_tanh", lambda: bgrad(
        lambda x: bt.tanh(bt.sigmoid(bt.relu(x))),
        lambda x: torch.tanh(torch.sigmoid(torch.relu(x))),
        v, bt.float64, torch.float64, 1e-9, "grad_act"))
    run("grad_slice", lambda: bgrad(
        lambda x: x.reshape(2, 2)[:, 1], lambda x: x.reshape(2, 2)[:, 1],
        [1.0, 2.0, 3.0, 4.0], bt.float64, torch.float64, 1e-9, "grad_slice"))
    run("grad_cat", lambda: bgrad(
        lambda x: bt.cat([x, x * 2.0], 0), lambda x: torch.cat([x, x * 2.0], 0),
        [1.0, 2.0], bt.float64, torch.float64, 1e-9, "grad_cat"))
    run("grad_extended_unary", lambda: bgrad(
        lambda x: (bt.square(x) + bt.reciprocal(x) + bt.log1p(x) + bt.expm1(x) + bt.erf(x)),
        lambda x: (torch.square(x) + torch.reciprocal(x) + torch.log1p(x) + torch.expm1(x) + torch.erf(x)),
        [0.7, 1.2, 2.3], bt.float64, torch.float64, 1e-9, "grad_ext_unary"))
    run("grad_clamp", lambda: bgrad(
        lambda x: bt.clamp(x, -1.0, 1.5),
        lambda x: torch.clamp(x, -1.0, 1.5),
        [-2.0, 0.5, 2.0], bt.float64, torch.float64, 1e-9, "grad_clamp"))
    run("grad_floor_sign_zero", lambda: bgrad(
        lambda x: bt.floor(x) + bt.sign(x),
        lambda x: torch.floor(x) + torch.sign(x),
        [-1.3, 0.0, 2.7], bt.float64, torch.float64, 1e-9, "grad_floor_sign"))
    run("grad_unsqueeze_permute", lambda: bgrad(
        lambda x: x.reshape(2, 2).t().unsqueeze(0), lambda x: x.reshape(2, 2).t().unsqueeze(0),
        [1.0, 2.0, 3.0, 4.0], bt.float64, torch.float64, 1e-9, "grad_perm"))



def test_comparisons():
    af = [-2.0, 0.0, 3.0, float("nan")]
    bf = [-1.0, 0.0, 2.0, 1.0]
    for op in ["eq", "ne", "lt", "le", "gt", "ge"]:
        def run_cmp(op=op):
            bres = getattr(bt, op)(bt.tensor(af, dtype=bt.float64), bt.tensor(bf, dtype=bt.float64))
            tres = getattr(torch, op)(torch.tensor(af, dtype=torch.float64), torch.tensor(bf, dtype=torch.float64))
            compare_tensor(f"cmp_f64_{op}", bres, tres, rtol=0, atol=0)
        run(f"comparison_f64_{op}", run_cmp)
    ai = [-3, 0, 5]
    bi = [-2, 0, 7]
    for op in ["eq", "ne", "lt", "le", "gt", "ge"]:
        def run_icmp(op=op):
            compare_tensor(f"cmp_i64_{op}",
                           getattr(bt, op)(bt.tensor(ai, dtype=bt.int64), bt.tensor(bi, dtype=bt.int64)),
                           getattr(torch, op)(torch.tensor(ai, dtype=torch.int64), torch.tensor(bi, dtype=torch.int64)),
                           rtol=0, atol=0)
        run(f"comparison_i64_{op}", run_icmp)
    ba = [True, True, False]
    bb = [True, False, False]
    for op in ["eq", "ne", "lt", "le", "gt", "ge"]:
        def run_bcmp(op=op):
            compare_tensor(f"cmp_bool_{op}",
                           getattr(bt, op)(bt.tensor(ba), bt.tensor(bb)),
                           getattr(torch, op)(torch.tensor(ba), torch.tensor(bb)),
                           rtol=0, atol=0)
        run(f"comparison_bool_{op}", run_bcmp)
    # broadcasting comparisons
    run("comparison_broadcast", lambda: compare_tensor(
        "cmp_broadcast",
        bt.gt(bt.tensor([[1.0], [3.0]]), bt.tensor([2.0, 0.0])),
        torch.gt(torch.tensor([[1.0], [3.0]]), torch.tensor([2.0, 0.0])),
        rtol=0, atol=0))


def test_clamp():
    vals = [-3.0, -1.0, 0.0, 1.0, 3.0]
    run("clamp_f64", lambda: compare_tensor(
        "clamp_f64",
        bt.clamp(bt.tensor(vals, dtype=bt.float64), -1.5, 2.0),
        torch.clamp(torch.tensor(vals, dtype=torch.float64), -1.5, 2.0),
        rtol=0, atol=0))
    run("clamp_min_only", lambda: compare_tensor(
        "clamp_min_only",
        bt.tensor(vals, dtype=bt.float64).clamp(min=0.0),
        torch.tensor(vals, dtype=torch.float64).clamp(min=0.0), rtol=0, atol=0))


def test_error_paths():
    # Shape mismatch / invalid reshape / invalid dim / non-differentiable errors.
    e = bt.zeros(2, 3)
    for name, fn in [
        ("reshape_bad_numel", lambda: e.reshape(4, 2)),
        ("bad_dim", lambda: bt.sum(e, dim=5)),
        ("broadcast_mismatch", lambda: bt.add(bt.zeros(2, 3), bt.zeros(2, 2))),
        ("int_requires_grad", lambda: bt.tensor([1, 2], requires_grad=True)),
    ]:
        global CHECKS
        CHECKS += 1
        threw = False
        try:
            fn()
        except bt.BloodTorchError as exc:
            threw = True
            if exc.code == 0:
                fail(name, "error without status code")
        except Exception:
            threw = True
        if not threw:
            fail(name, "BloodTorch did not raise")

def main():
    for fn in [test_promotion, test_creation, test_binary, test_unary, test_reductions,
               test_extra_reductions, test_views, test_matmul, test_autograd,
               test_comparisons, test_clamp,
               test_error_paths]:
        fn()
    print(f"differential checks: {CHECKS}, failures: {len(FAILURES)}")
    for f in FAILURES[:40]:
        print(" FAIL", f)
    if len(FAILURES) > 40:
        print(f" ... and {len(FAILURES) - 40} more failures")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
