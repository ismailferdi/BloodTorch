"""BloodTorch: a CPU-first PyTorch rewrite powered by the Blood engine.

The Python layer is a thin frontend; tensor storage, math, views and autograd all execute in
the compiled Blood runtime (`libbloodtorch`).
"""
from __future__ import annotations

import builtins as _b

from . import _native, autograd
from ._native import BloodTorchError
from .dtype import resolve as _resolve_dtype
from .dtype import (
    dtype, bool, uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64,
    complex64, complex128, qint8, quint8, qint32, qint16, quint4x2, quint2x4,
    float, double, half, short, long, byte, int, cfloat, cdouble,
)
from .tensor import Tensor, device
from ._creation import (
    tensor, as_tensor, zeros, ones, empty, full, zeros_like, ones_like, full_like,
    eye, arange, linspace, logspace,
)
from . import _context

__version__ = "0.1.0"


def is_tensor(obj) -> bool:
    return isinstance(obj, Tensor)


def get_default_dtype() -> dtype:
    return float32


def set_default_dtype(d) -> None:
    global _default_dtype
    _default_dtype = __import__("bloodtorch.dtype", fromlist=["resolve"]).resolve(d)


_default_dtype = float32


def manual_seed(seed: int) -> None:
    _native.manual_seed(_context.default_engine(), _b.int(seed))


def seed() -> int:
    # Returns a fresh seed value and seeds the generator with it (matching torch.seed semantics
    # of reseeding; we draw the seed from the generator itself).
    h = _context.default_engine()
    import os
    s = _b.int.from_bytes(os.urandom(8), "little") & 0xFFFFFFFFFFFFFFFF
    _native.manual_seed(h, s)
    return s


def rand(*size, dtype=None, requires_grad: bool = False, device=None) -> Tensor:
    if len(size) == 1 and isinstance(size[0], (list, tuple)):
        size = tuple(size[0])
    dt = _resolve_dtype(dtype) if dtype is not None else float32
    h = _context.default_engine()
    return Tensor._wrap(h, _native.rand(h, [_b.int(s) for s in size], dt.code, requires_grad))


def randn(*size, dtype=None, requires_grad: bool = False, device=None) -> Tensor:
    if len(size) == 1 and isinstance(size[0], (list, tuple)):
        size = tuple(size[0])
    dt = _resolve_dtype(dtype) if dtype is not None else float32
    h = _context.default_engine()
    return Tensor._wrap(h, _native.randn(h, [_b.int(s) for s in size], dt.code, requires_grad))


def normal(mean, std, size=None, *, dtype=None, requires_grad: bool = False, device=None) -> Tensor:
    if size is None:
        if isinstance(mean, (_b.int, _b.float)) and isinstance(std, (_b.int, _b.float)):
            shape = []
        else:
            raise NotImplementedError("normal(mean_tensor, std_tensor) not yet supported")
    else:
        shape = [_b.int(s) for s in size]
    dt = _resolve_dtype(dtype) if dtype is not None else float32
    h = _context.default_engine()
    return Tensor._wrap(h, _native.normal(h, _b.float(mean), _b.float(std), shape, dt.code, requires_grad))


def randint(low, high, size, dtype=None, device=None) -> Tensor:
    if isinstance(size, _b.int):
        shape = [size]
    else:
        shape = [_b.int(s) for s in size]
    dt = _resolve_dtype(dtype) if dtype is not None else int64
    h = _context.default_engine()
    return Tensor._wrap(h, _native.randint(h, _b.int(low), _b.int(high), shape, dt.code))


def bernoulli(input: Tensor, p=None) -> Tensor:
    if p is None:
        p = input
        input = None
    if isinstance(p, Tensor):
        raise NotImplementedError("bernoulli with tensor probabilities not yet supported")
    if input is None:
        raise ValueError("bernoulli requires a tensor or a tensor size")
    h = input._engine
    return Tensor._wrap(h, _native.bernoulli(h, _b.float(p), list(input.shape), input.dtype.code))


def randperm(n: int, dtype=None, device=None) -> Tensor:
    dt = _resolve_dtype(dtype) if dtype is not None else int64
    if dt != int64:
        return _wrap_randperm(n).to(dt)
    return _wrap_randperm(n)


def _wrap_randperm(n: int) -> Tensor:
    h = _context.default_engine()
    return Tensor._wrap(h, _native.randperm(h, _b.int(n)))


def rand_like(input: Tensor, dtype=None, requires_grad: bool = False) -> Tensor:
    if dtype is not None and _resolve_dtype(dtype) != input.dtype:
        return rand(*input.shape, dtype=dtype, requires_grad=requires_grad)
    return Tensor._wrap(input._engine, _native.rand_like(input._engine, input._id, requires_grad))


def randn_like(input: Tensor, dtype=None, requires_grad: bool = False) -> Tensor:
    if dtype is not None and _resolve_dtype(dtype) != input.dtype:
        return randn(*input.shape, dtype=dtype, requires_grad=requires_grad)
    return Tensor._wrap(input._engine, _native.randn_like(input._engine, input._id, requires_grad))


# ---- functional operations -----------------------------------------------
def _t(x) -> Tensor:
    return x if isinstance(x, Tensor) else tensor(x)


def neg(a) -> Tensor:
    return _t(a)._unary("neg")


def abs(a) -> Tensor:
    return _t(a)._unary("abs")


def exp(a) -> Tensor:
    return _t(a)._unary("exp")


def log(a) -> Tensor:
    return _t(a)._unary("log")


def sqrt(a) -> Tensor:
    return _t(a)._unary("sqrt")


def sin(a) -> Tensor:
    return _t(a)._unary("sin")


def cos(a) -> Tensor:
    return _t(a)._unary("cos")


def tanh(a) -> Tensor:
    return _t(a)._unary("tanh")


def relu(a) -> Tensor:
    return _t(a)._unary("relu")


def sigmoid(a) -> Tensor:
    return _t(a)._unary("sigmoid")


def floor(a) -> Tensor:
    return _t(a)._unary("floor")


def ceil(a) -> Tensor:
    return _t(a)._unary("ceil")


def round(a) -> Tensor:
    return _t(a)._unary("round")


def trunc(a) -> Tensor:
    return _t(a)._unary("trunc")


def sign(a) -> Tensor:
    return _t(a)._unary("sign")


def reciprocal(a) -> Tensor:
    return _t(a)._unary("reciprocal")


def square(a) -> Tensor:
    return _t(a)._unary("square")


def log1p(a) -> Tensor:
    return _t(a)._unary("log1p")


def expm1(a) -> Tensor:
    return _t(a)._unary("expm1")


def erf(a) -> Tensor:
    return _t(a)._unary("erf")


def clamp(a, min=None, max=None) -> Tensor:
    return _t(a).clamp(min, max)


def add(a, b, alpha=1) -> Tensor:
    return _t(a)._binary("add", b)


def sub(a, b, alpha=1) -> Tensor:
    return _t(a)._binary("sub", b)


def mul(a, b) -> Tensor:
    return _t(a)._binary("mul", b)


def div(a, b) -> Tensor:
    return _t(a)._binary("div", b)


def pow(a, b) -> Tensor:
    return _t(a)._binary("pow", b)


def floor_divide(a, b) -> Tensor:
    return _t(a)._binary("floor_divide", b)


def remainder(a, b) -> Tensor:
    return _t(a)._binary("remainder", b)


def maximum(a, b) -> Tensor:
    return _t(a)._binary("maximum", b)


def minimum(a, b) -> Tensor:
    return _t(a)._binary("minimum", b)


def eq(a, b) -> Tensor:
    return _t(a)._binary("eq", b)


def ne(a, b) -> Tensor:
    return _t(a)._binary("ne", b)


def lt(a, b) -> Tensor:
    return _t(a)._binary("lt", b)


def le(a, b) -> Tensor:
    return _t(a)._binary("le", b)


def gt(a, b) -> Tensor:
    return _t(a)._binary("gt", b)


def ge(a, b) -> Tensor:
    return _t(a)._binary("ge", b)


def matmul(a, b) -> Tensor:
    return _t(a)._binary("matmul", b)


def mm(a, b) -> Tensor:
    return _t(a)._binary("mm", b)


def bmm(a, b) -> Tensor:
    return _t(a)._binary("bmm", b)


def dot(a, b) -> Tensor:
    return _t(a)._binary("dot", b)


def cat(tensors, dim: int = 0) -> Tensor:
    tensors = list(tensors)
    if not tensors:
        raise ValueError("cat expects a non-empty tensor sequence")
    engine = tensors[0]._engine
    return Tensor._wrap(engine, _native.cat(engine, [t._id for t in tensors], dim))


def stack(tensors, dim: int = 0) -> Tensor:
    tensors = list(tensors)
    if not tensors:
        raise ValueError("stack expects a non-empty tensor sequence")
    return cat([t.unsqueeze(dim) for t in tensors], dim)


def reshape(a, *shape) -> Tensor:
    return _t(a).reshape(*shape)


def transpose(a, dim0: int, dim1: int) -> Tensor:
    return _t(a).transpose(dim0, dim1)


def permute(a, *dims) -> Tensor:
    return _t(a).permute(*dims)


def sum(a, dim=None, keepdim: bool = False) -> Tensor:
    return _t(a).sum(dim=dim, keepdim=keepdim)


def mean(a, dim=None, keepdim: bool = False) -> Tensor:
    return _t(a).mean(dim=dim, keepdim=keepdim)


def prod(a) -> Tensor:
    return _t(a).prod()


def argmax(a, dim=None, keepdim: bool = False) -> Tensor:
    return _t(a).argmax(dim=dim, keepdim=keepdim)


def argmin(a, dim=None, keepdim: bool = False) -> Tensor:
    return _t(a).argmin(dim=dim, keepdim=keepdim)


def all(a, dim=None, keepdim: bool = False) -> Tensor:
    return _t(a).all(dim=dim, keepdim=keepdim)


def any(a, dim=None, keepdim: bool = False) -> Tensor:
    return _t(a).any(dim=dim, keepdim=keepdim)


# no_grad etc. are exposed at top level like PyTorch
no_grad = autograd.no_grad
enable_grad = autograd.enable_grad
set_grad_enabled = autograd.set_grad_enabled
inference_mode = autograd.inference_mode
