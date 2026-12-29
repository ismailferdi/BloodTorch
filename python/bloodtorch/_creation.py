"""Tensor factory functions mirroring torch's creation APIs."""
from __future__ import annotations

from . import _native as _n
from . import _context
import importlib as _importlib
_dt = _importlib.import_module(__package__ + ".dtype")
from .tensor import Tensor, _infer_shape

def _infer_dtype(flat: list):
    has_complex = has_float = has_int = has_bool = False
    for v in flat:
        if isinstance(v, complex):
            has_complex = True
        elif isinstance(v, bool):
            has_bool = True
        elif isinstance(v, (int, float)):
            if isinstance(v, int):
                has_int = True
            else:
                has_float = True
        else:
            raise TypeError(f"unsupported tensor element type: {type(v).__name__}")
    if has_complex or has_float:
        return _dt.float32
    if has_int:
        return _dt.int64
    if has_bool:
        return _dt.bool
    return _dt.float32


def _broadcast_element(v, dt):
    if dt == _dt.bool:
        return bool(v)
    if dt.is_floating_point or dt.is_complex:
        return float(v)
    return int(v)


def tensor(data, dtype=None, requires_grad: bool = False, device=None, pin_memory: bool = False) -> Tensor:
    _ = device, pin_memory
    if isinstance(data, Tensor):
        t = data.clone() if dtype is None else data.to(dtype)
        if requires_grad:
            t.requires_grad_(True)
        return t
    shape, flat = _infer_shape(data)
    if not flat:
        shape = list(shape)
    dt = _dt.resolve(dtype) if dtype is not None else _infer_dtype(flat)
    flat = [_broadcast_element(v, dt) for v in flat]
    h = _context.default_engine()
    if dt == _dt.bool:
        tid = _n.tensor_bool(h, [1 if v else 0 for v in flat], shape, dt.code, requires_grad)
    elif dt.is_floating_point or dt.is_complex:
        tid = _n.tensor_f64(h, [float(v) for v in flat], shape, dt.code, requires_grad)
    else:
        tid = _n.tensor_i64(h, [int(v) for v in flat], shape, dt.code, requires_grad)
    return Tensor._wrap(h, tid)


def as_tensor(data, dtype=None, device=None) -> Tensor:
    return tensor(data, dtype=dtype, device=device)


def zeros(*size, dtype=None, requires_grad: bool = False, device=None, **kwargs) -> Tensor:
    if len(size) == 1 and isinstance(size[0], (list, tuple)):
        size = tuple(size[0])
    dt = _dt.resolve(dtype) if dtype is not None else _dt.float32
    h = _context.default_engine()
    tid = _n.zeros(h, [int(s) for s in size], dt.code, requires_grad)
    return Tensor._wrap(h, tid)


def ones(*size, dtype=None, requires_grad: bool = False, device=None) -> Tensor:
    if len(size) == 1 and isinstance(size[0], (list, tuple)):
        size = tuple(size[0])
    dt = _dt.resolve(dtype) if dtype is not None else _dt.float32
    h = _context.default_engine()
    tid = _n.ones(h, [int(s) for s in size], dt.code, requires_grad)
    return Tensor._wrap(h, tid)


def empty(*size, dtype=None, device=None, requires_grad: bool = False) -> Tensor:
    if len(size) == 1 and isinstance(size[0], (list, tuple)):
        size = tuple(size[0])
    dt = _dt.resolve(dtype) if dtype is not None else _dt.float32
    h = _context.default_engine()
    tid = _n.empty(h, [int(s) for s in size], dt.code)
    t = Tensor._wrap(h, tid)
    if requires_grad:
        t.requires_grad_(True)
    return t


def full(size, fill_value, dtype=None, requires_grad: bool = False, device=None) -> Tensor:
    if isinstance(size, int):
        shape = [size]
    else:
        shape = [int(s) for s in size]
    dt = _dt.resolve(dtype) if dtype is not None else _infer_dtype([fill_value])
    h = _context.default_engine()
    tid = _n.full(h, shape, float(fill_value), dt.code, requires_grad)
    return Tensor._wrap(h, tid)


def zeros_like(input: Tensor, dtype=None, requires_grad: bool = False) -> Tensor:
    dt = _dt.resolve(dtype) if dtype is not None else input.dtype
    if dt != input.dtype:
        return zeros(*input.shape, dtype=dt, requires_grad=requires_grad)
    return Tensor._wrap(input._engine, _n.zeros_like(input._engine, input._id, requires_grad))


def ones_like(input: Tensor, dtype=None, requires_grad: bool = False) -> Tensor:
    dt = _dt.resolve(dtype) if dtype is not None else input.dtype
    if dt != input.dtype:
        return ones(*input.shape, dtype=dt, requires_grad=requires_grad)
    return Tensor._wrap(input._engine, _n.ones_like(input._engine, input._id, requires_grad))


def full_like(input: Tensor, fill_value, dtype=None, requires_grad: bool = False) -> Tensor:
    dt = _dt.resolve(dtype) if dtype is not None else input.dtype
    return full(input.shape, fill_value, dtype=dt, requires_grad=requires_grad)


def eye(n: int, m: int | None = None, dtype=None, requires_grad: bool = False, device=None) -> Tensor:
    if m is None:
        m = n
    dt = _dt.resolve(dtype) if dtype is not None else _dt.float32
    h = _context.default_engine()
    tid = _n.eye(h, int(n), int(m), dt.code, requires_grad)
    return Tensor._wrap(h, tid)


def arange(start, end=None, step: float | int = 1, dtype=None, requires_grad: bool = False,
           device=None) -> Tensor:
    if end is None:
        end = start
        start = 0
    if dtype is None:
        if isinstance(start, float) or isinstance(end, float) or isinstance(step, float):
            dt = _dt.float32
        else:
            dt = _dt.int64
    else:
        dt = _dt.resolve(dtype)
    h = _context.default_engine()
    tid = _n.arange(h, float(start), float(end), float(step), dt.code, requires_grad)
    return Tensor._wrap(h, tid)


def linspace(start: float, end: float, steps: int, dtype=None, requires_grad: bool = False,
             device=None) -> Tensor:
    dt = _dt.resolve(dtype) if dtype is not None else _dt.float32
    h = _context.default_engine()
    tid = _n.linspace(h, float(start), float(end), int(steps), dt.code, requires_grad)
    return Tensor._wrap(h, tid)


def logspace(start: float, end: float, steps: int, base: float = 10.0, dtype=None,
             requires_grad: bool = False, device=None) -> Tensor:
    dt = _dt.resolve(dtype) if dtype is not None else _dt.float32
    h = _context.default_engine()
    tid = _n.logspace(h, float(start), float(end), int(steps), float(base), dt.code, requires_grad)
    return Tensor._wrap(h, tid)
