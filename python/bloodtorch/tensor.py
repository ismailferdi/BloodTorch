"""Tensor class: a thin Python wrapper over engine-owned tensor metadata."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

from . import _native as _n
from . import _context
import importlib as _importlib
_dt = _importlib.import_module(__package__ + ".dtype")
from .dtype import dtype as DType


class device:
    """Minimal device descriptor (CPU only in this release)."""
    __slots__ = ("type", "index")

    def __init__(self, spec: str = "cpu", index: int | None = None):
        self.type = spec
        self.index = index

    def __eq__(self, other) -> bool:
        if isinstance(other, device):
            return self.type == other.type and self.index == other.index
        if isinstance(other, str):
            return str(self) == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.type, self.index))

    def __repr__(self) -> str:
        if self.index is None:
            return f"device(type='{self.type}')"
        return f"device(type='{self.type}', index={self.index})"

    def __str__(self) -> str:
        return self.type if self.index is None else f"{self.type}:{self.index}"


def _resolve_device(value) -> device:
    if value is None:
        return device("cpu")
    if isinstance(value, device):
        return value
    if isinstance(value, str):
        if value.startswith("cpu"):
            return device("cpu")
        raise ValueError(f"BloodTorch first release is CPU-only; got device {value!r}")
    raise TypeError(f"invalid device: {value!r}")


def _flatten_flat(data, out: list):
    if isinstance(data, (list, tuple)):
        for item in data:
            _flatten_flat(item, out)
    else:
        out.append(data)


def _infer_shape(data) -> tuple[list[int], list]:
    shape: list[int] = []
    cur = data
    while isinstance(cur, (list, tuple)):
        shape.append(len(cur))
        if len(cur) == 0:
            break
        cur = cur[0]
    flat: list = []
    _flatten_flat(data, flat)
    return shape, flat


def _scalar_dtype(value, ref: DType) -> DType:
    if isinstance(value, bool):
        if ref.is_floating_point or ref.is_complex:
            return ref
        return _dt.bool
    if isinstance(value, int):
        if ref.is_floating_point or ref.is_complex or ref.is_signed:
            return ref
        if ref.code in (1,):  # uint8 wraps; scalar int promotes to int64
            return _dt.int64
        return _dt.int64
    if isinstance(value, float):
        if ref.is_floating_point or ref.is_complex:
            return ref
        return _dt.float32
    if isinstance(value, complex):
        return _dt.complex128 if ref is not _dt.complex64 else ref
    raise TypeError(f"unsupported scalar type: {type(value).__name__}")


def _reshape_list(values: list, shape: list[int]):
    if not shape:
        return values[0]
    if len(shape) == 1:
        return values
    chunk = 1
    for d in shape[1:]:
        chunk *= d
    return [_reshape_list(values[i * chunk:(i + 1) * chunk], shape[1:])
            for i in range(shape[0])]


class Tensor:
    """A strided multidimensional array backed by the native Blood engine."""

    __slots__ = ("_engine", "_id")
    __array_priority__ = 1000

    def __init__(self, engine: int | None = None, _id: int | None = None):
        if engine is None:
            engine = _context.default_engine()
        self._engine = engine
        self._id = _id

    @classmethod
    def _wrap(cls, engine: int, tid: int) -> "Tensor":
        t = object.__new__(cls)
        t._engine = engine
        t._id = int(tid)
        return t

    # ---- metadata -------------------------------------------------
    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(_n.copy_shape(self._engine, self._id))

    @property
    def strides(self) -> tuple[int, ...]:
        return tuple(_n.copy_strides(self._engine, self._id))

    @property
    def ndim(self) -> int:
        return _n.ndim(self._engine, self._id)

    def dim(self) -> int:
        return self.ndim

    def size(self, dim: int | None = None):
        s = self.shape
        if dim is None:
            return s
        return s[dim]

    def numel(self) -> int:
        return _n.numel(self._engine, self._id)

    @property
    def dtype(self) -> DType:
        return _dt.from_code(_n.dtype_code(self._engine, self._id))

    @property
    def device(self) -> device:
        return device("cpu")

    @property
    def requires_grad(self) -> bool:
        return _n.flag_query("bt_tensor_requires_grad", self._engine, self._id)

    @requires_grad.setter
    def requires_grad(self, flag: bool) -> None:
        new_id = _n.set_requires_grad(self._engine, self._id, bool(flag))
        self._id = new_id

    def requires_grad_(self, requires_grad: bool = True) -> "Tensor":
        self.requires_grad = requires_grad
        return self

    @property
    def is_leaf(self) -> bool:
        return _n.flag_query("bt_tensor_is_leaf", self._engine, self._id)

    def is_contiguous(self) -> bool:
        return _n.flag_query("bt_tensor_is_contiguous", self._engine, self._id)

    def is_floating_point(self) -> bool:
        return self.dtype.is_floating_point

    def is_complex(self) -> bool:
        return self.dtype.is_complex

    @property
    def grad(self) -> "Tensor | None":
        gid = _n.grad(self._engine, self._id)
        if gid is None:
            return None
        return Tensor._wrap(self._engine, gid)

    def detach(self) -> "Tensor":
        return Tensor._wrap(self._engine, _n.unary("detach", self._engine, self._id))

    def detach_(self) -> "Tensor":
        self._id = _n.unary("detach", self._engine, self._id)
        return self

    # ---- construction / conversion -------------------------------
    def clone(self) -> "Tensor":
        return Tensor._wrap(self._engine, _n.unary("clone", self._engine, self._id))

    def contiguous(self) -> "Tensor":
        return Tensor._wrap(self._engine, _n.unary("contiguous", self._engine, self._id))

    def to(self, dtype=None, device=None, non_blocking: bool = False) -> "Tensor":
        _ = device, non_blocking
        if dtype is None:
            return self
        dt = _dt.resolve(dtype)
        if dt == self.dtype:
            return self
        return Tensor._wrap(self._engine, _n.cast(self._engine, self._id, dt.code))

    def type(self, dtype) -> "Tensor":
        return self.to(dtype)

    def float(self) -> "Tensor":
        return self.to(_dt.float32)

    def double(self) -> "Tensor":
        return self.to(_dt.float64)

    def half(self) -> "Tensor":
        return self.to(_dt.float16)

    def bfloat16(self) -> "Tensor":
        return self.to(_dt.bfloat16)

    def long(self) -> "Tensor":
        return self.to(_dt.int64)

    def int(self) -> "Tensor":
        return self.to(_dt.int32)

    def short(self) -> "Tensor":
        return self.to(_dt.int16)

    def byte(self) -> "Tensor":
        return self.to(_dt.uint8)

    def bool(self) -> "Tensor":
        return self.to(_dt.bool)

    def cpu(self) -> "Tensor":
        return self

    def item(self):
        if self.numel() != 1:
            raise ValueError("only one element tensors can be converted to Python scalars")
        dt = self.dtype
        if dt == _dt.bool:
            return _n.item_f64(self._engine, self._id) != 0.0
        if dt.is_complex:
            raise NotImplementedError("complex item extraction not yet exposed")
        if dt.is_floating_point:
            return _n.item_f64(self._engine, self._id)
        return int(_n.item_f64(self._engine, self._id))

    def tolist(self):
        shape = list(self.shape)
        dt = self.dtype
        if dt == _dt.bool:
            flat = [bool(v) for v in _n.to_i64(self._engine, self._id)]
        elif dt.is_floating_point:
            flat = _n.to_f64(self._engine, self._id)
        elif dt.is_complex:
            raise NotImplementedError("complex tolist not yet exposed")
        else:
            flat = _n.to_i64(self._engine, self._id)
        return _reshape_list(flat, shape)

    def numpy(self):
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("numpy is required for Tensor.numpy()") from exc
        np_dtypes = {
            "bool": np.bool_, "uint8": np.uint8, "int8": np.int8, "int16": np.int16,
            "int32": np.int32, "int64": np.int64, "float16": np.float16,
            "float32": np.float32, "float64": np.float64,
            "complex64": np.complex64, "complex128": np.complex128,
        }
        name = self.dtype.name
        if name not in np_dtypes:
            raise TypeError(f"unsupported dtype for numpy: {name}")
        return np.array(self.tolist(), dtype=np_dtypes[name])

    def __repr__(self) -> str:
        dt = self.dtype
        parts = []
        if dt != _dt.float32:
            parts.append(f"dtype=bloodtorch.{dt.name}")
        if self.requires_grad:
            parts.append("requires_grad=True")
        suffix = f", {', '.join(parts)}" if parts else ""
        try:
            values = self.tolist()
            body = repr(values)
        except Exception:
            body = "<unavailable>"
        return f"tensor({body}{suffix})"

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return self.shape[0]

    def __bool__(self) -> bool:
        if self.numel() != 1:
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")
        return bool(self.item())

    def __hash__(self) -> int:
        return hash((self._engine, self._id))

    # ---- indexing ------------------------------------------------
    def __getitem__(self, key):
        if isinstance(key, tuple):
            t = self
            dim = 0
            for item in key:
                if item is None:
                    t = t.unsqueeze(dim)
                    dim += 1
                elif isinstance(item, int):
                    idx = item if item >= 0 else item + t.shape[dim]
                    t = Tensor._wrap(self._engine, _n.select(self._engine, t._id, dim, idx))
                elif isinstance(item, slice):
                    size = t.shape[dim]
                    start, stop, step = item.indices(size)
                    if step != 1:
                        raise NotImplementedError("strided slice indexing is available via slice tensor ops")
                    if step == 1:
                        t = Tensor._wrap(self._engine, _n.slice_op(
                            self._engine, t._id, dim, start, stop, 1))
                    if stop <= start:
                        dim -= 0
                    # selecting a length-preserving slice keeps the dimension
                    dim += 1
                else:
                    raise TypeError(f"unsupported index type: {type(item).__name__}")
            return t
        if key is None:
            return self.unsqueeze(0)
        if isinstance(key, int):
            idx = key if key >= 0 else key + self.shape[0]
            return Tensor._wrap(self._engine, _n.select(self._engine, self._id, 0, idx))
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            if step != 1:
                return Tensor._wrap(self._engine, _n.slice_op(
                    self._engine, self._id, 0, start, stop, step))
            return Tensor._wrap(self._engine, _n.slice_op(
                self._engine, self._id, 0, start, stop, 1))
        raise TypeError(f"unsupported index type: {type(key).__name__}")

    # ---- shape operations ----------------------------------------
    def reshape(self, *shape) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        dims = [int(d) for d in shape]
        if any(d == -1 for d in dims):
            neg = sum(1 for d in dims if d == -1)
            if neg > 1:
                raise RuntimeError("only one dimension can be inferred")
            known = 1
            for d in dims:
                if d != -1:
                    known *= d
            total = self.numel()
            if known == 0 or total % known != 0:
                raise RuntimeError("shape is invalid for input of size %d" % total)
            inferred = total // known
            dims = [inferred if d == -1 else d for d in dims]
        return Tensor._wrap(self._engine, _n.shape_view("reshape", self._engine, self._id, dims))

    def view(self, *shape) -> "Tensor":
        if not self.is_contiguous():
            c = self.contiguous()
            return c.reshape(*shape)
        return self.reshape(*shape)

    def transpose(self, dim0: int, dim1: int) -> "Tensor":
        return Tensor._wrap(self._engine, _n.transpose(self._engine, self._id, dim0, dim1))

    def t(self) -> "Tensor":
        return Tensor._wrap(self._engine, _n.unary("t", self._engine, self._id))

    @property
    def T(self) -> "Tensor":
        dims = tuple(reversed(range(self.ndim)))
        if self.ndim < 2:
            return self
        return self.permute(*dims)

    @property
    def mT(self) -> "Tensor":
        if self.ndim < 2:
            return self
        return self.transpose(-2, -1)

    def permute(self, *dims) -> "Tensor":
        if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
            dims = tuple(dims[0])
        return Tensor._wrap(self._engine, _n.permute(self._engine, self._id, [int(d) for d in dims]))

    def unsqueeze(self, dim: int) -> "Tensor":
        return Tensor._wrap(self._engine, _n.unsqueeze(self._engine, self._id, dim))

    def squeeze(self, dim: int | None = None) -> "Tensor":
        if dim is None:
            return Tensor._wrap(self._engine, _n.unary("squeeze", self._engine, self._id))
        d = dim if dim >= 0 else dim + self.ndim
        return Tensor._wrap(self._engine, _n.squeeze_dim(self._engine, self._id, d))

    def expand(self, *sizes) -> "Tensor":
        if len(sizes) == 1 and isinstance(sizes[0], (list, tuple)):
            sizes = tuple(sizes[0])
        shape = list(int(s) for s in sizes)
        offset = len(shape) - self.ndim
        for i, d in enumerate(self.shape):
            if shape[offset + i] == -1:
                shape[offset + i] = d
        return Tensor._wrap(self._engine, _n.shape_view("expand", self._engine, self._id, shape))

    def expand_as(self, other: "Tensor") -> "Tensor":
        return self.expand(*other.shape)

    def broadcast_to(self, shape) -> "Tensor":
        return self.expand(*shape)

    def narrow(self, dim: int, start: int, length: int) -> "Tensor":
        d = dim if dim >= 0 else dim + self.ndim
        return Tensor._wrap(self._engine, _n.slice_op(self._engine, self._id, d, start, start + length, 1))

    def select(self, dim: int, index: int) -> "Tensor":
        return Tensor._wrap(self._engine, _n.select(self._engine, self._id, dim, index))

    def unbind(self, dim: int = 0) -> tuple["Tensor", ...]:
        d = dim if dim >= 0 else dim + self.ndim
        return tuple(self.select(d, i) for i in range(self.shape[d]))

    def chunk(self, chunks: int, dim: int = 0) -> tuple["Tensor", ...]:
        d = dim if dim >= 0 else dim + self.ndim
        n = self.shape[d]
        if chunks <= 0:
            raise ValueError("chunks must be positive")
        size = (n + chunks - 1) // chunks
        out = []
        for start in range(0, max(n, 1), max(size, 1)):
            out.append(self.narrow(d, start, min(size, n - start)))
            if len(out) == chunks:
                break
        return tuple(out)

    def split(self, split_size_or_sections, dim: int = 0):
        d = dim if dim >= 0 else dim + self.ndim
        n = self.shape[d]
        if isinstance(split_size_or_sections, int):
            size = split_size_or_sections
            if size <= 0:
                raise ValueError("split_size must be positive")
            start = 0
            out = []
            while start < n:
                out.append(self.narrow(d, start, min(size, n - start)))
                start += size
            return tuple(out)
        out = []
        start = 0
        for s in split_size_or_sections:
            out.append(self.narrow(d, start, s))
            start += s
        return tuple(out)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "Tensor":
        if self.ndim == 0:
            return self.reshape(1)
        start = start_dim if start_dim >= 0 else start_dim + self.ndim
        end = end_dim if end_dim >= 0 else end_dim + self.ndim
        size = 1
        for d in range(start, end + 1):
            size *= self.shape[d]
        new_shape = list(self.shape[:start]) + [size] + list(self.shape[end + 1:])
        return self.reshape(*new_shape)

    def __iter__(self):
        if self.ndim == 0:
            raise TypeError("iteration over a 0-d tensor")
        for i in range(self.shape[0]):
            yield self.select(0, i)

    # ---- native op helpers ---------------------------------------
    def _unary(self, name: str) -> "Tensor":
        return Tensor._wrap(self._engine, _n.unary(name, self._engine, self._id))

    def __call__(self, *args, **kwargs):
        raise TypeError("'Tensor' object is not callable")

    def _scalar_tensor(self, value) -> "Tensor":
        sh = []
        if isinstance(value, bool):
            dt = _scalar_dtype(value, self.dtype)
            tid = _n.tensor_bool(self._engine, [1 if value else 0], sh, dt.code, False)
        elif isinstance(value, int):
            dt = _scalar_dtype(value, self.dtype)
            tid = _n.tensor_i64(self._engine, [value], sh, dt.code, False)
        elif isinstance(value, float):
            dt = _scalar_dtype(value, self.dtype)
            tid = _n.tensor_f64(self._engine, [value], sh, dt.code, False)
        else:
            raise TypeError(f"unsupported scalar: {type(value).__name__}")
        return Tensor._wrap(self._engine, tid)

    def _pair(self, other):
        if isinstance(other, Tensor):
            if other._engine != self._engine:
                raise RuntimeError("tensors belong to different engines")
            return self, other
        return self, self._scalar_tensor(other)

    def _binary(self, name: str, other) -> "Tensor":
        a, b = self._pair(other)
        return Tensor._wrap(self._engine, _n.binary(name, self._engine, a._id, b._id))

    def _rbinary(self, name: str, other) -> "Tensor":
        if isinstance(other, Tensor):
            return Tensor._wrap(self._engine, _n.binary(name, self._engine, other._id, self._id))
        a = self._scalar_tensor(other)
        return Tensor._wrap(self._engine, _n.binary(name, self._engine, a._id, self._id))

    # ---- arithmetic ----------------------------------------------
    def add(self, other, alpha: int | float = 1) -> "Tensor":
        if alpha == 1:
            return self._binary("add", other)
        return self + (other * alpha)

    def __add__(self, other) -> "Tensor":
        return self._binary("add", other)

    def __radd__(self, other) -> "Tensor":
        return self._rbinary("add", other)

    def sub(self, other, alpha: int | float = 1) -> "Tensor":
        if alpha == 1:
            return self._binary("sub", other)
        return self - (other * alpha)

    def __sub__(self, other) -> "Tensor":
        return self._binary("sub", other)

    def __rsub__(self, other) -> "Tensor":
        return self._rbinary("sub", other)

    def mul(self, other) -> "Tensor":
        return self._binary("mul", other)

    def __mul__(self, other) -> "Tensor":
        return self._binary("mul", other)

    def __rmul__(self, other) -> "Tensor":
        return self._rbinary("mul", other)

    def div(self, other) -> "Tensor":
        return self._binary("div", other)

    def __truediv__(self, other) -> "Tensor":
        return self._binary("div", other)

    def __rtruediv__(self, other) -> "Tensor":
        return self._rbinary("div", other)

    def __floordiv__(self, other) -> "Tensor":
        return self._binary("floor_divide", other)

    def __mod__(self, other) -> "Tensor":
        return self._binary("remainder", other)

    def pow(self, exponent) -> "Tensor":
        return self._binary("pow", exponent)

    def __pow__(self, exponent) -> "Tensor":
        return self._binary("pow", exponent)

    def __rpow__(self, base) -> "Tensor":
        return self._rbinary("pow", base)

    def __neg__(self) -> "Tensor":
        return self._unary("neg")

    def __pos__(self) -> "Tensor":
        return self

    def abs(self) -> "Tensor":
        return self._unary("abs")

    __abs__ = abs

    def exp(self) -> "Tensor":
        return self._unary("exp")

    def log(self) -> "Tensor":
        return self._unary("log")

    def sqrt(self) -> "Tensor":
        return self._unary("sqrt")

    def sin(self) -> "Tensor":
        return self._unary("sin")

    def cos(self) -> "Tensor":
        return self._unary("cos")

    def tanh(self) -> "Tensor":
        return self._unary("tanh")

    def relu(self) -> "Tensor":
        return self._unary("relu")

    def sigmoid(self) -> "Tensor":
        return self._unary("sigmoid")

    def floor(self) -> "Tensor":
        return self._unary("floor")

    def ceil(self) -> "Tensor":
        return self._unary("ceil")

    def round(self) -> "Tensor":
        return self._unary("round")

    def trunc(self) -> "Tensor":
        return self._unary("trunc")

    def sign(self) -> "Tensor":
        return self._unary("sign")

    def reciprocal(self) -> "Tensor":
        return self._unary("reciprocal")

    def square(self) -> "Tensor":
        return self._unary("square")

    def log1p(self) -> "Tensor":
        return self._unary("log1p")

    def expm1(self) -> "Tensor":
        return self._unary("expm1")

    def erf(self) -> "Tensor":
        return self._unary("erf")

    def clamp(self, min=None, max=None) -> "Tensor":
        if min is None:
            min = float("-inf")
        if max is None:
            max = float("inf")
        return Tensor._wrap(self._engine, _n.clamp(self._engine, self._id, float(min), float(max)))

    def matmul(self, other) -> "Tensor":
        return self._binary("matmul", other)

    def __matmul__(self, other) -> "Tensor":
        return self._binary("matmul", other)

    def __rmatmul__(self, other) -> "Tensor":
        return self._rbinary("matmul", other)

    def mm(self, other) -> "Tensor":
        return self._binary("mm", other)

    def bmm(self, other) -> "Tensor":
        return self._binary("bmm", other)

    def dot(self, other) -> "Tensor":
        return self._binary("dot", other)

    def maximum(self, other) -> "Tensor":
        return self._binary("maximum", other)

    def minimum(self, other) -> "Tensor":
        return self._binary("minimum", other)

    def eq(self, other) -> "Tensor":
        return self._binary("eq", other)

    def ne(self, other) -> "Tensor":
        return self._binary("ne", other)

    def lt(self, other) -> "Tensor":
        return self._binary("lt", other)

    def le(self, other) -> "Tensor":
        return self._binary("le", other)

    def gt(self, other) -> "Tensor":
        return self._binary("gt", other)

    def ge(self, other) -> "Tensor":
        return self._binary("ge", other)

    __eq__ = eq
    __ne__ = ne
    __lt__ = lt
    __le__ = le
    __gt__ = gt
    __ge__ = ge

    # ---- reductions ----------------------------------------------
    def _reduce(self, full_name: str, dim_name: str, dim, keepdim: bool) -> "Tensor":
        if dim is None:
            out = self._unary(full_name)
            if keepdim and self.ndim > 0:
                out = out.reshape(*([1] * self.ndim))
            return out
        if isinstance(dim, int):
            dims = [dim]
        else:
            dims = [int(d) for d in dim]
        return Tensor._wrap(self._engine,
                            _n.dim_reduce(dim_name, self._engine, self._id, dims, keepdim))

    def sum(self, dim=None, keepdim: bool = False) -> "Tensor":
        return self._reduce("sum", "sum_dim", dim, keepdim)

    def mean(self, dim=None, keepdim: bool = False) -> "Tensor":
        return self._reduce("mean", "mean_dim", dim, keepdim)

    def argmax(self, dim=None, keepdim: bool = False) -> "Tensor":
        return Tensor._wrap(self._engine, _n.extra_reduce("bt_argmax", self._engine, self._id, dim, keepdim))

    def argmin(self, dim=None, keepdim: bool = False) -> "Tensor":
        return Tensor._wrap(self._engine, _n.extra_reduce("bt_argmin", self._engine, self._id, dim, keepdim))

    def all(self, dim=None, keepdim: bool = False) -> "Tensor":
        return Tensor._wrap(self._engine, _n.extra_reduce("bt_all", self._engine, self._id, dim, keepdim))

    def any(self, dim=None, keepdim: bool = False) -> "Tensor":
        return Tensor._wrap(self._engine, _n.extra_reduce("bt_any", self._engine, self._id, dim, keepdim))

    def prod(self, dim=None, keepdim: bool = False) -> "Tensor":
        if dim is not None:
            raise NotImplementedError("prod(dim=...) is not implemented yet")
        return self._unary("prod")

    # ---- in-place operations -------------------------------------
    def copy_(self, src, non_blocking: bool = False) -> "Tensor":
        _ = non_blocking
        if not isinstance(src, Tensor):
            src = self._scalar_tensor(src)
        _n.copy_(self._engine, self._id, src._id)
        return self

    def fill_(self, value) -> "Tensor":
        _n.fill_(self._engine, self._id, float(value))
        return self

    def zero_(self) -> "Tensor":
        _n.zero_(self._engine, self._id)
        return self

    def _inplace_binary(self, name: str, other) -> "Tensor":
        _, rhs = self._pair(other)
        _n.inplace_binary(name, self._engine, self._id, rhs._id)
        return self

    def add_(self, other, alpha: int | float = 1) -> "Tensor":
        if alpha == 1:
            return self._inplace_binary("add", other)
        return self._inplace_binary("add", other * alpha)

    def sub_(self, other, alpha: int | float = 1) -> "Tensor":
        if alpha == 1:
            return self._inplace_binary("sub", other)
        return self._inplace_binary("sub", other * alpha)

    def mul_(self, other) -> "Tensor":
        return self._inplace_binary("mul", other)

    def div_(self, other) -> "Tensor":
        return self._inplace_binary("div", other)

    def pow_(self, exponent) -> "Tensor":
        return self._inplace_binary("pow", exponent)

    def backward(self, gradient=None, retain_graph=None, create_graph: bool = False) -> None:
        if gradient is not None:
            raise NotImplementedError("explicit gradient argument to backward() is not implemented yet")
        _ = retain_graph, create_graph
        _n.backward(self._engine, self._id)

    # ---- utilities -----------------------------------------------
    def allclose(self, other, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
        a = _n.to_f64(self._engine, self._id)
        b_t = other if isinstance(other, Tensor) else Tensor._wrap(
            self._engine, self._scalar_tensor(other)._id)
        b = _n.to_f64(self._engine, b_t._id)
        if len(a) != len(b):
            return False
        for x, y in zip(a, b):
            if math.isnan(x) and math.isnan(y):
                continue
            if abs(x - y) > atol + rtol * abs(y):
                return False
        return True
