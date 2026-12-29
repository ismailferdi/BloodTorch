"""Low-level ctypes binding to the BloodTorch C ABI (libbloodtorch)."""
from __future__ import annotations

import atexit
import ctypes
import os
from pathlib import Path
from typing import Iterable, Sequence

U64 = ctypes.c_uint64
I64 = ctypes.c_int64
I32 = ctypes.c_int32
F64 = ctypes.c_double
BOOL = ctypes.c_bool
U8 = ctypes.c_uint8
SIZE = ctypes.c_size_t

P_U64 = ctypes.POINTER(U64)
P_I64 = ctypes.POINTER(I64)
P_F64 = ctypes.POINTER(F64)
P_U8 = ctypes.POINTER(U8)


class BloodTorchError(RuntimeError):
    """Error raised by the native BloodTorch engine."""

    def __init__(self, message: str, code: int = 0):
        super().__init__(message)
        self.code = code


_ERROR_MESSAGES = {
    -1: ("ShapeMismatch", "tensor shapes are not compatible"),
    -2: ("BroadcastIncompatible", "shapes cannot be broadcast together"),
    -3: ("InvalidShape", "invalid tensor shape"),
    -4: ("InvalidDimension", "dimension out of range"),
    -5: ("InvalidReshape", "cannot reshape tensor to requested shape"),
    -6: ("InvalidIndex", "index out of range"),
    -7: ("InvalidArgument", "invalid argument"),
    -8: ("StorageOutOfBounds", "storage access out of bounds"),
    -9: ("StorageNotFound", "storage not found"),
    -10: ("UnsupportedDType", "unsupported dtype for this operation"),
    -11: ("UnsupportedOperation", "operation is not supported for these operands"),
    -12: ("NotDifferentiable", "tensor does not require gradients"),
    -13: ("AutogradNotApplicable", "autograd is not applicable to this tensor"),
    -14: ("DeviceMismatch", "tensors are on different devices"),
    -15: ("DTypeMismatch", "tensor dtypes do not match"),
    -16: ("EmptyStorage", "storage is empty"),
    -17: ("InvalidPermutation", "invalid dimension permutation"),
    -18: ("InvalidDTypeConversion", "invalid dtype conversion"),
    -19: ("RandomState", "invalid random generator state"),
    -20: ("NotContiguous", "tensor must be contiguous"),
    -21: ("GraphCycle", "autograd graph contains a cycle"),
    -22: ("SerializationError", "serialization failed"),
    -23: ("SavedTensorModified", "one of the variables needed for gradient computation has been modified by an in-place operation"),
    -30: ("InvalidEngine", "invalid or disposed engine handle"),
}


def check(status: int) -> None:
    """Raise BloodTorchError if `status` is negative."""
    if status < 0:
        code, msg = _ERROR_MESSAGES.get(
            status, ("NativeError", f"native call failed with status {status}")
        )
        raise BloodTorchError(f"{code}: {msg}", status)


def _find_library() -> Path:
    env = os.environ.get("BLOODTORCH_LIB")
    candidates: list[Path] = []
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve().parent
    names = ["libbloodtorch.so", "libbloodtorch.dylib", "bloodtorch.dll"]
    dirs = [
        here / "lib",
        here.parent.parent / "build",
        here.parent.parent / "python" / "bloodtorch" / "lib",
        Path.cwd() / "build",
    ]
    for d in dirs:
        for n in names:
            candidates.append(d / n)
    for c in candidates:
        if c.is_file():
            return c
    raise OSError(
        "BloodTorch native library not found; build it with "
        "`blood build bloodtorch --emit cdylib -o build/libbloodtorch.so` "
        "or set BLOODTORCH_LIB"
    )


_lib = ctypes.CDLL(str(_find_library()))

_BINARY_OPS = [
    "add", "sub", "mul", "div", "pow", "maximum", "minimum",
    "floor_divide", "remainder", "eq", "ne", "lt", "le", "gt", "ge",
    "matmul", "mm", "bmm", "dot",
]
_UNARY_OPS = [
    "neg", "abs", "exp", "log", "sqrt", "sin", "cos", "tanh",
    "relu", "sigmoid", "floor", "ceil", "round", "trunc", "sign", "reciprocal",
    "square", "log1p", "expm1", "erf", "sum", "mean", "prod", "contiguous", "clone",
    "t", "squeeze", "detach",
]
_DIM_REDUCTIONS = ["sum_dim", "mean_dim"]
_SHAPE_VIEWS = ["reshape", "expand"]


def _sig(name: str, restype, argtypes) -> None:
    fn = getattr(_lib, name)
    fn.restype = restype
    fn.argtypes = argtypes


_sig("bt_engine_new", U64, [])
_sig("bt_engine_free", I32, [U64])
_sig("bt_set_grad_enabled", I32, [U64, BOOL])
_sig("bt_zero_grad", I32, [U64])
_sig("bt_tensor_f64", I32, [U64, P_F64, SIZE, P_I64, SIZE, I32, BOOL, P_U64])
_sig("bt_tensor_i64", I32, [U64, P_I64, SIZE, P_I64, SIZE, I32, BOOL, P_U64])
_sig("bt_tensor_bool", I32, [U64, P_U8, SIZE, P_I64, SIZE, I32, BOOL, P_U64])
for n in ("bt_zeros", "bt_ones"):
    _sig(n, I32, [U64, P_I64, SIZE, I32, BOOL, P_U64])
_sig("bt_full", I32, [U64, P_I64, SIZE, F64, I32, BOOL, P_U64])
_sig("bt_empty", I32, [U64, P_I64, SIZE, I32, P_U64])
_sig("bt_eye", I32, [U64, U64, U64, I32, BOOL, P_U64])
_sig("bt_arange", I32, [U64, F64, F64, F64, I32, BOOL, P_U64])
_sig("bt_linspace", I32, [U64, F64, F64, U64, I32, BOOL, P_U64])
_sig("bt_logspace", I32, [U64, F64, F64, U64, F64, I32, BOOL, P_U64])
for n in ("bt_zeros_like", "bt_ones_like"):
    _sig(n, I32, [U64, U64, BOOL, P_U64])
_sig("bt_full_like", I32, [U64, U64, F64, BOOL, P_U64])
for op in _BINARY_OPS:
    _sig(f"bt_{op}", I32, [U64, U64, U64, P_U64])
for op in _UNARY_OPS:
    _sig(f"bt_{op}", I32, [U64, U64, P_U64])
for op in _DIM_REDUCTIONS:
    _sig(f"bt_{op}", I32, [U64, U64, P_I64, SIZE, BOOL, P_U64])
for op in _SHAPE_VIEWS:
    _sig(f"bt_{op}", I32, [U64, U64, P_I64, SIZE, P_U64])
_sig("bt_transpose", I32, [U64, U64, I64, I64, P_U64])
_sig("bt_permute", I32, [U64, U64, P_I64, SIZE, P_U64])
_sig("bt_unsqueeze", I32, [U64, U64, I64, P_U64])
_sig("bt_squeeze_dim", I32, [U64, U64, I64, P_U64])
_sig("bt_select", I32, [U64, U64, I64, I64, P_U64])
_sig("bt_slice", I32, [U64, U64, I64, I64, I64, I64, P_U64])
_sig("bt_cat", I32, [U64, P_U64, SIZE, I64, P_U64])
_sig("bt_cast", I32, [U64, U64, I32, P_U64])
_sig("bt_set_requires_grad", I32, [U64, U64, BOOL, P_U64])
_sig("bt_clamp", I32, [U64, U64, F64, F64, P_U64])
for n in ("bt_argmax", "bt_argmin", "bt_all", "bt_any"):
    _sig(n, I32, [U64, U64, I64, BOOL, BOOL, P_U64])
_sig("bt_backward", I32, [U64, U64])
_sig("bt_grad", I32, [U64, U64, P_U64])
_sig("bt_tensor_ndim", I64, [U64, U64])
_sig("bt_tensor_numel", I64, [U64, U64])
_sig("bt_tensor_dtype_code", I32, [U64, U64])
_sig("bt_tensor_copy_shape", I32, [U64, U64, P_I64, SIZE])
_sig("bt_tensor_copy_strides", I32, [U64, U64, P_I64, SIZE])
_sig("bt_tensor_to_f64", I32, [U64, U64, P_F64, SIZE])
_sig("bt_tensor_to_i64", I32, [U64, U64, P_I64, SIZE])
_sig("bt_tensor_item_f64", I32, [U64, U64, P_F64])
for n in ("bt_tensor_requires_grad", "bt_tensor_is_leaf", "bt_tensor_is_contiguous"):
    _sig(n, I32, [U64, U64])
_sig("bt_manual_seed", I32, [U64, U64])
for n in ("bt_rand", "bt_randn"):
    _sig(n, I32, [U64, P_I64, SIZE, I32, BOOL, P_U64])
_sig("bt_normal", I32, [U64, F64, F64, P_I64, SIZE, I32, BOOL, P_U64])
_sig("bt_randint", I32, [U64, I64, I64, P_I64, SIZE, I32, P_U64])
_sig("bt_bernoulli", I32, [U64, F64, P_I64, SIZE, I32, P_U64])
_sig("bt_randperm", I32, [U64, U64, P_U64])
for n in ("bt_rand_like", "bt_randn_like"):
    _sig(n, I32, [U64, U64, BOOL, P_U64])
_sig("bt_copy_", I32, [U64, U64, U64])
_sig("bt_fill_", I32, [U64, U64, F64])
_sig("bt_zero_", I32, [U64, U64])
for n in ("bt_add_", "bt_sub_", "bt_mul_", "bt_div_", "bt_pow_"):
    _sig(n, I32, [U64, U64, U64])


def _i64_array(values: Sequence[int]):
    return (I64 * len(values))(*[int(v) for v in values])


def _u64_array(values: Sequence[int]):
    return (U64 * len(values))(*[int(v) for v in values])


def engine_new() -> int:
    return int(_lib.bt_engine_new())


def engine_free(handle: int) -> None:
    status = _lib.bt_engine_free(U64(handle))
    _ = status


def set_grad_enabled(handle: int, enabled: bool) -> None:
    check(_lib.bt_set_grad_enabled(U64(handle), BOOL(enabled)))


def zero_grad(handle: int) -> None:
    check(_lib.bt_zero_grad(U64(handle)))


def tensor_f64(handle: int, data: Sequence[float], shape: Sequence[int], dtype_code: int,
               requires_grad: bool) -> int:
    n = len(shape)
    data_arr = (F64 * len(data))(*[float(v) for v in data])
    shape_arr = _i64_array(shape)
    out = U64(0)
    check(_lib.bt_tensor_f64(U64(handle), data_arr, SIZE(len(data)), shape_arr, SIZE(n),
                             I32(dtype_code), BOOL(requires_grad), ctypes.byref(out)))
    return int(out.value)


def tensor_i64(handle: int, data: Sequence[int], shape: Sequence[int], dtype_code: int,
               requires_grad: bool) -> int:
    n = len(shape)
    data_arr = _i64_array(data)
    shape_arr = _i64_array(shape)
    out = U64(0)
    check(_lib.bt_tensor_i64(U64(handle), data_arr, SIZE(len(data)), shape_arr, SIZE(n),
                             I32(dtype_code), BOOL(requires_grad), ctypes.byref(out)))
    return int(out.value)


def tensor_bool(handle: int, data: Sequence[int], shape: Sequence[int], dtype_code: int,
                requires_grad: bool) -> int:
    n = len(shape)
    data_arr = (U8 * len(data))(*[1 if v else 0 for v in data])
    shape_arr = _i64_array(shape)
    out = U64(0)
    check(_lib.bt_tensor_bool(U64(handle), data_arr, SIZE(len(data)), shape_arr, SIZE(n),
                              I32(dtype_code), BOOL(requires_grad), ctypes.byref(out)))
    return int(out.value)


def _out_call(fn, *args) -> int:
    out = U64(0)
    status = fn(*args, ctypes.byref(out))
    check(status)
    return int(out.value)


def zeros(handle: int, shape: Sequence[int], dtype_code: int, requires_grad: bool) -> int:
    arr = _i64_array(shape)
    return _out_call(_lib.bt_zeros, U64(handle), arr, SIZE(len(shape)), I32(dtype_code),
                     BOOL(requires_grad))


def ones(handle: int, shape: Sequence[int], dtype_code: int, requires_grad: bool) -> int:
    arr = _i64_array(shape)
    return _out_call(_lib.bt_ones, U64(handle), arr, SIZE(len(shape)), I32(dtype_code),
                     BOOL(requires_grad))


def full(handle: int, shape: Sequence[int], value: float, dtype_code: int,
         requires_grad: bool) -> int:
    arr = _i64_array(shape)
    return _out_call(_lib.bt_full, U64(handle), arr, SIZE(len(shape)), F64(value),
                     I32(dtype_code), BOOL(requires_grad))


def empty(handle: int, shape: Sequence[int], dtype_code: int) -> int:
    arr = _i64_array(shape)
    return _out_call(_lib.bt_empty, U64(handle), arr, SIZE(len(shape)), I32(dtype_code))


def eye(handle: int, n: int, m: int, dtype_code: int, requires_grad: bool) -> int:
    return _out_call(_lib.bt_eye, U64(handle), U64(n), U64(m), I32(dtype_code),
                     BOOL(requires_grad))


def arange(handle: int, start: float, end: float, step: float, dtype_code: int,
           requires_grad: bool) -> int:
    return _out_call(_lib.bt_arange, U64(handle), F64(start), F64(end), F64(step),
                     I32(dtype_code), BOOL(requires_grad))


def linspace(handle: int, start: float, end: float, steps: int, dtype_code: int,
             requires_grad: bool) -> int:
    return _out_call(_lib.bt_linspace, U64(handle), F64(start), F64(end), U64(steps),
                     I32(dtype_code), BOOL(requires_grad))


def logspace(handle: int, start: float, end: float, steps: int, base: float,
             dtype_code: int, requires_grad: bool) -> int:
    return _out_call(_lib.bt_logspace, U64(handle), F64(start), F64(end), U64(steps),
                     F64(base), I32(dtype_code), BOOL(requires_grad))


def zeros_like(handle: int, tid: int, requires_grad: bool) -> int:
    return _out_call(_lib.bt_zeros_like, U64(handle), U64(tid), BOOL(requires_grad))


def ones_like(handle: int, tid: int, requires_grad: bool) -> int:
    return _out_call(_lib.bt_ones_like, U64(handle), U64(tid), BOOL(requires_grad))


def full_like(handle: int, tid: int, value: float, requires_grad: bool) -> int:
    return _out_call(_lib.bt_full_like, U64(handle), U64(tid), F64(value),
                     BOOL(requires_grad))


def binary(name: str, handle: int, a: int, b: int) -> int:
    return _out_call(getattr(_lib, f"bt_{name}"), U64(handle), U64(a), U64(b))


def unary(name: str, handle: int, a: int) -> int:
    return _out_call(getattr(_lib, f"bt_{name}"), U64(handle), U64(a))


def dim_reduce(name: str, handle: int, a: int, dims: Sequence[int], keepdim: bool) -> int:
    arr = _i64_array(dims)
    return _out_call(getattr(_lib, f"bt_{name}"), U64(handle), U64(a), arr, SIZE(len(dims)),
                     BOOL(keepdim))


def shape_view(name: str, handle: int, a: int, shape: Sequence[int]) -> int:
    arr = _i64_array(shape)
    return _out_call(getattr(_lib, f"bt_{name}"), U64(handle), U64(a), arr, SIZE(len(shape)))


def transpose(handle: int, a: int, d0: int, d1: int) -> int:
    return _out_call(_lib.bt_transpose, U64(handle), U64(a), I64(d0), I64(d1))


def permute(handle: int, a: int, dims: Sequence[int]) -> int:
    arr = _i64_array(dims)
    return _out_call(_lib.bt_permute, U64(handle), U64(a), arr, SIZE(len(dims)))


def unsqueeze(handle: int, a: int, dim: int) -> int:
    return _out_call(_lib.bt_unsqueeze, U64(handle), U64(a), I64(dim))


def squeeze_dim(handle: int, a: int, dim: int) -> int:
    return _out_call(_lib.bt_squeeze_dim, U64(handle), U64(a), I64(dim))


def select(handle: int, a: int, dim: int, index: int) -> int:
    return _out_call(_lib.bt_select, U64(handle), U64(a), I64(dim), I64(index))


def slice_op(handle: int, a: int, dim: int, start: int, end: int, step: int) -> int:
    return _out_call(_lib.bt_slice, U64(handle), U64(a), I64(dim), I64(start), I64(end), I64(step))


def cat(handle: int, ids: Sequence[int], dim: int) -> int:
    arr = _u64_array(ids)
    return _out_call(_lib.bt_cat, U64(handle), arr, SIZE(len(ids)), I64(dim))


def cast(handle: int, a: int, dtype_code: int) -> int:
    return _out_call(_lib.bt_cast, U64(handle), U64(a), I32(dtype_code))


def set_requires_grad(handle: int, a: int, flag: bool) -> int:
    return _out_call(_lib.bt_set_requires_grad, U64(handle), U64(a), BOOL(flag))


def backward(handle: int, a: int) -> None:
    check(_lib.bt_backward(U64(handle), U64(a)))


def grad(handle: int, a: int) -> int | None:
    out = U64(0)
    status = _lib.bt_grad(U64(handle), U64(a), ctypes.byref(out))
    if status == 1:
        return None
    check(status)
    return int(out.value)


def ndim(handle: int, a: int) -> int:
    return int(_lib.bt_tensor_ndim(U64(handle), U64(a)))


def numel(handle: int, a: int) -> int:
    return int(_lib.bt_tensor_numel(U64(handle), U64(a)))


def dtype_code(handle: int, a: int) -> int:
    return int(_lib.bt_tensor_dtype_code(U64(handle), U64(a)))


def copy_shape(handle: int, a: int) -> list[int]:
    n = ndim(handle, a)
    if n < 0:
        raise BloodTorchError("InvalidArgument: tensor not found", -7)
    arr = (I64 * n)()
    check(_lib.bt_tensor_copy_shape(U64(handle), U64(a), arr, SIZE(n)))
    return [int(x) for x in arr]


def copy_strides(handle: int, a: int) -> list[int]:
    n = ndim(handle, a)
    if n < 0:
        raise BloodTorchError("InvalidArgument: tensor not found", -7)
    arr = (I64 * n)()
    check(_lib.bt_tensor_copy_strides(U64(handle), U64(a), arr, SIZE(n)))
    return [int(x) for x in arr]


def to_f64(handle: int, a: int) -> list[float]:
    n = numel(handle, a)
    if n < 0:
        raise BloodTorchError("InvalidArgument: tensor not found", -7)
    arr = (F64 * n)()
    check(_lib.bt_tensor_to_f64(U64(handle), U64(a), arr, SIZE(n)))
    return [float(x) for x in arr]


def to_i64(handle: int, a: int) -> list[int]:
    n = numel(handle, a)
    if n < 0:
        raise BloodTorchError("InvalidArgument: tensor not found", -7)
    arr = (I64 * n)()
    check(_lib.bt_tensor_to_i64(U64(handle), U64(a), arr, SIZE(n)))
    return [int(x) for x in arr]


def item_f64(handle: int, a: int) -> float:
    out = F64(0)
    check(_lib.bt_tensor_item_f64(U64(handle), U64(a), ctypes.byref(out)))
    return float(out.value)


def flag_query(name: str, handle: int, a: int) -> bool:
    status = getattr(_lib, name)(U64(handle), U64(a))
    if status < 0:
        check(status)
    return status == 1


# ---- RNG wrappers -----------------------------------------------------------
def manual_seed(handle: int, seed: int) -> None:
    check(_lib.bt_manual_seed(U64(handle), U64(seed & 0xFFFFFFFFFFFFFFFF)))


def rand(handle: int, shape: Sequence[int], dtype_code: int, requires_grad: bool) -> int:
    arr = _i64_array(shape)
    return _out_call(_lib.bt_rand, U64(handle), arr, SIZE(len(shape)), I32(dtype_code),
                     BOOL(requires_grad))


def randn(handle: int, shape: Sequence[int], dtype_code: int, requires_grad: bool) -> int:
    arr = _i64_array(shape)
    return _out_call(_lib.bt_randn, U64(handle), arr, SIZE(len(shape)), I32(dtype_code),
                     BOOL(requires_grad))


def normal(handle: int, mean: float, std: float, shape: Sequence[int], dtype_code: int,
           requires_grad: bool) -> int:
    arr = _i64_array(shape)
    return _out_call(_lib.bt_normal, U64(handle), F64(mean), F64(std), arr, SIZE(len(shape)),
                     I32(dtype_code), BOOL(requires_grad))


def randint(handle: int, low: int, high: int, shape: Sequence[int], dtype_code: int) -> int:
    arr = _i64_array(shape)
    return _out_call(_lib.bt_randint, U64(handle), I64(low), I64(high), arr, SIZE(len(shape)),
                     I32(dtype_code))


def bernoulli(handle: int, p: float, shape: Sequence[int], dtype_code: int) -> int:
    arr = _i64_array(shape)
    return _out_call(_lib.bt_bernoulli, U64(handle), F64(p), arr, SIZE(len(shape)),
                     I32(dtype_code))


def randperm(handle: int, n: int) -> int:
    return _out_call(_lib.bt_randperm, U64(handle), U64(n))


def rand_like(handle: int, a: int, requires_grad: bool) -> int:
    return _out_call(_lib.bt_rand_like, U64(handle), U64(a), BOOL(requires_grad))


def randn_like(handle: int, a: int, requires_grad: bool) -> int:
    return _out_call(_lib.bt_randn_like, U64(handle), U64(a), BOOL(requires_grad))


# ---- in-place ops -----------------------------------------------------------
def copy_(handle: int, dst: int, src: int) -> None:
    check(_lib.bt_copy_(U64(handle), U64(dst), U64(src)))


def fill_(handle: int, dst: int, value: float) -> None:
    check(_lib.bt_fill_(U64(handle), U64(dst), F64(value)))


def zero_(handle: int, dst: int) -> None:
    check(_lib.bt_zero_(U64(handle), U64(dst)))


def inplace_binary(name: str, handle: int, dst: int, src: int) -> None:
    check(getattr(_lib, f"bt_{name}_")(U64(handle), U64(dst), U64(src)))


def clamp(handle: int, a: int, min_value: float, max_value: float) -> int:
    return _out_call(_lib.bt_clamp, U64(handle), U64(a), F64(min_value), F64(max_value))


def extra_reduce(name: str, handle: int, a: int, dim=None, keepdim: bool = False) -> int:
    use_dim = dim is not None
    d = int(dim) if use_dim else 0
    return _out_call(getattr(_lib, name), U64(handle), U64(a), I64(d), BOOL(use_dim),
                     BOOL(keepdim))
