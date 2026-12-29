"""Dtype objects mirroring PyTorch's torch.dtype surface."""
from __future__ import annotations


class dtype:
    __slots__ = ("name", "code", "is_floating_point", "is_complex", "is_signed",
                 "is_quantized", "itemsize")

    def __init__(self, name: str, code: int, itemsize: int, floating: bool = False,
                 complex_: bool = False, signed: bool = False, quantized: bool = False):
        self.name = name
        self.code = code
        self.itemsize = itemsize
        self.is_floating_point = floating
        self.is_complex = complex_
        self.is_signed = signed
        self.is_quantized = quantized

    def __repr__(self) -> str:
        return f"bloodtorch.{self.name}"

    def __str__(self) -> str:
        return f"bloodtorch.{self.name}"

    def __eq__(self, other) -> bool:
        if isinstance(other, dtype):
            return self.code == other.code
        if isinstance(other, str):
            return self.name == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.code)


bool = dtype("bool", 0, 1)
uint8 = dtype("uint8", 1, 1)
int8 = dtype("int8", 2, 1, signed=True)
int16 = dtype("int16", 3, 2, signed=True)
int32 = dtype("int32", 4, 4, signed=True)
int64 = dtype("int64", 5, 8, signed=True)
float16 = dtype("float16", 6, 2, floating=True, signed=True)
bfloat16 = dtype("bfloat16", 7, 2, floating=True, signed=True)
float32 = dtype("float32", 8, 4, floating=True, signed=True)
float64 = dtype("float64", 9, 8, floating=True, signed=True)
complex64 = dtype("complex64", 10, 8, complex_=True, signed=True)
complex128 = dtype("complex128", 11, 16, complex_=True, signed=True)
qint8 = dtype("qint8", 12, 1, signed=True, quantized=True)
quint8 = dtype("quint8", 13, 1, quantized=True)
qint32 = dtype("qint32", 14, 4, signed=True, quantized=True)
qint16 = dtype("qint16", 15, 2, signed=True, quantized=True)
quint4x2 = dtype("quint4x2", 16, 1, quantized=True)
quint2x4 = dtype("quint2x4", 17, 1, quantized=True)

# PyTorch aliases
float = float32
double = float64
half = float16
short = int16
long = int64
byte = uint8
int = int32
cfloat = complex64
cdouble = complex128

_BY_CODE = {
    0: bool, 1: uint8, 2: int8, 3: int16, 4: int32, 5: int64, 6: float16, 7: bfloat16,
    8: float32, 9: float64, 10: complex64, 11: complex128, 12: qint8, 13: quint8,
    14: qint32, 15: qint16, 16: quint4x2, 17: quint2x4,
}
_BY_NAME = {d.name: d for d in _BY_CODE.values()}
_BY_NAME.update({
    "float": float32, "double": float64, "half": float16, "short": int16, "long": int64,
    "int": int32, "byte": uint8, "cfloat": complex64, "cdouble": complex128,
})


def from_code(code: int) -> dtype:
    return _BY_CODE[code]


def resolve(value) -> dtype:
    if isinstance(value, dtype):
        return value
    if isinstance(value, str):
        if value in _BY_NAME:
            return _BY_NAME[value]
        if value.startswith("bloodtorch."):
            return _BY_NAME[value[len("bloodtorch."):]]
        if value.startswith("torch."):
            return _BY_NAME[value[len("torch."):]]
    raise TypeError(f"invalid dtype: {value!r}")
