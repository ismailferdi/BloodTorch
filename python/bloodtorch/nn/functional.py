"""torch.nn.functional-equivalent operations built on native Blood tensor ops."""
from __future__ import annotations

import math

import bloodtorch as bt
from ..tensor import Tensor


def linear(input: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    out = input @ weight.t()
    if bias is not None:
        out = out + bias
    return out


def relu(input: Tensor, inplace: bool = False) -> Tensor:
    _ = inplace
    return input.relu()


def sigmoid(input: Tensor) -> Tensor:
    return input.sigmoid()


def tanh(input: Tensor) -> Tensor:
    return input.tanh()


def leaky_relu(input: Tensor, negative_slope: float = 0.01, inplace: bool = False) -> Tensor:
    _ = inplace
    mask = (input > 0).to(input.dtype)
    return input * mask + input * ((1.0 - mask) * negative_slope)


def elu(input: Tensor, alpha: float = 1.0, inplace: bool = False) -> Tensor:
    _ = inplace
    pos = (input > 0).to(input.dtype)
    return pos * input + (1.0 - pos) * (alpha * (input.exp() - 1.0))


def gelu(input: Tensor, approximate: str = "none") -> Tensor:
    if approximate == "tanh":
        c = math.sqrt(2.0 / math.pi)
        return 0.5 * input * (1.0 + (c * (input + 0.044715 * (input ** 3))).tanh())
    return 0.5 * input * (1.0 + bt.erf(input / math.sqrt(2.0))) if hasattr(bt, "erf") else \
        0.5 * input * (1.0 + (0.7978845608028654 * (input + 0.044715 * (input ** 3))).tanh())


def softmax(input: Tensor, dim: int | None = None, dtype=None) -> Tensor:
    _ = dtype
    if dim is None:
        dim = -1
    shifted = input - input.max(dim=dim, keepdim=True) if hasattr(Tensor, "max") else input
    ex = shifted.exp()
    return ex / ex.sum(dim=dim, keepdim=True)


def log_softmax(input: Tensor, dim: int | None = None, dtype=None) -> Tensor:
    _ = dtype
    if dim is None:
        dim = -1
    shift = input - input.max(dim=dim, keepdim=True) if hasattr(Tensor, "max") else input
    return shift - shift.exp().sum(dim=dim, keepdim=True).log()


def mse_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    loss = ((input - target) ** 2)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"invalid reduction: {reduction}")


def l1_loss(input: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    loss = (input - target).abs()
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"invalid reduction: {reduction}")


def smooth_l1_loss(input: Tensor, target: Tensor, reduction: str = "mean", beta: float = 1.0) -> Tensor:
    d = (input - target).abs()
    small = (d < beta).to(d.dtype)
    loss = small * (0.5 * d * d / beta) + (1.0 - small) * (d - 0.5 * beta)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"invalid reduction: {reduction}")


def _one_hot(targets: Tensor, num_classes: int, dtype) -> Tensor:
    idx = targets.long().tolist()
    if isinstance(idx, int):
        idx = [idx]
    flat = []
    for i in idx:
        if i < 0 or i >= num_classes:
            raise IndexError(f"target {i} out of range for {num_classes} classes")
        row = [0.0] * num_classes
        row[i] = 1.0
        flat.append(row)
    return bt.tensor(flat, dtype=dtype)


def cross_entropy(input: Tensor, target: Tensor, weight=None, size_average=None,
                  ignore_index: int = -100, reduce=None, reduction: str = "mean") -> Tensor:
    _ = size_average, reduce
    if weight is not None:
        raise NotImplementedError("weighted cross_entropy is not implemented yet")
    shape = list(input.shape)
    if not shape:
        raise ValueError("cross_entropy expects at least 1-D input")
    num_classes = shape[-1]
    flat_in = input.reshape(-1, num_classes)
    logp = log_softmax(flat_in, dim=-1)
    if tuple(target.shape) == tuple(flat_in.shape) and target.dtype.is_floating_point:
        nll = -(target * logp).sum(dim=-1)
    else:
        oh = _one_hot(target, num_classes, input.dtype)
        nll = -(oh * logp).sum(dim=-1)
    if reduction == "mean":
        return nll.mean()
    if reduction == "sum":
        return nll.sum()
    if reduction == "none":
        return nll
    raise ValueError(f"invalid reduction: {reduction}")


def nll_loss(input: Tensor, target: Tensor, weight=None, ignore_index: int = -100,
             reduction: str = "mean") -> Tensor:
    _ = weight, ignore_index
    shape = list(input.shape)
    num_classes = shape[-1]
    flat_in = input.reshape(-1, num_classes)
    oh = _one_hot(target, num_classes, input.dtype)
    nll = -(oh * flat_in).sum(dim=-1)
    if reduction == "mean":
        return nll.mean()
    if reduction == "sum":
        return nll.sum()
    if reduction == "none":
        return nll
    raise ValueError(f"invalid reduction: {reduction}")


def binary_cross_entropy(input: Tensor, target: Tensor, weight=None,
                         reduction: str = "mean") -> Tensor:
    if weight is not None:
        raise NotImplementedError("weighted binary_cross_entropy is not implemented yet")
    eps = 1e-12
    loss = -(target * (input + eps).log() + (1.0 - target) * (1.0 - input + eps).log())
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"invalid reduction: {reduction}")


def kl_div(input: Tensor, target: Tensor, reduction: str = "mean", log_target: bool = False) -> Tensor:
    if log_target:
        loss = (target.exp() * (target - input))
    else:
        loss = target * (target.log() - input)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"invalid reduction: {reduction}")
