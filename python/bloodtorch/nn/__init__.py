"""torch.nn-equivalent module system built on the native Blood tensor engine."""
from __future__ import annotations

import math
from collections import OrderedDict

import bloodtorch as bt
from ..tensor import Tensor
from . import functional as F


class Parameter(Tensor):
    """A Tensor registered as a module parameter (requires_grad=True by default)."""

    def __init__(self, data=None, requires_grad: bool = True, _engine=None, _id=None):
        if _engine is not None:
            super().__init__(_engine, _id)
            if not requires_grad:
                self.requires_grad = False
            return
        t = data if isinstance(data, Tensor) else bt.tensor(data)
        super().__init__(t._engine, t._id)
        self.requires_grad_(requires_grad)


class Module:
    """Base class for all neural network modules."""

    def __init__(self):
        object.__setattr__(self, "_parameters", OrderedDict())
        object.__setattr__(self, "_buffers", OrderedDict())
        object.__setattr__(self, "_modules", OrderedDict())
        object.__setattr__(self, "training", True)

    def __setattr__(self, name, value):
        if name in ("_parameters", "_buffers", "_modules", "training"):
            object.__setattr__(self, name, value)
            return
        if isinstance(value, Module):
            self._modules[name] = value
        elif isinstance(value, Parameter):
            self._parameters[name] = value
        elif name in self._parameters:
            if value is None:
                del self._parameters[name]
            else:
                unint = value.detach().requires_grad_(True)
                value = Parameter(_engine=unint._engine, _id=unint._id)
                self._parameters[name] = value
                return
        elif name in self._modules and value is None:
            del self._modules[name]
        object.__setattr__(self, name, value)

    def __getattr__(self, name):
        params = self.__dict__.get("_parameters")
        if params is not None and name in params:
            return params[name]
        mods = self.__dict__.get("_modules")
        if mods is not None and name in mods:
            return mods[name]
        bufs = self.__dict__.get("_buffers")
        if bufs is not None and name in bufs:
            return bufs[name]
        raise AttributeError(name)

    def register_parameter(self, name: str, param: Parameter | None) -> None:
        if param is None:
            self._parameters.pop(name, None)
            return
        if not isinstance(param, Parameter):
            raise TypeError("register_parameter expects a Parameter")
        self._parameters[name] = param
        object.__setattr__(self, name, param)

    def register_buffer(self, name: str, tensor: Tensor | None) -> None:
        if tensor is None:
            self._buffers.pop(name, None)
            return
        self._buffers[name] = tensor
        object.__setattr__(self, name, tensor)

    def add_module(self, name: str, module: Module | None) -> None:
        if module is None:
            self._modules.pop(name, None)
            return
        self._modules[name] = module
        object.__setattr__(self, name, module)

    def children(self):
        return iter(self._modules.values())

    def modules(self):
        yield self
        for m in self._modules.values():
            yield from m.modules()

    def named_children(self):
        return iter(self._modules.items())

    def named_modules(self, memo=None, prefix: str = ""):
        if memo is None:
            memo = set()
        if id(self) in memo:
            return
        memo.add(id(self))
        yield prefix, self
        for name, module in self._modules.items():
            sub = prefix + ("." if prefix else "") + name
            yield from module.named_modules(memo, sub)

    def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
        seen = set()
        for name, param in self._parameters.items():
            if remove_duplicate and id(param) in seen:
                continue
            seen.add(id(param))
            yield (prefix + ("." if prefix else "") + name), param
        if recurse:
            for mname, module in self._modules.items():
                sub = prefix + ("." if prefix else "") + mname
                for name, param in module.named_parameters(sub, True, remove_duplicate):
                    yield name, param

    def parameters(self, recurse: bool = True):
        for _, p in self.named_parameters(recurse=recurse):
            yield p

    def named_buffers(self, prefix: str = "", recurse: bool = True):
        for name, buf in self._buffers.items():
            yield (prefix + ("." if prefix else "") + name), buf
        if recurse:
            for mname, module in self._modules.items():
                sub = prefix + ("." if prefix else "") + mname
                yield from module.named_buffers(sub, True)

    def buffers(self, recurse: bool = True):
        for _, b in self.named_buffers(recurse=recurse):
            yield b

    def state_dict(self, destination=None, prefix: str = "", keep_vars: bool = False):
        if destination is None:
            destination = OrderedDict()
        for name, param in self.named_parameters(recurse=False):
            destination[prefix + name] = param if keep_vars else param.detach()
        for name, buf in self.named_buffers(recurse=False):
            destination[prefix + name] = buf if keep_vars else buf.detach()
        for name, module in self._modules.items():
            module.state_dict(destination, prefix + name + ".", keep_vars)
        return destination

    def load_state_dict(self, state_dict, strict: bool = True):
        own = self.state_dict()
        missing = []
        unexpected = [k for k in state_dict if k not in own]
        for name, _ in self.named_parameters():
            if name not in state_dict:
                missing.append(name)
                continue
            src = state_dict[name]
            if tuple(src.shape) != tuple(dict(self.named_parameters())[name].shape):
                raise ValueError(f"shape mismatch loading {name}: {src.shape} vs {dict(self.named_parameters())[name].shape}")
            # Replace parameter tensor id in place so module code sees new data.
            tgt = dict(self.named_parameters())[name]
            new = src.detach().to(tgt.dtype)
            new.requires_grad_(True)
            tgt._id = new._id
        if strict and (missing or unexpected):
            raise RuntimeError(f"Error(s) in loading state_dict: missing {missing}, unexpected {unexpected}")
        return _IncompatibleKeys(missing, unexpected)

    def train(self, mode: bool = True):
        object.__setattr__(self, "training", mode)
        for m in self._modules.values():
            m.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def zero_grad(self, set_to_none: bool = True) -> None:
        _ = set_to_none
        from .. import _native
        _native.zero_grad(bt._context.default_engine())

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError("subclasses must implement forward")

    def apply(self, fn):
        for module in self.children():
            module.apply(fn)
        fn(self)
        return self

    def __repr__(self) -> str:
        lines = [f"{self.__class__.__name__}("]
        for name, module in self._modules.items():
            lines.append(f"  ({name}): {module!r}")
        for name, param in self._parameters.items():
            lines.append(f"  ({name}): Parameter(shape={tuple(param.shape)}, requires_grad={param.requires_grad})")
        lines.append(")")
        return "\n".join(lines)


class _IncompatibleKeys:
    def __init__(self, missing, unexpected):
        self.missing_keys = missing
        self.unexpected_keys = unexpected


class Identity(Module):
    def forward(self, input):
        return input


class Sequential(Module):
    def __init__(self, *args):
        super().__init__()
        if len(args) == 1 and isinstance(args[0], OrderedDict):
            for name, module in args[0].items():
                self.add_module(name, module)
        else:
            for idx, module in enumerate(args):
                self.add_module(str(idx), module)

    def forward(self, input):
        for module in self._modules.values():
            input = module(input)
        return input

    def __getitem__(self, idx):
        keys = list(self._modules.keys())
        if isinstance(idx, slice):
            seq = Sequential()
            for i in keys[idx]:
                seq.add_module(i, self._modules[i])
            return seq
        return self._modules[keys[idx]]

    def __len__(self):
        return len(self._modules)


class ModuleList(Module):
    def __init__(self, modules=None):
        super().__init__()
        if modules is not None:
            self.extend(modules)

    def append(self, module: Module):
        self.add_module(str(len(self._modules)), module)

    def extend(self, modules):
        for m in modules:
            self.append(m)

    def __getitem__(self, idx):
        keys = list(self._modules.keys())
        if isinstance(idx, slice):
            return ModuleList([self._modules[k] for k in keys[idx]])
        return self._modules[keys[idx]]

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())


class ModuleDict(Module):
    def __init__(self, modules=None):
        super().__init__()
        if modules is not None:
            for k, v in modules.items():
                self.add_module(k, v)

    def __getitem__(self, key):
        return self._modules[key]

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules)


class Linear(Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        bound = 1.0 / math.sqrt(in_features) if in_features > 0 else 0.0
        dt = dtype or bt.float32
        w = ((bt.rand(out_features, in_features, dtype=dt) * 2.0 - 1.0) * bound).detach()
        w.requires_grad_(True)
        self.weight = Parameter(_engine=w._engine, _id=w._id)
        if bias:
            b = ((bt.rand(out_features, dtype=dt) * 2.0 - 1.0) * bound).detach()
            b.requires_grad_(True)
            self.bias = Parameter(_engine=b._engine, _id=b._id)
        else:
            self.register_parameter("bias", None)

    def forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.weight, self.bias)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


class Bilinear(Module):
    def __init__(self, in1_features: int, in2_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in1_features = in1_features
        self.in2_features = in2_features
        self.out_features = out_features
        bound = 1.0 / math.sqrt(in1_features) if in1_features > 0 else 0.0
        w = ((bt.rand(out_features, in1_features, in2_features) * 2.0 - 1.0) * bound).detach()
        w.requires_grad_(True)
        self.weight = Parameter(_engine=w._engine, _id=w._id)
        if bias:
            b = ((bt.rand(out_features) * 2.0 - 1.0) * bound).detach()
            b.requires_grad_(True)
            self.bias = Parameter(_engine=b._engine, _id=b._id)
        else:
            self.register_parameter("bias", None)

    def forward(self, x1: Tensor, x2: Tensor) -> Tensor:
        # y_o = sum_ij x1_i W_oij x2_j
        prod = x1.unsqueeze(1).unsqueeze(1)  # placeholder transform not used: use einsum via matmul
        # Use batched matmul via broadcasting: x1 [N,I] -> [N,1,I], weight [O,I,J]
        w = self.weight  # [O, I, J]
        # For simplicity: compute over batch with loops over output dimension using Python ops
        outs = []
        for o in range(self.out_features):
            wo = w[o]  # [I, J]
            outs.append((x1 @ wo * x2).sum(dim=-1))
        out = bt.stack(outs, dim=-1)
        if self.bias is not None:
            out = out + self.bias
        return out


class ReLU(Module):
    def forward(self, input):
        return F.relu(input)


class Sigmoid(Module):
    def forward(self, input):
        return F.sigmoid(input)


class Tanh(Module):
    def forward(self, input):
        return F.tanh(input)


class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 0.01):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, input):
        return F.leaky_relu(input, self.negative_slope)


class GELU(Module):
    def __init__(self, approximate: str = "none"):
        super().__init__()
        self.approximate = approximate

    def forward(self, input):
        return F.gelu(input, self.approximate)


class Softmax(Module):
    def __init__(self, dim: int | None = None):
        super().__init__()
        self.dim = dim

    def forward(self, input):
        return F.softmax(input, self.dim)


class LogSoftmax(Module):
    def __init__(self, dim: int | None = None):
        super().__init__()
        self.dim = dim

    def forward(self, input):
        return F.log_softmax(input, self.dim)


class Flatten(Module):
    def __init__(self, start_dim: int = 1, end_dim: int = -1):
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, input):
        return input.flatten(self.start_dim, self.end_dim)


class Unflatten(Module):
    def __init__(self, dim: int, unflattened_size):
        super().__init__()
        self.dim = dim
        self.unflattened_size = tuple(unflattened_size)

    def forward(self, input):
        shape = list(input.shape)
        d = self.dim if self.dim >= 0 else self.dim + len(shape)
        shape[d:d + 1] = list(self.unflattened_size)
        return input.reshape(*shape)


class Dropout(Module):
    def __init__(self, p: float = 0.5, inplace: bool = False):
        super().__init__()
        if p < 0 or p > 1:
            raise ValueError("dropout probability has to be between 0 and 1")
        self.p = p
        self.inplace = inplace

    def forward(self, input):
        if not self.training or self.p == 0.0:
            return input
        if self.p == 1.0:
            return input * 0.0
        mask = (bt.rand(*input.shape, dtype=input.dtype) >= self.p).to(input.dtype)
        return input * mask / (1.0 - self.p)


class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx=None,
                 max_norm=None, norm_type: float = 2.0, scale_grad_by_freq: bool = False,
                 sparse: bool = False, _weight=None):
        super().__init__()
        if _weight is not None:
            self.weight = Parameter(_weight)
        else:
            self.weight = Parameter(bt.randn(num_embeddings, embedding_dim))
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        if padding_idx is not None:
            # Not mutating in place yet; documented limitation.
            pass

    def forward(self, input: Tensor) -> Tensor:
        idx = input.long().tolist()
        def rows(x):
            if isinstance(x, list):
                return bt.stack([rows(i) for i in x], 0)
            return self.weight[int(x)]
        return rows(idx)


class Loss(Module):
    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction


class MSELoss(Loss):
    def forward(self, input, target):
        return F.mse_loss(input, target, self.reduction)


class L1Loss(Loss):
    def forward(self, input, target):
        return F.l1_loss(input, target, self.reduction)


class SmoothL1Loss(Loss):
    def __init__(self, reduction: str = "mean", beta: float = 1.0):
        super().__init__(reduction)
        self.beta = beta

    def forward(self, input, target):
        return F.smooth_l1_loss(input, target, self.reduction, self.beta)


class CrossEntropyLoss(Loss):
    def __init__(self, weight=None, size_average=None, ignore_index: int = -100,
                 reduce=None, reduction: str = "mean", label_smoothing: float = 0.0):
        super().__init__(reduction)
        self.weight = weight
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(self, input, target):
        return F.cross_entropy(input, target, self.weight, reduction=self.reduction,
                               ignore_index=self.ignore_index)


class NLLLoss(Loss):
    def __init__(self, weight=None, size_average=None, ignore_index: int = -100,
                 reduce=None, reduction: str = "mean"):
        super().__init__(reduction)
        self.weight = weight
        self.ignore_index = ignore_index

    def forward(self, input, target):
        return F.nll_loss(input, target, self.weight, self.ignore_index, self.reduction)


class BCELoss(Loss):
    def __init__(self, weight=None, size_average=None, reduce=None, reduction: str = "mean"):
        super().__init__(reduction)
        self.weight = weight

    def forward(self, input, target):
        return F.binary_cross_entropy(input, target, self.weight, self.reduction)


class KLDivLoss(Loss):
    def __init__(self, size_average=None, reduce=None, reduction: str = "mean", log_target: bool = False):
        super().__init__(reduction)
        self.log_target = log_target

    def forward(self, input, target):
        return F.kl_div(input, target, self.reduction, self.log_target)


class ParameterList(Module):
    def __init__(self, values=None):
        super().__init__()
        if values is not None:
            for v in values:
                self.append(v)

    def append(self, value):
        idx = str(len(self._parameters))
        self._parameters[idx] = value
        object.__setattr__(self, idx, value)

    def __getitem__(self, idx):
        return list(self._parameters.values())[idx]

    def __len__(self):
        return len(self._parameters)


class ParameterDict(Module):
    def __init__(self, parameters=None):
        super().__init__()
        if parameters is not None:
            for k, v in parameters.items():
                self._parameters[k] = v
                object.__setattr__(self, k, v)

    def __getitem__(self, key):
        return self._parameters[key]

    def __len__(self):
        return len(self._parameters)

    def __iter__(self):
        return iter(self._parameters)


__all__ = [
    "Module", "Parameter", "Sequential", "ModuleList", "ModuleDict", "ParameterList",
    "ParameterDict", "Linear", "Bilinear", "Identity", "ReLU", "Sigmoid", "Tanh",
    "LeakyReLU", "GELU", "Softmax", "LogSoftmax", "Flatten", "Unflatten", "Dropout",
    "Embedding", "MSELoss", "L1Loss", "SmoothL1Loss", "CrossEntropyLoss", "NLLLoss",
    "BCELoss", "KLDivLoss", "functional",
]
