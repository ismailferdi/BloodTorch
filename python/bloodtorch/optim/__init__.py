"""torch.optim-equivalent optimizers operating on native Blood tensors."""
from __future__ import annotations

import math

import bloodtorch as bt
from ..tensor import Tensor


def _assign(param: Tensor, new_value: Tensor) -> None:
    """Replace the storage metadata behind a parameter wrapper, keeping requires_grad."""
    v = new_value.detach()
    v.requires_grad_(True)
    param._id = v._id


class Optimizer:
    def __init__(self, params, defaults):
        self.defaults = defaults
        if isinstance(params, Tensor):
            raise TypeError("params argument must be an iterable of tensors, not a single Tensor")
        params = list(params)
        if not params:
            raise ValueError("optimizer got an empty parameter list")
        if isinstance(params[0], dict):
            self.param_groups = [dict(defaults, **g) for g in params]
        else:
            self.param_groups = [dict(defaults, params=params)]
        self.state = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        _ = set_to_none
        from .. import _native
        _native.zero_grad(bt._context.default_engine())

    def add_param_group(self, param_group: dict) -> None:
        self.param_groups.append(dict(self.defaults, **param_group))

    def step(self):
        raise NotImplementedError

    def state_dict(self):
        from collections import OrderedDict
        sd = OrderedDict()
        sd["state"] = self.state
        sd["param_groups"] = [{k: v for k, v in g.items() if k != "params"} for g in self.param_groups]
        return sd

    def load_state_dict(self, state_dict):
        self.state = state_dict["state"]
        for group, saved in zip(self.param_groups, state_dict["param_groups"]):
            group.update(saved)


class SGD(Optimizer):
    def __init__(self, params, lr: float = 1e-3, momentum: float = 0.0,
                 dampening: float = 0.0, weight_decay: float = 0.0, nesterov: bool = False,
                 maximize: bool = False, foreach=None, differentiable: bool = False):
        _ = foreach, differentiable
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        super().__init__(params, dict(lr=lr, momentum=momentum, dampening=dampening,
                                      weight_decay=weight_decay, nesterov=nesterov,
                                      maximize=maximize))

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        with bt.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                momentum = group["momentum"]
                dampening = group["dampening"]
                wd = group["weight_decay"]
                nesterov = group["nesterov"]
                maximize = group["maximize"]
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    d_p = grad
                    if maximize:
                        d_p = -d_p
                    if wd != 0:
                        d_p = d_p + wd * p
                    key = id(p)
                    if momentum != 0:
                        buf = self.state.get(key)
                        if buf is None:
                            buf = d_p.clone()
                            self.state[key] = buf
                        else:
                            buf.mul_(1.0) if False else None
                            buf_new = buf * momentum + d_p * (1.0 - dampening)
                            self.state[key] = buf_new
                            buf = buf_new
                        if nesterov:
                            d_p = d_p + buf * momentum
                        else:
                            d_p = buf
                    new_p = p - lr * d_p
                    _assign(p, new_p)
        return loss


class Adam(Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, amsgrad: bool = False, maximize: bool = False,
                 foreach=None, capturable: bool = False, differentiable: bool = False,
                 fused=None):
        _ = foreach, capturable, differentiable, fused
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                      amsgrad=amsgrad, maximize=maximize))

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        with bt.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                b1, b2 = group["betas"]
                eps = group["eps"]
                wd = group["weight_decay"]
                maximize = group["maximize"]
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    key = id(p)
                    st = self.state.get(key)
                    if st is None:
                        st = {
                            "step": 0,
                            "exp_avg": bt.zeros_like(p),
                            "exp_avg_sq": bt.zeros_like(p),
                        }
                        self.state[key] = st
                    st["step"] += 1
                    t = st["step"]
                    if maximize:
                        grad = -grad
                    if wd != 0:
                        grad = grad + wd * p
                    m = st["exp_avg"] * b1 + grad * (1.0 - b1)
                    v = st["exp_avg_sq"] * b2 + (grad * grad) * (1.0 - b2)
                    st["exp_avg"] = m
                    st["exp_avg_sq"] = v
                    m_hat = m / (1.0 - b1 ** t)
                    v_hat = v / (1.0 - b2 ** t)
                    new_p = p - lr * m_hat / (v_hat.sqrt() + eps)
                    _assign(p, new_p)
        return loss


class AdamW(Adam):
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 1e-2, amsgrad: bool = False, maximize: bool = False,
                 foreach=None, capturable: bool = False, differentiable: bool = False,
                 fused=None):
        _ = amsgrad
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=0.0,
                         maximize=maximize, foreach=foreach, capturable=capturable,
                         differentiable=differentiable, fused=fused)
        for g in self.param_groups:
            g["weight_decay"] = weight_decay
            g["decoupled_weight_decay"] = True

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        with bt.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                b1, b2 = group["betas"]
                eps = group["eps"]
                wd = group["weight_decay"]
                maximize = group["maximize"]
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    key = id(p)
                    st = self.state.get(key)
                    if st is None:
                        st = {"step": 0, "exp_avg": bt.zeros_like(p),
                              "exp_avg_sq": bt.zeros_like(p)}
                        self.state[key] = st
                    st["step"] += 1
                    t = st["step"]
                    if maximize:
                        grad = -grad
                    m = st["exp_avg"] * b1 + grad * (1.0 - b1)
                    v = st["exp_avg_sq"] * b2 + (grad * grad) * (1.0 - b2)
                    st["exp_avg"] = m
                    st["exp_avg_sq"] = v
                    m_hat = m / (1.0 - b1 ** t)
                    v_hat = v / (1.0 - b2 ** t)
                    base = p * (1.0 - lr * wd) if wd != 0 else p
                    new_p = base - lr * m_hat / (v_hat.sqrt() + eps)
                    _assign(p, new_p)
        return loss


class RMSprop(Optimizer):
    def __init__(self, params, lr: float = 1e-2, alpha: float = 0.99, eps: float = 1e-8,
                 weight_decay: float = 0.0, momentum: float = 0.0, centered: bool = False):
        super().__init__(params, dict(lr=lr, alpha=alpha, eps=eps, weight_decay=weight_decay,
                                      momentum=momentum, centered=centered))

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        with bt.no_grad():
            for group in self.param_groups:
                lr, alpha, eps = group["lr"], group["alpha"], group["eps"]
                wd, momentum, centered = group["weight_decay"], group["momentum"], group["centered"]
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    key = id(p)
                    st = self.state.get(key)
                    if st is None:
                        st = {"step": 0, "square_avg": bt.zeros_like(p)}
                        if momentum > 0:
                            st["momentum_buffer"] = bt.zeros_like(p)
                        if centered:
                            st["grad_avg"] = bt.zeros_like(p)
                        self.state[key] = st
                    st["step"] += 1
                    if wd != 0:
                        grad = grad + wd * p
                    sq = st["square_avg"] * alpha + (grad * grad) * (1.0 - alpha)
                    st["square_avg"] = sq
                    if centered:
                        ga = st["grad_avg"] * alpha + grad * (1.0 - alpha)
                        st["grad_avg"] = ga
                        avg = sq - ga * ga
                    else:
                        avg = sq
                    if momentum > 0:
                        mb = st["momentum_buffer"] * momentum + grad / (avg.sqrt() + eps)
                        st["momentum_buffer"] = mb
                        new_p = p - lr * mb
                    else:
                        new_p = p - lr * grad / (avg.sqrt() + eps)
                    _assign(p, new_p)
        return loss


class Adagrad(Optimizer):
    def __init__(self, params, lr: float = 1e-2, lr_decay: float = 0.0,
                 weight_decay: float = 0.0, initial_accumulator_value: float = 0.0,
                 eps: float = 1e-10):
        super().__init__(params, dict(lr=lr, lr_decay=lr_decay, weight_decay=weight_decay,
                                      initial_accumulator_value=initial_accumulator_value,
                                      eps=eps))

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        with bt.no_grad():
            for group in self.param_groups:
                lr, lr_decay = group["lr"], group["lr_decay"]
                wd, eps = group["weight_decay"], group["eps"]
                init = group["initial_accumulator_value"]
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    key = id(p)
                    st = self.state.get(key)
                    if st is None:
                        st = {"step": 0, "sum": bt.full(tuple(p.shape), init, dtype=p.dtype)}
                        self.state[key] = st
                    st["step"] += 1
                    if wd != 0:
                        grad = grad + wd * p
                    s = st["sum"] + grad * grad
                    st["sum"] = s
                    clr = lr / (1.0 + (st["step"] - 1) * lr_decay)
                    new_p = p - clr * grad / (s.sqrt() + eps)
                    _assign(p, new_p)
        return loss


class Adamax(Optimizer):
    def __init__(self, params, lr: float = 2e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, maximize: bool = False):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                                      maximize=maximize))

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        with bt.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                b1, b2 = group["betas"]
                eps, wd = group["eps"], group["weight_decay"]
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    key = id(p)
                    st = self.state.get(key)
                    if st is None:
                        st = {"step": 0, "exp_avg": bt.zeros_like(p), "exp_inf": bt.zeros_like(p)}
                        self.state[key] = st
                    st["step"] += 1
                    t = st["step"]
                    if group["maximize"]:
                        grad = -grad
                    if wd != 0:
                        grad = grad + wd * p
                    m = st["exp_avg"] * b1 + grad * (1.0 - b1)
                    inf = max_tensor(st["exp_inf"] * b2, grad.abs())
                    st["exp_avg"] = m
                    st["exp_inf"] = inf
                    new_p = p - (lr / (1.0 - b1 ** t)) * m / (inf + eps)
                    _assign(p, new_p)
        return loss


def max_tensor(a: Tensor, b: Tensor) -> Tensor:
    return bt.maximum(a, b)


class Adadelta(Optimizer):
    def __init__(self, params, lr: float = 1.0, rho: float = 0.9, eps: float = 1e-6,
                 weight_decay: float = 0.0):
        super().__init__(params, dict(lr=lr, rho=rho, eps=eps, weight_decay=weight_decay))

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        with bt.no_grad():
            for group in self.param_groups:
                lr, rho, eps, wd = group["lr"], group["rho"], group["eps"], group["weight_decay"]
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    key = id(p)
                    st = self.state.get(key)
                    if st is None:
                        st = {"step": 0, "square_avg": bt.zeros_like(p),
                              "acc_delta": bt.zeros_like(p)}
                        self.state[key] = st
                    st["step"] += 1
                    if wd != 0:
                        grad = grad + wd * p
                    sq = st["square_avg"] * rho + (grad * grad) * (1.0 - rho)
                    st["square_avg"] = sq
                    delta = (st["acc_delta"] + eps).sqrt() / (sq + eps).sqrt() * grad
                    acc = st["acc_delta"] * rho + (delta * delta) * (1.0 - rho)
                    st["acc_delta"] = acc
                    new_p = p - lr * delta
                    _assign(p, new_p)
        return loss


class NAdam(Adam):
    def __init__(self, params, lr: float = 2e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, momentum_decay: float = 0.004,
                 decoupled_weight_decay: bool = False):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        self.momentum_decay = momentum_decay
        self.decoupled_weight_decay = decoupled_weight_decay

    def step(self, closure=None):
        raise NotImplementedError(
            "NAdam exact update rule is not implemented in BloodTorch; this class is not "
            "usable for training yet (status: designed)")


class RAdam(Adam):
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    def step(self, closure=None):
        raise NotImplementedError(
            "RAdam exact update rule is not implemented in BloodTorch; this class is not "
            "usable for training yet (status: designed)")


class Rprop(Optimizer):
    def __init__(self, params, lr: float = 1e-2, etas=(0.5, 1.2), step_sizes=(1e-6, 50.0)):
        super().__init__(params, dict(lr=lr, etas=etas, step_sizes=step_sizes))

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        with bt.no_grad():
            for group in self.param_groups:
                lr = group["lr"]
                eta_minus, eta_plus = group["etas"]
                step_min, step_max = group["step_sizes"]
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    key = id(p)
                    st = self.state.get(key)
                    if st is None:
                        st = {
                            "step": 0,
                            "prev": bt.zeros_like(p),
                            "step_size": bt.full(tuple(p.shape), lr, dtype=p.dtype),
                        }
                        self.state[key] = st
                    st["step"] += 1
                    prev = st["prev"]
                    ss = st["step_size"]
                    prod = grad * prev
                    pos = (prod > 0).to(p.dtype)
                    neg = (prod < 0).to(p.dtype)
                    eq = (prod == 0).to(p.dtype)
                    factor = pos * eta_plus + neg * eta_minus + eq * 1.0
                    new_ss = bt.clamp(ss * factor, step_min, step_max)
                    grad_eff = grad * (1.0 - neg)
                    gsign = bt.sign(grad_eff)
                    new_p = p - gsign * new_ss
                    st["step_size"] = new_ss
                    st["prev"] = grad_eff
                    _assign(p, new_p)
        return loss


class LBFGS(Optimizer):
    def __init__(self, params, lr: float = 1.0, max_iter: int = 20, max_eval=None,
                 tolerance_grad: float = 1e-7, tolerance_change: float = 1e-9,
                 history_size: int = 100, line_search_fn=None):
        _ = max_eval, tolerance_grad, tolerance_change, line_search_fn
        super().__init__(params, dict(lr=lr, max_iter=max_iter, history_size=history_size))
        self.closure = None

    def step(self, closure=None):
        if closure is None:
            raise RuntimeError("LBFGS requires a closure")
        loss = closure()
        # Simplified steepest-descent fallback is NOT a real LBFGS; keep explicit status.
        raise NotImplementedError("LBFGS two-loop recursion is scheduled for phase 6")


class ASGD(Optimizer):
    def __init__(self, params, lr: float = 1e-2, lambd: float = 1e-4, alpha: float = 0.75,
                 t0: float = 1e6, weight_decay: float = 0.0, foreach=None,
                 maximize: bool = False, differentiable: bool = False, capturable: bool = False):
        _ = foreach, differentiable, capturable
        super().__init__(params, dict(lr=lr, lambd=lambd, alpha=alpha, t0=t0,
                                      weight_decay=weight_decay, maximize=maximize))

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        with bt.no_grad():
            for group in self.param_groups:
                lr, lambd, alpha, t0 = (group["lr"], group["lambd"], group["alpha"],
                                        group["t0"])
                wd = group["weight_decay"]
                maximize = group["maximize"]
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    key = id(p)
                    st = self.state.get(key)
                    if st is None:
                        st = {"step": 0, "eta": float(lr), "mu": 1.0, "ax": bt.zeros_like(p)}
                        self.state[key] = st
                    st["step"] += 1
                    step = st["step"]
                    if maximize:
                        grad = -grad
                    if wd != 0:
                        grad = grad + p * wd
                    eta = st["eta"]
                    mu = st["mu"]
                    new_p = p * (1.0 - lambd * eta) - grad * eta
                    if mu != 1.0:
                        ax = st["ax"]
                        st["ax"] = ax + (new_p - ax) * mu
                    else:
                        st["ax"] = new_p.clone()
                    st["eta"] = lr / ((1.0 + lambd * lr * step) ** alpha)
                    st["mu"] = 1.0 / max(1.0, step - t0)
                    _assign(p, new_p)
        return loss


class SparseAdam(Adam):
    def step(self, closure=None):
        raise NotImplementedError(
            "SparseAdam sparse-gradient update rule is not implemented in BloodTorch; this "
            "class is not usable for training yet (status: designed)")


__all__ = [
    "Optimizer", "SGD", "Adam", "AdamW", "RMSprop", "Adagrad", "Adamax", "Adadelta",
    "NAdam", "RAdam", "Rprop", "ASGD", "LBFGS",
]
