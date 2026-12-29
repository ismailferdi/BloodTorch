"""Autograd frontend: grad-mode contexts and backward."""
from __future__ import annotations

from .. import _native as _n
from .. import _context
from ..tensor import Tensor

_grad_enabled_state = [True]


class _GradMode:
    def __init__(self, mode: bool):
        self.mode = mode
        self._previous: bool | None = None

    def __enter__(self):
        h = _context.default_engine()
        self._previous = _grad_enabled_state[-1]
        _n.set_grad_enabled(h, self.mode)
        _grad_enabled_state.append(self.mode)
        return self

    def __exit__(self, exc_type, exc, tb):
        h = _context.default_engine()
        _grad_enabled_state.pop()
        prev = self._previous if self._previous is not None else True
        _n.set_grad_enabled(h, prev)
        return False


class no_grad(_GradMode):
    def __init__(self):
        super().__init__(False)


class enable_grad(_GradMode):
    def __init__(self):
        super().__init__(True)


class set_grad_enabled:
    def __init__(self, mode: bool):
        self.mode = bool(mode)

    def __enter__(self):
        h = _context.default_engine()
        _n.set_grad_enabled(h, self.mode)
        _grad_enabled_state.append(self.mode)
        return self

    def __exit__(self, exc_type, exc, tb):
        h = _context.default_engine()
        if len(_grad_enabled_state) > 1:
            _grad_enabled_state.pop()
        prev = _grad_enabled_state[-1] if _grad_enabled_state else True
        _n.set_grad_enabled(h, prev)
        return False


class inference_mode(_GradMode):
    def __init__(self, mode: bool = True):
        super().__init__(False)


def backward(tensors, grad_tensors=None, retain_graph=None, create_graph=False):
    if isinstance(tensors, Tensor):
        tensors = (tensors,)
    for t in tensors:
        t.backward(gradient=None, retain_graph=retain_graph, create_graph=create_graph)


def grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False,
         allow_unused=False):
    if isinstance(outputs, Tensor):
        outputs = (outputs,)
    if isinstance(inputs, Tensor):
        inputs = (inputs,)
    h = _context.default_engine()
    _n.zero_grad(h)
    for out in outputs:
        out.backward(gradient=None, retain_graph=retain_graph, create_graph=create_graph)
    return tuple(t.grad for t in inputs)


def is_grad_enabled() -> bool:
    return _grad_enabled_state[-1]
