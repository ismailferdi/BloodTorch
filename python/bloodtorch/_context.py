"""Default native Engine handle management."""
from __future__ import annotations

import atexit

from . import _native

_default_engine: int | None = None


def default_engine() -> int:
    global _default_engine
    if _default_engine is None:
        h = _native.engine_new()
        if h == 0:
            raise _native.BloodTorchError("failed to create BloodTorch engine", -30)
        _default_engine = h

        def _cleanup() -> None:
            global _default_engine
            if _default_engine is not None:
                _native.engine_free(_default_engine)
                _default_engine = None

        atexit.register(_cleanup)
    return _default_engine
