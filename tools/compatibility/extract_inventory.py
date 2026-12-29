#!/usr/bin/env python3
"""Extract the public CPU-relevant PyTorch API/operator inventory for the pinned reference.

Run only in an environment with the pinned reference PyTorch installed:
    .venv/bin/python tools/compatibility/extract_inventory.py
Writes tools/compatibility/pytorch_2.16.0.json (machine-readable compatibility catalog).
"""
from __future__ import annotations

import importlib
import inspect
import json
from pathlib import Path

import torch

PINNED = {
    "version": "2.16.0",
    "release_date": "2026-12-17",
    "docs_url": "https://docs.pytorch.org/docs/2.16/",
    "source_url": "https://github.com/pytorch/pytorch",
    "source_revision": "3136e671b6655d0fc6b0ac390914ce030fdb473c",
    "python": "3.14",
}

MODULES = [
    "torch", "torch.nn", "torch.nn.functional", "torch.optim", "torch.optim.lr_scheduler",
    "torch.linalg", "torch.fft", "torch.special", "torch.autograd", "torch.func",
    "torch.distributions", "torch.utils.data", "torch.sparse", "torch.ao.quantization",
    "torch.amp", "torch.distributed", "torch.fx", "torch.export", "torch.compiler",
    "torch.profiler", "torch.testing", "torch.serialization", "torch.random",
    "torch.backends", "torch.onnx", "torch.utils.benchmark", "torch.signal",
]


def kind_of(obj) -> str:
    if inspect.ismodule(obj):
        return "module"
    if inspect.isclass(obj):
        return "class"
    if inspect.isroutine(obj) or callable(obj):
        return "callable"
    return "attribute"


def main() -> None:
    out = {
        "reference": dict(PINNED),
        "runtime": {
            "torch_version": torch.__version__,
            "git_version": torch.version.git_version,
            "cuda": torch.version.cuda,
            "hip": torch.version.hip,
        },
        "modules": {},
        "schemas": [],
        "cpu_dispatch_registrations": [],
    }
    for mod_name in MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:  # optional submodules can be unavailable in CPU builds
            out["modules"][mod_name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        entries = {}
        all_names = [n for n in dir(mod) if not n.startswith("_")]
        for name in all_names:
            try:
                obj = getattr(mod, name)
            except Exception:
                obj = None
            entries[name] = kind_of(obj) if obj is not None else "unavailable"
        out["modules"][mod_name] = {"count": len(all_names), "names": entries}

    schemas = torch._C._jit_get_all_schemas()
    out["schemas"] = sorted(str(s) for s in schemas)

    for key in ("CPU", "CompositeImplicitAutograd"):
        try:
            regs = torch._C._dispatch_get_registrations_for_dispatch_key(key)
            if key == "CPU":
                out["cpu_dispatch_registrations"] = sorted(regs)
            else:
                out["composite_registrations"] = sorted(regs)
        except Exception as exc:
            out[key.lower() + "_error"] = str(exc)

    # Summary counts by operator namespace
    ns_counts: dict[str, int] = {}
    for s in out["schemas"]:
        name = s.split("(")[0] if "(" in s else s
        ns = name.split("::")[0] if "::" in name else "<other>"
        ns_counts[ns] = ns_counts.get(ns, 0) + 1
    out["schema_namespaces"] = dict(sorted(ns_counts.items(), key=lambda kv: -kv[1]))

    path = Path(__file__).resolve().parent / "pytorch_2.16.0.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    print(f"schemas={len(out['schemas'])} cpu_regs={len(out['cpu_dispatch_registrations'])}")
    for m, v in out["modules"].items():
        print(f"  {m}: {v.get('count', v.get('error'))}")


if __name__ == "__main__":
    main()
