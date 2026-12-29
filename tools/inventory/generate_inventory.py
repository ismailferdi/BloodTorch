#!/usr/bin/env python3
"""Generate compat/inventory.csv by introspecting the pinned PyTorch CPU oracle.

Run with the oracle venv:
    .venv-oracle/bin/python tools/inventory/generate_inventory.py

Columns: module, symbol, kind, tier, cpu_supported, deprecated, status, test_ref, notes
Statuses: not-researched, researched, designed, implemented, unit-tested,
          differential-tested, fully-validated, excluded
Private/undocumented symbols are kind=private and excluded from completion counts.
Accelerator-only symbols have cpu_supported=false, status=excluded and notes starting
with "accelerator-only".
"""
from __future__ import annotations

import csv
import importlib
import inspect
import json
import re
import sys
import warnings
import zlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "compat" / "inventory.csv"
META = ROOT / "compat" / "inventory_meta.json"
DOCS_INV = ROOT / "compat" / "pytorch_2.16_objects.inv"

PINNED = {
    "torch_version": "2.16.0+cpu",
    "release_date": "2026-12-17",
    "docs_url": "https://docs.pytorch.org/docs/stable/",
    "source_revision": "3136e671b6655d0fc6b0ac390914ce030fdb473c",
    "blood_toolchain": "0.0.26",
    "blood_skill_snapshot": "v0.0.26",
}

MODULES = [
    "torch",
    "torch.nn",
    "torch.nn.functional",
    "torch.optim",
    "torch.optim.lr_scheduler",
    "torch.utils.data",
    "torch.autograd",
    "torch.linalg",
    "torch.fft",
    "torch.special",
    "torch.sparse",
    "torch.quantization",
    "torch.distributed",
    "torch.jit",
    "torch.export",
]

# Symbols that are public submodules of the requested inventory even when absent from __all__.
PUBLIC_SUBMODULES = {
    "nn", "optim", "autograd", "utils", "linalg", "fft", "special", "sparse",
    "quantization", "distributed", "jit", "export", "compiler", "fx", "amp",
    "distributions", "func", "random", "signal", "onnx", "testing", "profiler",
    "backends", "ao", "functional", "lr_scheduler", "data", "cuda", "xpu", "mps",
    "mtia", "hip",
}

TYPING_INTERNAL = {
    "Any", "Callable", "Dict", "List", "Mapping", "MutableMapping", "Optional",
    "Sequence", "Iterable", "Iterator", "Set", "Tuple", "Union", "TYPE_CHECKING",
    "annotations", "Literal", "TypedDict", "Self", "SupportsFloat", "Type",
    "TypeVar", "Generic", "Protocol", "ClassVar", "Final", "overload", "cast",
    "ref", "partial", "bisect_right", "inf", "math", "warnings", "types",
    "inspect", "functools", "logging", "os", "zipfile", "contextmanager",
    "builtins", "importlib", "sys", "time", "gc", "weakref", "ctypes", "copy",
    "pickle", "abc", "dataclasses", "enum", "operator", "re", "random", "io",
    "typing", "collections", "itertools", "nested", "OrderedDict", "deque",
    "Counter", "defaultdict", "Path", "PathLike", "FileLike", "IO", "TextIO",
    "BinaryIO", "BufferedIOBase", "Queue", "Empty", "Full", "Thread", "Process",
    "Lock", "RLock", "Condition", "Semaphore", "Barrier",
}

ACCEL_TOKENS = (
    "cuda", "cudnn", "nccl", "rocm", "hip", "mps", "metal", "xpu", "cusparselt",
    "cutlass", "triton", "flash_attn", "cufft", "curand", "cublas", "cugraph",
    "nvfuser", "aic", "mtia", "maia", "privateuse1",
)

TOP_TIER2 = {
    "nn", "optim", "autograd", "utils", "func", "save", "load", "serialization",
    "functional",
}
TOP_TIER3 = {
    "linalg", "fft", "special", "sparse", "quantization", "distributed", "jit",
    "export", "compile", "compiler", "fx", "profiler", "testing", "distributions",
    "signal", "amp", "backends", "ao", "onnx", "masked", "jagged",
}
TOP_ACCEL = {"cuda", "xpu", "mps", "mtia", "hip", "nccl", "cudnn"}

DIFF = "tests/compatibility/diff_core.py::"
PYT = "tests/python/"

# ---------------------------------------------------------------------------
# Status/evidence registry for symbols implemented in BloodTorch today.
# Every reference is validated below against an existing test file and test name.
# ---------------------------------------------------------------------------
IMPLEMENTED: dict[tuple[str, str], tuple[str, str, str]] = {}


def add(mod, name, status, test_ref, notes=""):
    IMPLEMENTED[(mod, name)] = (status, test_ref, notes)


# Top-level torch: dtypes and core types
for n in ["bool", "uint8", "int8", "int16", "int32", "int64", "float16",
          "bfloat16", "float32", "float64", "complex64", "complex128", "dtype",
          "float", "double", "half", "short", "long", "int",
          "cfloat", "cdouble"]:
    add("torch", n, "unit-tested", PYT + "test_frontend.py::TestCreationAndMetadata.test_misc_api",
        "Python frontend dtype object/alias; promotion validated in diff_core.test_promotion")
add("torch", "Tensor", "unit-tested", PYT + "test_frontend.py::TestCreationAndMetadata.test_nested_shape",
    "metadata/views/operators covered across frontend + differential tests")
add("torch", "device", "unit-tested", PYT + "test_frontend.py::TestCreationAndMetadata.test_misc_api", "CPU only")

# Creation
for n in ["zeros", "ones", "full", "eye", "arange", "linspace", "logspace"]:
    add("torch", n, "differential-tested", DIFF + "test_creation")
for n, ref in [
    ("tensor", PYT + "test_frontend.py::TestCreationAndMetadata.test_tensor_inference"),
    ("as_tensor", PYT + "test_frontend.py::TestCreationAndMetadata.test_misc_api"),
    ("empty", PYT + "test_frontend.py::TestCreationAndMetadata.test_misc_api"),
    ("zeros_like", PYT + "test_frontend.py::TestCreationAndMetadata.test_misc_api"),
    ("ones_like", PYT + "test_frontend.py::TestCreationAndMetadata.test_misc_api"),
    ("full_like", PYT + "test_frontend.py::TestCreationAndMetadata.test_misc_api"),
]:
    add("torch", n, "unit-tested", ref)

# Binary/unary/comparison/reduction/view/linalg operators
for n in ["add", "sub", "mul", "div", "pow", "floor_divide", "remainder",
          "maximum", "minimum"]:
    add("torch", n, "differential-tested", DIFF + "test_binary")
for n in ["neg", "abs", "exp", "log", "sqrt", "sin", "cos", "tanh", "relu", "sigmoid",
          "floor", "ceil", "round", "trunc", "sign", "reciprocal", "square",
          "log1p", "expm1", "erf"]:
    add("torch", n, "differential-tested", DIFF + "test_unary")
for n in ["eq", "ne", "lt", "le", "gt", "ge"]:
    add("torch", n, "differential-tested", DIFF + "test_comparisons")
for n in ["sum", "mean", "prod"]:
    add("torch", n, "differential-tested", DIFF + "test_reductions")
for n in ["argmax", "argmin", "all", "any"]:
    add("torch", n, "differential-tested", DIFF + "test_extra_reductions")
add("torch", "clamp", "differential-tested", DIFF + "test_clamp")
for n in ["reshape", "transpose", "permute", "cat", "stack"]:
    add("torch", n, "differential-tested", DIFF + "test_views")
for n in ["matmul", "mm", "bmm", "dot"]:
    add("torch", n, "differential-tested", DIFF + "test_matmul")

# Misc/frontend
for n in ["is_tensor", "get_default_dtype", "set_default_dtype"]:
    add("torch", n, "unit-tested", PYT + "test_frontend.py::TestCreationAndMetadata.test_misc_api")
for n in ["no_grad", "enable_grad", "set_grad_enabled", "inference_mode"]:
    add("torch", n, "unit-tested", PYT + "test_frontend.py::TestAutograd.test_autograd_module_apis")

# RNG (statistical/reproducibility tests; not bitstream-compatible with PyTorch)
rng_refs = {
    "manual_seed": "test_manual_seed_reproducible",
    "seed": "test_manual_seed_reproducible",
    "rand": "test_rand_range_and_mean",
    "randn": "test_randn_statistics",
    "normal": "test_normal_and_like",
    "rand_like": "test_normal_and_like",
    "randn_like": "test_normal_and_like",
    "randint": "test_randint_bernoulli_randperm",
    "bernoulli": "test_randint_bernoulli_randperm",
    "randperm": "test_randint_bernoulli_randperm",
}
for n, tn in rng_refs.items():
    add("torch", n, "unit-tested", PYT + "test_rng.py::TestRNG." + tn,
        "independent xoshiro256** RNG, not PyTorch MT19937 bitstream")

# Modules represented in the frontend
add("torch", "nn", "unit-tested", PYT + "test_training.py::TestTraining.test_classifier_adam",
    "Python orchestration over native ops; native Blood nn pending; partial surface")
add("torch", "optim", "unit-tested", PYT + "test_optim.py::TestOptim.test_sgd_momentum",
    "Python orchestration over native ops; partial surface")
add("torch", "autograd", "unit-tested", PYT + "test_frontend.py::TestAutograd.test_autograd_module_apis",
    "grad-mode contexts, backward, grad")

# torch.nn
NN_REFS = {
    "Module": "test_state_dict_roundtrip",
    "Parameter": "test_sequential_and_module_lists",
    "Sequential": "test_classifier_adam",
    "ModuleList": "test_sequential_and_module_lists",
    "ModuleDict": "test_sequential_and_module_lists",
    "ParameterList": "test_sequential_and_module_lists",
    "ParameterDict": "test_sequential_and_module_lists",
    "Linear": "test_linear_regression_sgd",
    "Bilinear": "test_misc_modules",
    "Identity": "test_misc_modules",
    "ReLU": "test_classifier_adam",
    "Sigmoid": "test_misc_modules",
    "Tanh": "test_classifier_adam",
    "LeakyReLU": "test_misc_modules",
    "GELU": "test_misc_modules",
    "Softmax": "test_misc_modules",
    "LogSoftmax": "test_misc_modules",
    "Flatten": "test_misc_modules",
    "Unflatten": "test_misc_modules",
    "Dropout": "test_dropout_eval",
    "Embedding": "test_embedding",
    "MSELoss": "test_loss_modules",
    "L1Loss": "test_loss_modules",
    "SmoothL1Loss": "test_loss_modules",
    "CrossEntropyLoss": "test_loss_modules",
    "NLLLoss": "test_loss_modules",
    "BCELoss": "test_loss_modules",
    "KLDivLoss": "test_loss_modules",
    "functional": "test_losses",
}
for n, tn in NN_REFS.items():
    ref = (PYT + "test_nn_functional.py::TestFunctional." + tn) if n == "functional" else (PYT + "test_training.py::TestTraining." + tn)
    add("torch.nn", n, "unit-tested", ref, "Python nn layer over native ops")

# torch.nn.functional
F_REFS = {
    "linear": ("test_classifier_adam", PYT + "test_training.py::TestTraining."),
    "relu": ("test_activations", PYT + "test_nn_functional.py::TestFunctional."),
    "sigmoid": ("test_activations", PYT + "test_nn_functional.py::TestFunctional."),
    "tanh": ("test_activations", PYT + "test_nn_functional.py::TestFunctional."),
    "leaky_relu": ("test_activations", PYT + "test_nn_functional.py::TestFunctional."),
    "elu": ("test_activations", PYT + "test_nn_functional.py::TestFunctional."),
    "gelu": ("test_activations", PYT + "test_nn_functional.py::TestFunctional."),
    "softmax": ("test_softmax_log_softmax", PYT + "test_nn_functional.py::TestFunctional."),
    "log_softmax": ("test_softmax_log_softmax", PYT + "test_nn_functional.py::TestFunctional."),
    "mse_loss": ("test_losses", PYT + "test_nn_functional.py::TestFunctional."),
    "l1_loss": ("test_losses", PYT + "test_nn_functional.py::TestFunctional."),
    "smooth_l1_loss": ("test_losses", PYT + "test_nn_functional.py::TestFunctional."),
    "cross_entropy": ("test_losses", PYT + "test_nn_functional.py::TestFunctional."),
    "nll_loss": ("test_losses", PYT + "test_nn_functional.py::TestFunctional."),
    "binary_cross_entropy": ("test_losses", PYT + "test_nn_functional.py::TestFunctional."),
    "kl_div": ("test_losses", PYT + "test_nn_functional.py::TestFunctional."),
}
for n, (tn, prefix) in F_REFS.items():
    add("torch.nn.functional", n, "unit-tested", prefix + tn,
        "gelu uses tanh approximation (no erf exposed yet)" if n == "gelu" else "")

# torch.optim
OPT_REFS = {
    "Optimizer": "test_param_groups",
    "SGD": "test_reference_matches_oracle",
    "Adam": "test_reference_matches_oracle",
    "AdamW": "test_reference_matches_oracle",
    "RMSprop": "test_reference_matches_oracle",
    "Adagrad": "test_reference_matches_oracle",
    "Adadelta": "test_reference_matches_oracle",
    "Adamax": "test_reference_matches_oracle",
    "ASGD": "test_reference_matches_oracle",
    "Rprop": "test_reference_matches_oracle",
}
for n, tn in OPT_REFS.items():
    note = ("Python optimizer over native ops"
            if n == "Optimizer"
            else "matches PyTorch oracle over 3-step f64 quadratic reference")
    add("torch.optim", n, "unit-tested", PYT + "test_optim.py::TestOptim." + tn, note)
for n in ["NAdam", "RAdam", "SparseAdam"]:
    add("torch.optim", n, "designed",
        PYT + "test_optim.py::TestOptim.test_unimplemented_optimizers_raise",
        "exact algorithm is not implemented; class is not usable for training; step raises NotImplementedError")
add("torch.optim", "LBFGS", "designed", PYT + "test_optim.py::TestOptim.test_lbfgs_not_implemented",
    "exact algorithm is not implemented; class is not usable for training; step raises NotImplementedError")

# torch.autograd
for n in ["backward", "grad", "no_grad", "enable_grad", "set_grad_enabled", "inference_mode"]:
    add("torch.autograd", n, "unit-tested", PYT + "test_frontend.py::TestAutograd.test_autograd_module_apis")

# ---------------------------------------------------------------------------
def is_accelerator(mod: str, name: str) -> bool:
    s = (mod + "." + name).lower()
    if mod.startswith("torch.optim") or mod.startswith("torch.nn"):
        # e.g. nn.DataParallel isn't a string token match; only explicit accelerator names
        pass
    tokens = ACCEL_TOKENS
    return any(tok in s for tok in tokens)


def tier_for(mod: str, name: str) -> int:
    if mod == "torch":
        if name in TOP_TIER3:
            return 3
        if name in TOP_TIER2:
            return 2
        return 1
    if mod in ("torch.nn", "torch.nn.functional", "torch.optim",
               "torch.optim.lr_scheduler", "torch.utils.data", "torch.autograd"):
        return 2
    if mod in ("torch.linalg", "torch.fft", "torch.special", "torch.sparse",
               "torch.quantization", "torch.distributed", "torch.jit", "torch.export"):
        return 3
    return 3


def kind_of(obj) -> str:
    if inspect.ismodule(obj):
        return "module"
    if inspect.isclass(obj):
        return "class"
    if inspect.isroutine(obj) or callable(obj):
        return "function"
    return "attribute"


def load_docs_names() -> set[str]:
    if not DOCS_INV.is_file():
        return set()
    raw = DOCS_INV.read_bytes()
    head, body = raw.split(b"\n", 4)[:4], raw.split(b"\n", 4)[4]
    _ = head
    text = zlib.decompress(body).decode("utf-8", "replace")
    names = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        fq = line.split(" ", 1)[0]
        names.add(fq)
    return names


DOC_NAMES = load_docs_names()


def is_private(mod_name: str, name: str, obj, mod) -> bool:
    if (mod_name, name) in IMPLEMENTED:
        return False
    if name.startswith("_"):
        return True
    if name in TYPING_INTERNAL:
        return True
    if inspect.ismodule(obj):
        return not getattr(obj, "__name__", "").startswith("torch")
    obj_mod = getattr(obj, "__module__", None)
    if obj_mod and not str(obj_mod).startswith("torch"):
        return True
    if name in PUBLIC_SUBMODULES:
        return False
    # Callables/classes are undocumented when absent from the official Sphinx
    # inventory, module __all__, and their own docstring. Attribute constants
    # (dtypes, layouts, memory formats) are kept as public API.
    if callable(obj) or inspect.isclass(obj):
        fq = f"{mod_name}.{name}"
        all_names = getattr(mod, "__all__", None) or []
        doc = getattr(obj, "__doc__", None)
        doc = doc if isinstance(doc, str) else ""
        documented = (fq in DOC_NAMES) or (name in all_names) or bool(doc.strip())
        if not documented:
            return True
    return False


def detect_deprecated(mod, name, obj) -> bool:
    doc = getattr(obj, "__doc__", None)
    doc = doc.lower() if isinstance(doc, str) else ""
    if "deprecated" in doc[:400]:
        return True
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            getattr(mod, name)
            for w in caught:
                if issubclass(w.category, (DeprecationWarning, FutureWarning)):
                    return True
    except Exception:
        pass
    return False


def validate_test_ref(ref: str) -> None:
    if not ref:
        return
    if "::" not in ref:
        raise ValueError(f"test_ref lacks :: separator: {ref}")
    rel, test_name = ref.split("::", 1)
    path = ROOT / rel
    if not path.is_file():
        raise ValueError(f"test_ref file missing: {rel}")
    text = path.read_text()
    leaf = test_name.split(".")[-1]
    if leaf not in text:
        raise ValueError(f"test_ref name {leaf!r} not found in {rel}")


def main() -> int:
    if torch.__version__ != PINNED["torch_version"]:
        print(f"WARNING: oracle torch version {torch.__version__} != pinned {PINNED['torch_version']}",
              file=sys.stderr)

    for _, (_, ref, _) in IMPLEMENTED.items():
        validate_test_ref(ref)

    rows: list[dict] = []
    found_keys: set[tuple[str, str]] = set()
    for mod_name in MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:
            rows.append({
                "module": mod_name, "symbol": "<module>", "kind": "module",
                "tier": "3", "cpu_supported": "true", "deprecated": "false",
                "status": "researched", "test_ref": "", "notes": f"import failed: {type(exc).__name__}: {exc}",
            })
            continue
        for name in sorted(n for n in dir(mod) if not n.startswith("_")):
            try:
                obj = getattr(mod, name)
            except Exception:
                continue
            private = is_private(mod_name, name, obj, mod)
            accel = is_accelerator(mod_name, name)
            dep = detect_deprecated(mod, name, obj)
            key = (mod_name, name)
            notes = ""
            tier = tier_for(mod_name, name)
            cpu = not accel
            if accel:
                kind = kind_of(obj)
                status = "excluded"
                test_ref = ""
                tier_s = "excluded"
                notes = "accelerator-only; excluded from CPU release scope"
            elif private:
                kind = "private"
                status = "excluded"
                test_ref = ""
                tier_s = "excluded"
                notes = "private/undocumented; excluded from completion count"
            else:
                kind = kind_of(obj)
                if key in IMPLEMENTED:
                    status, test_ref, extra = IMPLEMENTED[key]
                    found_keys.add(key)
                    notes = extra
                else:
                    status = "researched"
                    test_ref = ""
                if dep:
                    notes = (notes + "; " if notes else "") + "deprecated in reference build"
                tier_s = str(tier)
            rows.append({
                "module": mod_name,
                "symbol": name,
                "kind": kind,
                "tier": tier_s,
                "cpu_supported": "true" if cpu else "false",
                "deprecated": "true" if dep else "false",
                "status": status,
                "test_ref": test_ref,
                "notes": notes,
            })

    # torch.compile is a callable symbol in torch, ensure it exists as a row
    found_keys = {(r["module"], r["symbol"]) for r in rows}
    missing_mapping = [k for k in IMPLEMENTED if k not in found_keys]
    if missing_mapping:
        print("WARNING: implemented mapping entries not present in oracle:", sorted(missing_mapping),
              file=sys.stderr)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, lineterminator="\n", fieldnames=[
            "module", "symbol", "kind", "tier", "cpu_supported", "deprecated",
            "status", "test_ref", "notes",
        ])
        writer.writeheader()
        rows.sort(key=lambda r: (r["tier"], r["module"], r["symbol"]))
        writer.writerows(rows)

    statuses: dict[str, int] = {}
    tiers: dict[str, int] = {}
    excluded = 0
    for r in rows:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
        if r["tier"] != "excluded":
            tiers[r["tier"]] = tiers.get(r["tier"], 0) + 1
        else:
            excluded += 1
    meta = {
        "pinned": PINNED,
        "oracle": {
            "torch_version": torch.__version__,
            "git_version": torch.version.git_version,
            "cuda": torch.version.cuda,
            "hip": torch.version.hip,
        },
        "rows": len(rows),
        "by_status": dict(sorted(statuses.items())),
        "by_tier": dict(sorted(tiers.items())),
        "excluded_rows": excluded,
        "implemented_keys_missing_from_oracle": sorted(f"{m}.{s}" for m, s in missing_mapping),
        "docs_inventory_symbols": len(DOC_NAMES),
        "docs_inventory_version": "2.16",
    }
    META.write_text(json.dumps(meta, indent=2))
    print(f"wrote {OUT} ({len(rows)} rows)")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
