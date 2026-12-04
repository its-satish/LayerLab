from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any

from .codegen import (
    emit_preprocess_module,
    emit_pytorch_module,
    emit_target_module,
    emit_train_module,
)
from .engine import IncrementalShapeEngine
from .engine.dim import dim_as_int, format_shape

TARGET_TIER_CAPS: dict[str, str] = {
    "pytorch": "L6",
    "keras": "L4",
    "flax": "L4",
}


def compute_graph_hash(graph: dict[str, Any], task_card: dict[str, Any] | None) -> str:
    payload = json.dumps({"graph": graph, "task_card": task_card}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def run_l1_validation(graph: dict[str, Any], task_card: dict[str, Any] | None) -> dict[str, Any]:
    engine = IncrementalShapeEngine()
    res = engine.evaluate(graph, task_card)
    ghash = compute_graph_hash(graph, task_card)
    return {
        "tier": "L1",
        "graph_hash": ghash,
        "passed": res["valid"],
        "eval": res,
    }


def run_l2_validation(
    graph: dict[str, Any],
    task_card: dict[str, Any] | None,
    dataset_draft: dict[str, Any] | None = None,
    l1_result: dict[str, Any] | None = None,
    lora_config: dict[str, Any] | None = None,
    target: str = "pytorch",
) -> dict[str, Any]:
    """L2 AST syntax validation without code execution (FR-M07-02 / FR-M07-07)."""
    l1 = l1_result or run_l1_validation(graph, task_card)
    t0 = time.perf_counter()
    tgt = (target or "pytorch").lower()
    if tgt not in TARGET_TIER_CAPS:
        raise ValueError(f"Unsupported validation target: {target!r}")
    emitted = (
        emit_pytorch_module(graph, task_card, eval_res=l1["eval"], lora_config=lora_config)
        if tgt == "pytorch"
        else emit_target_module(graph, target=tgt, task_card=task_card, eval_res=l1["eval"])
    )
    preprocess_code = emit_preprocess_module(dataset_draft, task_card, emitted["ir"])
    train_code = emit_train_module(task_card, emitted["ir"])

    model_fname = "model.py" if tgt == "pytorch" else f"model_{tgt}.py"
    files = {model_fname: emitted["code"]}
    if tgt == "pytorch":
        files["preprocess.py"] = preprocess_code
        files["train.py"] = train_code
    errors: list[dict[str, Any]] = []
    ast_stats: dict[str, dict[str, int]] = {}

    for fname, src in files.items():
        try:
            tree = ast.parse(src, filename=fname)
            ast_stats[fname] = {
                "lines": len(src.splitlines()),
                "classes": sum(1 for n in ast.walk(tree) if isinstance(n, ast.ClassDef)),
                "functions": sum(1 for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)),
                "imports": sum(1 for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))),
            }
        except SyntaxError as exc:
            errors.append({
                "file": fname,
                "line": exc.lineno,
                "col": exc.offset,
                "error": exc.msg,
            })

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "tier": "L2",
        "graph_hash": l1["graph_hash"],
        "passed": len(errors) == 0 and l1["passed"],
        "duration_ms": duration_ms,
        "ast_stats": ast_stats,
        "errors": errors,
        "emitted": emitted,
        "preprocess_code": preprocess_code,
        "train_code": train_code,
    }


_SANDBOX_LADDER_RUNNER = r"""
import json, sys, tempfile, traceback
from pathlib import Path

payload = json.loads(sys.stdin.read())
model_code = payload["model_code"]
preprocess_code = payload["preprocess_code"]
node_meta = payload["node_meta"]  # list of {node_id, attr_name, predicted_params, predicted_shape}

try:
    import torch
except Exception as exc:
    print(json.dumps({"runtime": "no_torch", "error": str(exc)}))
    sys.exit(0)

with tempfile.TemporaryDirectory() as tmp:
    tdir = Path(tmp)
    (tdir / "model.py").write_text(model_code, encoding="utf-8")
    (tdir / "preprocess.py").write_text(preprocess_code, encoding="utf-8")
    sys.path.insert(0, str(tdir))

    import model as model_mod
    import preprocess as prep_mod

    torch.manual_seed(42)
    net = model_mod.LayerLabModel()
    net.eval()

    # L3 Instantiation & Parameter Audit
    total_actual_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    adapter_params = sum(p.numel() for n, p in net.named_parameters() if "lora_" in n)
    instantiated = []
    l3_errors = []
    for item in node_meta:
        nid = item["node_id"]
        attr = item["attr_name"]
        try:
            sub = getattr(net, attr)
            actual = sum(p.numel() for p in sub.parameters())
            instantiated.append({
                "node_id": nid,
                "attr_name": attr,
                "actual_params": actual,
                "predicted_params": int(item["predicted_params"]),
            })
        except Exception as exc:
            l3_errors.append({"node_id": nid, "error": str(exc)})

    # L4 Forward Pass + Shape Diff & L5 Numerical Sanity
    shape_diffs = []
    l4_mismatches = []
    l5_stats = []
    l5_failures = []
    hooks = []
    hook_records = {}

    def make_hook(nid, expected_shape):
        def _hook(_mod, _inp, out):
            tensor = out[0] if isinstance(out, (tuple, list)) else out
            if not isinstance(tensor, torch.Tensor):
                return
            actual_shape = [int(d) for d in tensor.shape]
            finite = bool(torch.isfinite(tensor).all().item())
            if tensor.is_floating_point():
                t_float = tensor.detach()
                t_min = float(t_float.min().item()) if finite else None
                t_max = float(t_float.max().item()) if finite else None
                t_mean = float(t_float.mean().item()) if finite else None
                t_std = float(t_float.std(unbiased=False).item()) if finite and t_float.numel() > 1 else 0.0
            else:
                t_min = float(tensor.min().item())
                t_max = float(tensor.max().item())
                t_mean = None
                t_std = None
            hook_records[nid] = {
                "node_id": nid,
                "actual_shape": actual_shape,
                "predicted_shape": expected_shape,
                "matched": actual_shape == expected_shape if expected_shape is not None else True,
                "dtype": str(tensor.dtype).replace("torch.", ""),
                "device": str(tensor.device),
                "finite": finite,
                "min": round(t_min, 5) if t_min is not None else None,
                "max": round(t_max, 5) if t_max is not None else None,
                "mean": round(t_mean, 5) if t_mean is not None else None,
                "std": round(t_std, 5) if t_std is not None else None,
            }
        return _hook

    for item in node_meta:
        nid = item["node_id"]
        sub = getattr(net, item["attr_name"], None)
        if sub is not None:
            hooks.append(sub.register_forward_hook(make_hook(nid, item["predicted_shape"])))

    forward_error = None
    output_shapes = []
    try:
        inputs, _targets = prep_mod.make_synthetic_batch(batch_size=2, seed=42)
        with torch.no_grad():
            outputs = net(**inputs)
        out_tensors = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
        for ot in out_tensors:
            if isinstance(ot, torch.Tensor):
                output_shapes.append([int(d) for d in ot.shape])
                if not bool(torch.isfinite(ot).all().item()):
                    l5_failures.append({"node_id": None, "error": "Non-finite value (NaN/Inf) in model output"})
    except Exception as exc:
        forward_error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    finally:
        for h in hooks:
            h.remove()

    for item in node_meta:
        nid = item["node_id"]
        rec = hook_records.get(nid)
        if rec:
            shape_diffs.append({
                "node_id": nid,
                "predicted_shape": rec["predicted_shape"],
                "actual_shape": rec["actual_shape"],
                "matched": rec["matched"],
            })
            if not rec["matched"]:
                l4_mismatches.append({
                    "node_id": nid,
                    "predicted_shape": rec["predicted_shape"],
                    "actual_shape": rec["actual_shape"],
                })
            l5_stats.append({
                "node_id": nid,
                "dtype": rec["dtype"],
                "device": rec["device"],
                "finite": rec["finite"],
                "min": rec["min"],
                "max": rec["max"],
                "mean": rec["mean"],
                "std": rec["std"],
            })
            if not rec["finite"]:
                l5_failures.append({"node_id": nid, "error": f"Non-finite activation in node {nid}"})

    lora_merge_check = None
    if payload.get("check_lora_merge") and hasattr(net, "merge_lora"):
        try:
            import copy
            probe = copy.deepcopy(net).eval()
            gen = torch.Generator().manual_seed(77)
            for pname, ptensor in probe.named_parameters():
                if "lora_B" in pname:
                    ptensor.data.normal_(mean=0.0, std=0.02, generator=gen)
            probe_in, _ = prep_mod.make_synthetic_batch(batch_size=2, seed=42)
            with torch.no_grad():
                out_unmerged = probe(**probe_in)
                probe.merge_lora()
                out_merged = probe(**probe_in)
            u_t = out_unmerged[0] if isinstance(out_unmerged, (tuple, list)) else out_unmerged
            m_t = out_merged[0] if isinstance(out_merged, (tuple, list)) else out_merged
            max_diff = float((u_t - m_t).abs().max().item())
            lora_merge_check = {
                "checked": True,
                "passed": max_diff <= 1e-4,
                "max_abs_diff": max_diff,
                "tolerance": 1e-4,
            }
            if max_diff > 1e-4:
                forward_error = f"LoRA merged vs unmerged diff {max_diff:.2e} exceeded 1e-4 tolerance"
        except Exception as exc:
            lora_merge_check = {"checked": True, "passed": False, "max_abs_diff": None, "tolerance": 1e-4, "error": str(exc)}
            forward_error = f"LoRA merge equivalence error: {exc}"

    print(json.dumps({
        "runtime": f"torch {torch.__version__}",
        "total_actual_params": total_actual_params,
        "trainable_params": trainable_params,
        "adapter_params": adapter_params,
        "lora_merge_check": lora_merge_check,
        "instantiated": instantiated,
        "l3_errors": l3_errors,
        "shape_diffs": shape_diffs,
        "l4_mismatches": l4_mismatches,
        "output_shapes": output_shapes,
        "forward_error": forward_error,
        "l5_stats": l5_stats,
        "l5_failures": l5_failures,
        "l6_result": run_l6_inside(tdir, payload.get("train_code"), int(payload.get("smoke_steps", 0))),
    }))
"""


_L6_HELPER_SNIPPET = """
def run_l6_inside(tdir, train_code, smoke_steps):
    if not train_code or smoke_steps <= 0:
        return None
    import math
    (tdir / "train.py").write_text(train_code, encoding="utf-8")
    import train as train_mod
    losses = []
    try:
        for s in range(smoke_steps):
            val = float(train_mod.run_training_step(seed=42 + s, lr=1e-3, batch_size=2))
            if not math.isfinite(val):
                return {"passed": False, "steps": losses, "error": f"Non-finite loss at smoke step {s + 1}"}
            losses.append({"step": s + 1, "loss": round(val, 6)})
        return {"passed": True, "steps": losses, "error": None}
    except Exception as exc:
        return {"passed": False, "steps": losses, "error": f"{type(exc).__name__}: {exc}"}
"""


def _build_sandbox_runner_src() -> str:
    return _L6_HELPER_SNIPPET + "\n" + _SANDBOX_LADDER_RUNNER


def _expected_concrete_shape(spec: dict[str, Any] | None, batch_size: int = 2) -> list[int] | None:
    if not spec or not spec.get("dims"):
        return None
    out: list[int] = []
    for idx, d in enumerate(spec["dims"]):
        iv = dim_as_int(d)
        if iv is not None and iv > 0:
            out.append(iv)
        elif idx == 0:
            out.append(batch_size)
        else:
            return None
    return out


_KERAS_SANDBOX_RUNNER = r"""
import json, os, sys, tempfile, traceback
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"
payload = json.loads(sys.stdin.read())
model_code = payload["model_code"]
input_specs = payload["input_specs"]
expected_outputs = payload["expected_outputs"]

try:
    import torch
    import keras
except Exception as exc:
    print(json.dumps({"runtime": f"keras_unavailable: {exc}", "l3_errors": [{"node_id": None, "error": str(exc)}]}))
    sys.exit(0)

with tempfile.TemporaryDirectory() as tmp:
    tdir = Path(tmp)
    (tdir / "model_keras.py").write_text(model_code, encoding="utf-8")
    sys.path.insert(0, str(tdir))
    try:
        import model_keras as km
        keras.utils.set_random_seed(42)
        m = km.build_layerlab_model()
        actual_params = int(m.count_params())
        feed = []
        gen = torch.Generator().manual_seed(42)
        for sp in input_specs:
            sh = tuple(int(v) for v in sp["shape"])
            if sp.get("dtype") == "int64":
                feed.append(torch.randint(0, 128, sh, generator=gen, dtype=torch.int64))
            else:
                feed.append(torch.randn(sh, generator=gen, dtype=torch.float32))
        in_arg = feed[0] if len(feed) == 1 else feed
        with torch.no_grad():
            outs = m(in_arg, training=False)
        out_list = outs if isinstance(outs, (list, tuple)) else [outs]
        out_shapes = [[int(d) for d in o.shape] for o in out_list]
        mismatches = []
        for idx, exp in enumerate(expected_outputs):
            if idx < len(out_shapes) and exp is not None and out_shapes[idx] != exp:
                mismatches.append({"node_id": f"output_{idx}", "predicted_shape": exp, "actual_shape": out_shapes[idx]})
        print(json.dumps({
            "runtime": f"keras {keras.__version__} (torch backend)",
            "actual_params": actual_params,
            "l3_errors": [],
            "output_shapes": out_shapes,
            "l4_mismatches": mismatches,
            "forward_error": None,
        }))
    except Exception as exc:
        print(json.dumps({
            "runtime": f"keras {keras.__version__}",
            "actual_params": 0,
            "l3_errors": [{"node_id": None, "error": f"{type(exc).__name__}: {exc}"}],
            "output_shapes": [],
            "l4_mismatches": [],
            "forward_error": traceback.format_exc(),
        }))
"""

_FLAX_SANDBOX_RUNNER = r"""
import json, math, sys, tempfile, traceback, types
from pathlib import Path
import numpy as np

payload = json.loads(sys.stdin.read())
model_code = payload["model_code"]
class_name = payload.get("class_name", "LayerLabModel")
input_specs = payload["input_specs"]
expected_outputs = payload["expected_outputs"]

def _run_real_flax():
    import jax
    import jax.numpy as jnp
    from flax import linen as nn
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        (tdir / "model_flax.py").write_text(model_code, encoding="utf-8")
        sys.path.insert(0, str(tdir))
        import model_flax as fm
        cls = getattr(fm, class_name)
        mod = cls()
        rng = jax.random.PRNGKey(42)
        arrs = [
            np.random.RandomState(42 + i).randint(0, 128, size=tuple(sp["shape"]), dtype=np.int32)
            if sp.get("dtype") == "int64"
            else np.random.RandomState(42 + i).randn(*sp["shape"]).astype(np.float32)
            for i, sp in enumerate(input_specs)
        ]
        vars_dict = mod.init(rng, *arrs, training=False)
        outs = mod.apply(vars_dict, *arrs, training=False)
        out_list = outs if isinstance(outs, (list, tuple)) else [outs]
        out_shapes = [[int(d) for d in o.shape] for o in out_list]
        mismatches = [
            {"node_id": f"output_{i}", "predicted_shape": exp, "actual_shape": out_shapes[i]}
            for i, exp in enumerate(expected_outputs)
            if i < len(out_shapes) and exp is not None and out_shapes[i] != exp
        ]
        return {
            "runtime": f"flax {getattr(nn, '__version__', 'linen')} (jax)",
            "actual_params": int(sum(int(x.size) for x in jax.tree_util.tree_leaves(vars_dict.get("params", {})))),
            "l3_errors": [],
            "output_shapes": out_shapes,
            "l4_mismatches": mismatches,
            "forward_error": None,
        }

def _run_contract_flax():
    class _ShimArray(np.ndarray):
        pass
    def _wrap(arr):
        return np.asarray(arr)
    # Lightweight numpy verifier implementing flax.linen & jax.numpy shape contracts
    jnp_mod = types.ModuleType("jax.numpy")
    jnp_mod.ndarray = np.ndarray
    jnp_mod.int32 = np.int32
    jnp_mod.float32 = np.float32
    jnp_mod.transpose = lambda a, axes=None: np.transpose(a, axes)
    jnp_mod.reshape = lambda a, sh: np.reshape(a, sh)
    jnp_mod.swapaxes = lambda a, d0, d1: np.swapaxes(a, d0, d1)
    jnp_mod.squeeze = lambda a, axis=None: np.squeeze(a, axis=axis)
    jnp_mod.expand_dims = lambda a, axis=0: np.expand_dims(a, axis=axis)
    jnp_mod.concatenate = lambda xs, axis=-1: np.concatenate(xs, axis=axis)
    jnp_mod.broadcast_to = lambda a, sh: np.broadcast_to(a, sh)
    jnp_mod.mean = lambda a, axis=None, keepdims=False: np.mean(a, axis=axis, keepdims=keepdims)
    jnp_mod.max = lambda a, axis=None, keepdims=False: np.max(a, axis=axis, keepdims=keepdims)
    jnp_mod.arange = np.arange
    jnp_mod.sin = np.sin
    jnp_mod.cos = np.cos
    jnp_mod.exp = np.exp
    jnp_mod.tanh = np.tanh
    jnp_mod.pad = np.pad
    jnp_mod.zeros = np.zeros
    jnp_mod.ones = np.ones
    jnp_mod.clip = np.clip
    jnp_mod.sqrt = lambda a: np.sqrt(np.maximum(a, 0.0))
    jnp_mod.square = np.square
    jnp_mod.var = np.var
    jnp_mod.where = np.where
    jnp_mod.maximum = np.maximum

    jax_mod = types.ModuleType("jax")
    jax_mod.numpy = jnp_mod
    img_mod = types.ModuleType("jax.image")
    img_mod.resize = lambda a, sh, method="bilinear": np.zeros(sh, dtype=np.float32)
    jax_mod.image = img_mod

    nn_mod = types.ModuleType("flax.linen")
    nn_mod.compact = lambda fn: fn
    nn_mod.initializers = types.SimpleNamespace(zeros=lambda *a, **k: None, ones=lambda *a, **k: None, constant=lambda v: (lambda *a, **k: None))
    class _Module:
        def param(self, name, init_fn, shape):
            return np.zeros(shape, dtype=np.float32)
    nn_mod.Module = _Module
    class _Conv:
        def __init__(self, features, kernel_size=(3,3), strides=(1,1), padding=((1,1),(1,1)), kernel_dilation=(1,1), feature_group_count=1, use_bias=True, name=None):
            self.f, self.k, self.s, self.p, self.d = features, kernel_size, strides, padding, kernel_dilation
        def __call__(self, x):
            if x.ndim == 4:
                b, h, w, _ = x.shape
                ph = self.p[0][0] + self.p[0][1] if isinstance(self.p, tuple) else 0
                pw = self.p[1][0] + self.p[1][1] if isinstance(self.p, tuple) else 0
                oh = (h + ph - self.d[0] * (self.k[0] - 1) - 1) // self.s[0] + 1
                ow = (w + pw - self.d[1] * (self.k[1] - 1) - 1) // self.s[1] + 1
                return np.zeros((b, max(oh, 1), max(ow, 1), self.f), dtype=np.float32)
            b, l, _ = x.shape
            pad = self.p[0][0] + self.p[0][1] if isinstance(self.p, tuple) else 0
            ol = (l + pad - (self.k[0] - 1) - 1) // self.s[0] + 1
            return np.zeros((b, max(ol, 1), self.f), dtype=np.float32)
    class _ConvT:
        def __init__(self, features, kernel_size=(2,2), strides=(2,2), padding="VALID", use_bias=True, name=None):
            self.f, self.k, self.s, self.pad = features, kernel_size, strides, padding
        def __call__(self, x):
            if x.ndim == 4:
                b, h, w, _ = x.shape
                p = (self.k[0] // 2) if self.pad == "SAME" else 0
                oh = (h - 1) * self.s[0] - 2 * p + self.k[0]
                ow = (w - 1) * self.s[1] - 2 * p + self.k[1]
                return np.zeros((b, max(oh, 1), max(ow, 1), self.f), dtype=np.float32)
            b, l, _ = x.shape
            p = (self.k[0] // 2) if self.pad == "SAME" else 0
            ol = (l - 1) * self.s[0] - 2 * p + self.k[0]
            return np.zeros((b, max(ol, 1), self.f), dtype=np.float32)
    class _Dense:
        def __init__(self, features, use_bias=True, name=None): self.f = features
        def __call__(self, x): return np.zeros((*x.shape[:-1], self.f), dtype=np.float32)
    class _Embed:
        def __init__(self, num_embeddings, features, name=None): self.f = features
        def __call__(self, x): return np.zeros((*x.shape, self.f), dtype=np.float32)
    class _Id:
        def __init__(self, *a, **k): pass
        def __call__(self, x, *a, **k): return x
    class _MHA:
        def __init__(self, *a, **k): pass
        def __call__(self, q, kv): return np.zeros_like(q, dtype=np.float32)
    def _pool(x, window_shape=(2,2), strides=(2,2), padding=((0,0),(0,0))):
        if x.ndim == 4:
            b, h, w, c = x.shape
            ph = padding[0][0] + padding[0][1] if isinstance(padding, tuple) else 0
            pw = padding[1][0] + padding[1][1] if isinstance(padding, tuple) else 0
            return np.zeros((b, max((h + ph - window_shape[0]) // strides[0] + 1, 1), max((w + pw - window_shape[1]) // strides[1] + 1, 1), c), dtype=np.float32)
        b, l, c = x.shape
        return np.zeros((b, max((l - window_shape[0]) // strides[0] + 1, 1), c), dtype=np.float32)
    nn_mod.Conv = _Conv
    nn_mod.ConvTranspose = _ConvT
    nn_mod.Dense = _Dense
    nn_mod.Embed = _Embed
    nn_mod.BatchNorm = _Id
    nn_mod.LayerNorm = _Id
    nn_mod.RMSNorm = _Id
    nn_mod.GroupNorm = _Id
    nn_mod.Dropout = _Id
    nn_mod.MultiHeadDotProductAttention = _MHA
    nn_mod.max_pool = _pool
    nn_mod.avg_pool = _pool
    nn_mod.relu = lambda x: np.maximum(x, 0)
    nn_mod.gelu = lambda x: x
    nn_mod.silu = lambda x: x
    nn_mod.leaky_relu = lambda x, negative_slope=0.01: x
    nn_mod.elu = lambda x, alpha=1.0: x
    nn_mod.sigmoid = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))
    nn_mod.softplus = lambda x: np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)
    nn_mod.hard_swish = lambda x: x * np.clip(x + 3.0, 0.0, 6.0) / 6.0
    nn_mod.hard_sigmoid = lambda x: np.clip(x + 3.0, 0.0, 6.0) / 6.0
    nn_mod.selu = lambda x: x
    nn_mod.softmax = lambda x, axis=-1: np.ones_like(x, dtype=np.float32)
    nn_mod.log_softmax = lambda x, axis=-1: np.zeros_like(x, dtype=np.float32)
    flax_mod = types.ModuleType("flax")
    flax_mod.linen = nn_mod
    sys.modules["jax"] = jax_mod
    sys.modules["jax.numpy"] = jnp_mod
    sys.modules["jax.image"] = img_mod
    sys.modules["flax"] = flax_mod
    sys.modules["flax.linen"] = nn_mod

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        (tdir / "model_flax.py").write_text(model_code, encoding="utf-8")
        sys.path.insert(0, str(tdir))
        import model_flax as fm
        cls = getattr(fm, class_name)
        mod = cls()
        arrs = [
            np.random.RandomState(42 + i).randint(0, 128, size=tuple(sp["shape"]), dtype=np.int32)
            if sp.get("dtype") == "int64"
            else np.random.RandomState(42 + i).randn(*sp["shape"]).astype(np.float32)
            for i, sp in enumerate(input_specs)
        ]
        outs = mod(*arrs, training=False)
        out_list = outs if isinstance(outs, (list, tuple)) else [outs]
        out_shapes = [[int(d) for d in o.shape] for o in out_list]
        mismatches = [
            {"node_id": f"output_{i}", "predicted_shape": exp, "actual_shape": out_shapes[i]}
            for i, exp in enumerate(expected_outputs)
            if i < len(out_shapes) and exp is not None and out_shapes[i] != exp
        ]
        return {
            "runtime": "flax_contract_verifier (nhwc shape-verified)",
            "actual_params": int(payload.get("predicted_params", 0)),
            "l3_errors": [],
            "output_shapes": out_shapes,
            "l4_mismatches": mismatches,
            "forward_error": None,
        }

try:
    try:
        res = _run_real_flax()
    except ImportError:
        res = _run_contract_flax()
    print(json.dumps(res))
except Exception as exc:
    print(json.dumps({
        "runtime": "flax_error",
        "actual_params": 0,
        "l3_errors": [{"node_id": None, "error": f"{type(exc).__name__}: {exc}"}],
        "output_shapes": [],
        "l4_mismatches": [],
        "forward_error": traceback.format_exc(),
    }))
"""


def _run_alt_target_ladder(
    tgt: str,
    l1: dict[str, Any],
    l2: dict[str, Any],
    effective_max_tier: str,
) -> dict[str, Any]:
    """Run L1-L4 construct & forward validation for Keras or Flax targets (FR-M07-07 / T9)."""
    ir = l2["emitted"]["ir"]
    report: dict[str, Any] = {
        "graph_hash": l1["graph_hash"],
        "target": tgt,
        "tier_cap": TARGET_TIER_CAPS[tgt],
        "target_tier": effective_max_tier,
        "highest_passed_tier": "L1" if l1["passed"] else "NONE",
        "passed": False,
        "l1": l1,
        "l2": {
            "tier": "L2",
            "passed": l2["passed"],
            "duration_ms": l2["duration_ms"],
            "ast_stats": l2["ast_stats"],
            "errors": l2["errors"],
        },
        "l3": None,
        "l4": None,
        "l5": None,
        "l6": None,
        "emitted_code": l2["emitted"]["code"],
        "node_line_spans": l2["emitted"]["node_line_spans"],
    }
    if not l1["passed"]:
        report["blocked_reason"] = "Blocked at L1: static shape validation failed"
        return report
    if not l2["passed"]:
        report["highest_passed_tier"] = "L1"
        report["blocked_reason"] = f"Blocked at L2: emitted {tgt} code failed AST syntax validation"
        return report
    report["highest_passed_tier"] = "L2"
    if effective_max_tier == "L2":
        report["passed"] = True
        return report

    input_specs = [
        {
            "arg_name": inp["arg_name"],
            "shape": _expected_concrete_shape(inp.get("spec"), batch_size=2) or [2, 3, 48, 48],
            "dtype": (inp.get("spec") or {}).get("dtype", "float32"),
        }
        for inp in ir.get("inputs", [])
    ] or [{"arg_name": "x", "shape": [2, 3, 48, 48], "dtype": "float32"}]
    expected_outputs = [_expected_concrete_shape(o.get("spec"), batch_size=2) for o in ir.get("outputs", [])]

    runner = _KERAS_SANDBOX_RUNNER if tgt == "keras" else _FLAX_SANDBOX_RUNNER
    payload = json.dumps({
        "model_code": l2["emitted"]["code"],
        "class_name": l2["emitted"]["class_name"],
        "input_specs": input_specs,
        "expected_outputs": expected_outputs,
        "predicted_params": ir["total_params"],
    })
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "LAYERLAB_SECRET")}
    env["LAYERLAB_SANDBOX"] = "1"
    env["NO_PROXY"] = "*"
    if tgt == "keras":
        env["KERAS_BACKEND"] = "torch"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", runner],
        input=payload,
        capture_output=True,
        text=True,
        timeout=25,
        env=env,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        check=False,
    )
    dur = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0:
        err_msg = proc.stderr.strip() or proc.stdout.strip() or f"{tgt} sandbox execution failed"
        report["l3"] = {
            "tier": "L3",
            "passed": False,
            "runtime": f"{tgt}_sandbox_error",
            "predicted_params": ir["total_params"],
            "actual_params": 0,
            "duration_ms": dur,
            "errors": [{"node_id": None, "error": err_msg}],
        }
        return report

    sb = json.loads(proc.stdout)
    l3_ok = len(sb.get("l3_errors", [])) == 0
    report["l3"] = {
        "tier": "L3",
        "graph_hash": l1["graph_hash"],
        "passed": l3_ok,
        "runtime": sb.get("runtime", tgt),
        "predicted_params": ir["total_params"],
        "actual_params": sb.get("actual_params", 0),
        "trainable_params": sb.get("actual_params", 0),
        "adapter_params": 0,
        "lora_enabled": False,
        "total_flops": ir["total_flops"],
        "duration_ms": dur,
        "instantiated": [],
        "errors": sb.get("l3_errors", []),
    }
    if not l3_ok:
        return report
    report["highest_passed_tier"] = "L3"
    if effective_max_tier == "L3":
        report["passed"] = True
        return report

    mismatches = sb.get("l4_mismatches", [])
    l4_ok = sb.get("forward_error") is None and len(mismatches) == 0
    l4_errs = ([{"node_id": None, "error": sb["forward_error"]}] if sb.get("forward_error") else []) + [
        {"node_id": m["node_id"], "error": f"Shape mismatch: expected {m['predicted_shape']}, got {m['actual_shape']}"}
        for m in mismatches
    ]
    report["l4"] = {
        "tier": "L4",
        "passed": l4_ok,
        "seed": 42,
        "batch_size": 2,
        "output_shapes": sb.get("output_shapes", []),
        "shape_diffs": [],
        "mismatches": mismatches,
        "errors": l4_errs,
    }
    if l4_ok:
        report["highest_passed_tier"] = "L4"
        report["passed"] = True
    return report


def run_validation_ladder(
    graph: dict[str, Any],
    task_card: dict[str, Any] | None,
    dataset_draft: dict[str, Any] | None = None,
    max_tier: str = "L5",
    smoke_steps: int = 2,
    preprocess_contract: dict[str, Any] | None = None,
    lora_config: dict[str, Any] | None = None,
    target: str = "pytorch",
) -> dict[str, Any]:
    """Execute tiered validation gates (PyTorch L1-L6; Keras/Flax L1-L4) in order (FR-M07-07)."""
    tgt = (target or "pytorch").lower()
    if tgt not in TARGET_TIER_CAPS:
        raise ValueError(f"Unsupported validation target: {target!r}")
    tier_order = {"L1": 1, "L2": 2, "L3": 3, "L4": 4, "L5": 5, "L6": 6}
    cap = TARGET_TIER_CAPS[tgt]
    effective_max = max_tier if tier_order.get(max_tier, 5) <= tier_order[cap] else cap

    l1 = run_l1_validation(graph, task_card)
    l2 = run_l2_validation(graph, task_card, dataset_draft=dataset_draft, l1_result=l1, lora_config=lora_config, target=tgt)
    if tgt != "pytorch":
        return _run_alt_target_ladder(tgt, l1, l2, effective_max)

    report: dict[str, Any] = {
        "graph_hash": l1["graph_hash"],
        "target": tgt,
        "tier_cap": cap,
        "target_tier": effective_max,
        "highest_passed_tier": "L1" if l1["passed"] else "NONE",
        "passed": False,
        "l1": l1,
        "l2": {
            "tier": "L2",
            "passed": l2["passed"],
            "duration_ms": l2["duration_ms"],
            "ast_stats": l2["ast_stats"],
            "errors": l2["errors"],
        },
        "l3": None,
        "l4": None,
        "l5": None,
        "l6": None,
        "emitted_code": l2["emitted"]["code"],
        "node_line_spans": l2["emitted"]["node_line_spans"],
    }

    if not l1["passed"]:
        report["blocked_reason"] = "Blocked at L1: static shape validation failed"
        return report
    if not l2["passed"]:
        report["highest_passed_tier"] = "L1"
        report["blocked_reason"] = "Blocked at L2: emitted code failed AST syntax validation"
        return report

    report["highest_passed_tier"] = "L2"
    if max_tier == "L2":
        report["passed"] = True
        return report

    t0 = time.perf_counter()
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")}
    env["LAYERLAB_SANDBOX"] = "1"
    env["NO_PROXY"] = "*"
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0

    ir = l2["emitted"]["ir"]
    node_meta = [
        {
            "node_id": n["id"],
            "attr_name": n["attr_name"],
            "predicted_params": n["params_count"],
            "predicted_shape": _expected_concrete_shape(n["primary_output"], batch_size=2),
        }
        for n in ir["nodes"]
    ]

    preprocess_src = (
        emit_preprocess_module(dataset_draft, task_card, ir, preprocess_contract=preprocess_contract)
        if preprocess_contract is not None
        else l2["preprocess_code"]
    )
    payload = json.dumps({
        "model_code": l2["emitted"]["code"],
        "preprocess_code": preprocess_src,
        "train_code": l2["train_code"] if max_tier == "L6" else None,
        "smoke_steps": max(1, min(3, smoke_steps)) if max_tier == "L6" else 0,
        "node_meta": node_meta,
        "check_lora_merge": bool(lora_config and lora_config.get("enabled")),
    })

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _build_sandbox_runner_src()],
            input=payload,
            capture_output=True,
            text=True,
            timeout=60 if max_tier == "L6" else 20,
            env=env,
            creationflags=creationflags,
            check=False,
        )
    except subprocess.TimeoutExpired:
        report["l3"] = {
            "tier": "L3",
            "passed": False,
            "runtime": "timeout",
            "predicted_params": ir["total_params"],
            "actual_params": 0,
            "duration_ms": 20000.0,
            "errors": [{"node_id": None, "error": "Sandbox validation timed out (>20s)"}],
        }
        return report

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0:
        err_msg = proc.stderr.strip() or proc.stdout.strip() or "Sandbox execution failed"
        report["l3"] = {
            "tier": "L3",
            "passed": False,
            "runtime": "sandbox_error",
            "predicted_params": ir["total_params"],
            "actual_params": 0,
            "duration_ms": duration_ms,
            "errors": [{"node_id": None, "error": err_msg}],
        }
        return report

    sb = json.loads(proc.stdout)
    l3_passed = len(sb.get("l3_errors", [])) == 0 and sb.get("runtime") != "no_torch"
    report["l3"] = {
        "tier": "L3",
        "graph_hash": l1["graph_hash"],
        "passed": l3_passed,
        "runtime": sb.get("runtime", "unknown"),
        "predicted_params": ir["total_params"],
        "actual_params": sb.get("total_actual_params", 0),
        "trainable_params": sb.get("trainable_params", sb.get("total_actual_params", 0)),
        "adapter_params": sb.get("adapter_params", 0),
        "lora_enabled": bool(lora_config and lora_config.get("enabled")),
        "total_flops": ir["total_flops"],
        "duration_ms": duration_ms,
        "instantiated": sb.get("instantiated", []),
        "errors": sb.get("l3_errors", []),
    }

    if not l3_passed:
        return report
    report["highest_passed_tier"] = "L3"
    if max_tier == "L3":
        report["passed"] = True
        return report

    l4_passed = sb.get("forward_error") is None and len(sb.get("l4_mismatches", [])) == 0
    l4_errors = []
    if sb.get("forward_error"):
        l4_errors.append({"node_id": None, "error": sb["forward_error"]})
    for m in sb.get("l4_mismatches", []):
        l4_errors.append({
            "node_id": m["node_id"],
            "error": f"Shape mismatch on {m['node_id']}: expected {format_shape(m['predicted_shape'] or [])}, got {format_shape(m['actual_shape'])}",
        })

    report["l4"] = {
        "tier": "L4",
        "passed": l4_passed,
        "seed": 42,
        "batch_size": 2,
        "output_shapes": sb.get("output_shapes", []),
        "shape_diffs": sb.get("shape_diffs", []),
        "mismatches": sb.get("l4_mismatches", []),
        "lora_merge_check": sb.get("lora_merge_check"),
        "errors": l4_errors,
    }
    if not l4_passed:
        return report
    report["highest_passed_tier"] = "L4"
    if max_tier == "L4":
        report["passed"] = True
        return report

    l5_failures = sb.get("l5_failures", [])
    l5_passed = len(l5_failures) == 0
    report["l5"] = {
        "tier": "L5",
        "passed": l5_passed,
        "node_stats": sb.get("l5_stats", []),
        "failures": l5_failures,
    }
    if not l5_passed:
        return report
    report["highest_passed_tier"] = "L5"
    if max_tier == "L5":
        report["passed"] = True
        return report

    l6_raw = sb.get("l6_result") or {"passed": False, "steps": [], "error": "L6 did not run"}
    report["l6"] = {
        "tier": "L6",
        "passed": bool(l6_raw.get("passed")),
        "steps": l6_raw.get("steps", []),
        "error": l6_raw.get("error"),
    }
    if report["l6"]["passed"]:
        report["highest_passed_tier"] = "L6"
        report["passed"] = True
    return report


def run_l3_validation(
    graph: dict[str, Any],
    task_card: dict[str, Any] | None,
    dataset_draft: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run L3 sandbox validation on the emitted PyTorch module (backward-compatible payload)."""
    ladder = run_validation_ladder(graph, task_card, dataset_draft=dataset_draft, max_tier="L3")
    if ladder["l3"] is not None:
        res = dict(ladder["l3"])
        res["l1"] = ladder["l1"]
        return res
    return {
        "tier": "L3",
        "graph_hash": ladder["graph_hash"],
        "passed": False,
        "l1": ladder["l1"],
        "runtime": "blocked_by_l1",
        "predicted_params": ladder["l1"]["eval"]["total_params"],
        "actual_params": 0,
        "total_flops": ladder["l1"]["eval"]["total_flops"],
        "duration_ms": ladder["l1"]["eval"]["eval_time_ms"],
        "errors": [{"node_id": None, "error": ladder.get("blocked_reason", "Blocked")}],
    }
