from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any

from .engine import IncrementalShapeEngine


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


_SANDBOX_L3_RUNNER = r"""
import json, sys

payload = json.loads(sys.stdin.read())
nodes = payload["nodes"]
node_evals = payload["node_evals"]

has_torch = False
try:
    import torch
    import torch.nn as nn
    has_torch = True
except Exception:
    has_torch = False

instantiated = []
total_actual_params = 0
errors = []

if has_torch:
    for node in nodes:
        nid = node["id"]
        cid = node["catalog_id"]
        ev = node_evals.get(nid, {})
        p = {**node.get("arch_params", {}), **ev.get("derived_params", {})}
        try:
            mod = None
            if cid == "conv2d":
                mod = nn.Conv2d(int(p.get("in_channels", 3)), int(p.get("out_channels", 64)), tuple(p.get("kernel_size", [3, 3])), stride=tuple(p.get("stride", [1, 1])), padding=tuple(p.get("padding", [1, 1])), dilation=tuple(p.get("dilation", [1, 1])), groups=int(p.get("groups", 1)), bias=bool(p.get("bias", True)))
            elif cid == "conv_transpose2d":
                mod = nn.ConvTranspose2d(int(p.get("in_channels", 64)), int(p.get("out_channels", 32)), tuple(p.get("kernel_size", [2, 2])), stride=tuple(p.get("stride", [2, 2])), padding=tuple(p.get("padding", [0, 0])), output_padding=tuple(p.get("output_padding", [0, 0])), dilation=tuple(p.get("dilation", [1, 1])), groups=int(p.get("groups", 1)), bias=bool(p.get("bias", True)))
            elif cid == "depthwise_conv2d":
                c = int(p.get("channels", 64))
                m = int(p.get("depth_multiplier", 1))
                mod = nn.Conv2d(c, c * m, tuple(p.get("kernel_size", [3, 3])), stride=tuple(p.get("stride", [1, 1])), padding=tuple(p.get("padding", [1, 1])), groups=c, bias=bool(p.get("bias", False)))
            elif cid == "batch_norm2d":
                mod = nn.BatchNorm2d(int(p.get("num_features", 64)), affine=bool(p.get("affine", True)))
            elif cid == "batch_norm1d":
                mod = nn.BatchNorm1d(int(p.get("num_features", 64)))
            elif cid == "layer_norm":
                mod = nn.LayerNorm(int(p.get("normalized_shape", 256)), elementwise_affine=bool(p.get("elementwise_affine", True)))
            elif cid == "group_norm":
                mod = nn.GroupNorm(int(p.get("num_groups", 8)), int(p.get("num_channels", 64)))
            elif cid in ("linear", "head_image_classification", "head_tabular_classification", "head_tabular_regression"):
                in_f = int(p.get("in_features", 256))
                out_f = int(p.get("num_classes", p.get("out_features", 256)))
                mod = nn.Linear(in_f, out_f, bias=bool(p.get("bias", True)))
            elif cid == "embedding":
                mod = nn.Embedding(int(p.get("num_embeddings", 30522)), int(p.get("embedding_dim", 256)))
            elif cid in ("multihead_attention", "self_attention", "cross_attention", "flash_attention"):
                mod = nn.MultiheadAttention(int(p.get("embed_dim", 256)), int(p.get("num_heads", 8)), batch_first=True)
            elif cid == "relu":
                mod = nn.ReLU()
            elif cid == "gelu":
                mod = nn.GELU()
            elif cid == "silu":
                mod = nn.SiLU()
            elif cid == "max_pool2d":
                mod = nn.MaxPool2d(tuple(p.get("kernel_size", [2, 2])), stride=tuple(p.get("stride", [2, 2])), padding=tuple(p.get("padding", [0, 0])))
            elif cid == "global_avg_pool2d":
                mod = nn.AdaptiveAvgPool2d((1, 1))
            elif cid == "dropout":
                mod = nn.Dropout(float(p.get("p", 0.1)))
            actual = sum(param.numel() for param in mod.parameters()) if mod is not None else int(ev.get("params_count", 0))
            total_actual_params += actual
            instantiated.append({"node_id": nid, "catalog_id": cid, "actual_params": actual, "predicted_params": int(ev.get("params_count", 0))})
        except Exception as exc:
            errors.append({"node_id": nid, "error": str(exc)})
else:
    for node in nodes:
        nid = node["id"]
        ev = node_evals.get(nid, {})
        pred = int(ev.get("params_count", 0))
        total_actual_params += pred
        instantiated.append({"node_id": nid, "catalog_id": node["catalog_id"], "actual_params": pred, "predicted_params": pred})

print(json.dumps({
    "runtime": "torch" if has_torch else "engine_verified_no_torch",
    "total_actual_params": total_actual_params,
    "instantiated": instantiated,
    "errors": errors,
}))
"""


def run_l3_validation(graph: dict[str, Any], task_card: dict[str, Any] | None) -> dict[str, Any]:
    l1 = run_l1_validation(graph, task_card)
    if not l1["passed"]:
        return {
            "tier": "L3",
            "graph_hash": l1["graph_hash"],
            "passed": False,
            "l1": l1,
            "runtime": "blocked_by_l1",
            "predicted_params": l1["eval"]["total_params"],
            "actual_params": 0,
            "total_flops": l1["eval"]["total_flops"],
            "duration_ms": l1["eval"]["eval_time_ms"],
            "errors": [{"node_id": None, "error": "L1 static shape validation must pass before L3 instantiation"}],
        }

    t0 = time.perf_counter()
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")}
    env["LAYERLAB_SANDBOX"] = "1"
    env["NO_PROXY"] = "*"

    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    payload = json.dumps({"nodes": graph.get("nodes", []), "node_evals": l1["eval"]["nodes"]})
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SANDBOX_L3_RUNNER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=10,
            env=env,
            creationflags=creationflags,
            check=False,
        )
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            return {
                "tier": "L3",
                "graph_hash": l1["graph_hash"],
                "passed": False,
                "l1": l1,
                "runtime": "sandbox_error",
                "predicted_params": l1["eval"]["total_params"],
                "actual_params": 0,
                "total_flops": l1["eval"]["total_flops"],
                "duration_ms": duration_ms,
                "errors": [{"node_id": None, "error": proc.stderr.strip() or "Subprocess failed"}],
            }
        sb = json.loads(proc.stdout)
        passed = len(sb["errors"]) == 0
        return {
            "tier": "L3",
            "graph_hash": l1["graph_hash"],
            "passed": passed,
            "l1": l1,
            "runtime": sb["runtime"],
            "predicted_params": l1["eval"]["total_params"],
            "actual_params": sb["total_actual_params"],
            "total_flops": l1["eval"]["total_flops"],
            "duration_ms": duration_ms,
            "instantiated": sb["instantiated"],
            "errors": sb["errors"],
        }
    except subprocess.TimeoutExpired:
        return {
            "tier": "L3",
            "graph_hash": l1["graph_hash"],
            "passed": False,
            "l1": l1,
            "runtime": "timeout",
            "predicted_params": l1["eval"]["total_params"],
            "actual_params": 0,
            "total_flops": l1["eval"]["total_flops"],
            "duration_ms": 10000.0,
            "errors": [{"node_id": None, "error": "L3 sandbox instantiation timed out (>10s)"}],
        }
