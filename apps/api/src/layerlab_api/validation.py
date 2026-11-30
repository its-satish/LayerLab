from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Any

from .codegen import emit_preprocess_module, emit_pytorch_module, emit_train_module
from .engine import IncrementalShapeEngine
from .engine.dim import dim_as_int, format_shape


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
) -> dict[str, Any]:
    """L2 AST syntax validation without code execution (FR-M07-02)."""
    l1 = l1_result or run_l1_validation(graph, task_card)
    t0 = time.perf_counter()
    emitted = emit_pytorch_module(graph, task_card, eval_res=l1["eval"], lora_config=lora_config)
    preprocess_code = emit_preprocess_module(dataset_draft, task_card, emitted["ir"])
    train_code = emit_train_module(task_card, emitted["ir"])

    files = {
        "model.py": emitted["code"],
        "preprocess.py": preprocess_code,
        "train.py": train_code,
    }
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


def run_validation_ladder(
    graph: dict[str, Any],
    task_card: dict[str, Any] | None,
    dataset_draft: dict[str, Any] | None = None,
    max_tier: str = "L5",
    smoke_steps: int = 2,
    preprocess_contract: dict[str, Any] | None = None,
    lora_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute tiered validation gates L1 -> L2 -> L3 -> L4 -> L5 (-> optional L6 smoke train) in order."""
    l1 = run_l1_validation(graph, task_card)
    l2 = run_l2_validation(graph, task_card, dataset_draft=dataset_draft, l1_result=l1, lora_config=lora_config)

    report: dict[str, Any] = {
        "graph_hash": l1["graph_hash"],
        "target_tier": max_tier,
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
