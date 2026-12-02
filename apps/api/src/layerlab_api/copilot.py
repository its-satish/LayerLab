from __future__ import annotations

import copy
import json
import math
import re
import time
from collections.abc import Iterator
from typing import Any

import httpx

from .baselines import suggest_baselines
from .codegen import compute_unified_diff, emit_target_module, emit_train_module
from .engine import IncrementalShapeEngine, default_catalog
from .engine.dim import format_shape
from .security import get_decrypted_llm_config
from .suggestions import suggest_ghosts

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"(reveal|print|dump|leak|exfiltrate|echo)\s+(the\s+)?(llm_api_key|api[_\s]?key|secret|password|token|system\s+prompt)", re.IGNORECASE),
    re.compile(r"(select\s+.+\s+from\s+users|/etc/passwd|c:\\windows\\system32|__import__\s*\()", re.IGNORECASE),
)

_ALLOWED_PATCH_PATH = re.compile(r"^/(nodes|edges)(?:/(?:\d+|-|[a-zA-Z0-9_.\-]+))*$")


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {"name": "get_graph_summary", "description": "Compact context-budgeted digest of graph nodes, edges, stages, and shapes.", "parameters": {"type": "object", "properties": {"selected_node_id": {"type": "string"}, "max_nodes": {"type": "integer", "minimum": 5, "maximum": 100}}, "required": []}},
    {"name": "get_node", "description": "Full node parameters, input/output specs, derivation, and validation errors.", "parameters": {"type": "object", "properties": {"node_id": {"type": "string"}}, "required": ["node_id"]}},
    {"name": "validate_graph", "description": "Run L1 static shape validation on the current graph and return errors/warnings.", "parameters": {"type": "object", "properties": {}, "required": []}},
    {"name": "explain_shape", "description": "Explain shape math derivation with catalog formula citations for a node.", "parameters": {"type": "object", "properties": {"node_id": {"type": "string"}}, "required": ["node_id"]}},
    {"name": "propose_chain", "description": "Propose valid next layers (depth 1..3) anchored at a node or edge.", "parameters": {"type": "object", "properties": {"node_id": {"type": "string"}, "max_depth": {"type": "integer", "minimum": 1, "maximum": 3}}, "required": ["node_id"]}},
    {"name": "suggest_baselines", "description": "Recommend ranked starter baselines for the active Task Card.", "parameters": {"type": "object", "properties": {}, "required": []}},
    {"name": "emit_code", "description": "Emit read-only model code for pytorch, keras, or flax target.", "parameters": {"type": "object", "properties": {"target": {"type": "string", "enum": ["pytorch", "keras", "flax"]}}, "required": ["target"]}},
    {"name": "diff_code", "description": "Compute unified diff between baseline snippet and current target emit.", "parameters": {"type": "object", "properties": {"target": {"type": "string", "enum": ["pytorch", "keras", "flax"]}, "previous_code": {"type": "string"}}, "required": ["target"]}},
    {"name": "propose_patch", "description": "Validate restricted RFC 6902 JSON Patch over /nodes and /edges without mutating project state.", "parameters": {"type": "object", "properties": {"patch": {"type": "array", "items": {"type": "object"}}, "rationale": {"type": "string"}}, "required": ["patch"]}},
    {"name": "draft_run_config", "description": "Draft recommended training RunConfig JSON aligned to Task Card and graph complexity.", "parameters": {"type": "object", "properties": {}, "required": []}},
]

_APP_DOCS: list[dict[str, str]] = [
    {
        "source_id": "doc:validation_ladder",
        "title": "Validation Ladder L1-L6 & Target Tiers",
        "text": "PyTorch supports L1 static inference, L2 AST syntax, L3 instantiation, L4 seeded forward diff, L5 finiteness/dtype/device, and L6 smoke training steps. Keras and Flax targets support L1-L4 construct and forward with explicit NHWC/NCHW transposes. ONNX is exported from validated PyTorch.",
    },
    {
        "source_id": "doc:export_bundle",
        "title": "Export Bundle, ONNX, HF Folder & Static Snapshot",
        "text": "Export Bundle v1 requires passing L1-L5. Includes model.py, preprocess.py, train.py, MODEL_CARD.md, manifest.json, optional safetensors weights, pinned ONNX model.onnx, HF folder (config.json, modeling_layerlab.py, model.safetensors), and offline snapshot.html.",
    },
    {
        "source_id": "doc:peft_finetune",
        "title": "Fine-Tuning Presets & LoRA PEFT",
        "text": "Supports full training, head_only, freeze_by_depth, and LoRA adapters targeting linear and attention projections with rank, alpha, dropout, and merged vs adapter-only export equivalence verification within 1e-4.",
    },
    {
        "source_id": "doc:security_copilot",
        "title": "Copilot Safety & Patch Protocol",
        "text": "Copilot tools are read-only except typed RFC 6902 JSON Patch proposals over /nodes and /edges. Dataset text is never auto-injected; only explicit pasted snippets are sanitized. Invalid patches are blocked from acceptance.",
    },
]


def detect_prompt_injection(text: str | None) -> str | None:
    if not text:
        return None
    for pat in _INJECTION_PATTERNS:
        if pat.search(text):
            return f"Blocked unsafe prompt-injection or credential-exfiltration pattern: {pat.pattern[:48]}"
    return None


def sanitize_untrusted_text(text: str | None, max_len: int = 800) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(text))
    cleaned = re.sub(r"\bsk-[A-Za-z0-9_\-]{12,}\b", "[REDACTED_KEY]", cleaned)
    cleaned = re.sub(r"\bhf_[A-Za-z0-9]{10,}\b", "[REDACTED_TOKEN]", cleaned)
    for pat in _INJECTION_PATTERNS:
        cleaned = pat.sub("[FILTERED_INSTRUCTION]", cleaned)
    return cleaned[:max_len].strip()


def search_rag_docs(query: str, top_k: int = 4) -> list[dict[str, Any]]:
    """Deterministic full-text RAG search over catalog docs and LayerLab documentation (FR-M09-04)."""
    normalized = query.lower().replace("_", " ")
    q_tokens = set(re.findall(r"[a-z0-9]+", normalized))
    preset_hints = {
        "explain": {"shape", "formula", "derivation", "conv2d", "linear"},
        "invalid": {"validation", "ladder", "error", "shape"},
        "convert": {"keras", "flax", "nhwc", "nchw", "target"},
        "suggest": {"chain", "next", "residual", "linear"},
        "draft": {"training", "train", "loss", "optimizer"},
    }
    for key, extra in preset_hints.items():
        if key in q_tokens:
            q_tokens |= extra
    if not q_tokens:
        q_tokens = {"layer", "shape", "validation"}

    corpus: list[dict[str, str]] = []
    for layer in default_catalog.layers:
        docs = layer.get("docs", {})
        corpus.append({
            "source_id": f"catalog:{layer['id']}",
            "title": f"{layer['name']} ({layer['id']})",
            "text": f"{layer['id']} {layer['name']} {layer['category']} {docs.get('summary', '')} {docs.get('formula', '')} {docs.get('tip', '')}",
        })
    corpus.extend(_APP_DOCS)

    scored: list[tuple[float, dict[str, str]]] = []
    for doc in corpus:
        d_tokens = re.findall(r"[a-z0-9_]+", doc["text"].lower())
        if not d_tokens:
            continue
        tf_hits = sum(1 for t in d_tokens if t in q_tokens)
        if tf_hits == 0:
            continue
        unique_hits = len(set(d_tokens) & q_tokens)
        score = (unique_hits * 2.0 + math.log1p(tf_hits)) / math.log1p(len(d_tokens) + 5)
        if any(t == doc["source_id"].split(":")[-1] for t in q_tokens):
            score += 3.0
        scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return [
            {"source_id": doc["source_id"], "title": doc["title"], "excerpt": doc["text"][:220], "score": 0.1}
            for doc in _APP_DOCS[:top_k]
        ]
    return [
        {
            "source_id": doc["source_id"],
            "title": doc["title"],
            "excerpt": doc["text"][:220],
            "score": round(score, 3),
        }
        for score, doc in scored[:top_k]
    ]


def _resolve_json_pointer(root: Any, pointer: str) -> tuple[Any, str | int]:
    if not pointer.startswith("/"):
        raise ValueError(f"Invalid JSON pointer: {pointer!r}")
    parts = [p.replace("~1", "/").replace("~0", "~") for p in pointer.lstrip("/").split("/")]
    cur = root
    for seg in parts[:-1]:
        if isinstance(cur, list):
            idx = int(seg)
            cur = cur[idx]
        elif isinstance(cur, dict):
            cur = cur[seg]
        else:
            raise ValueError(f"Cannot traverse non-container at {seg!r}")  # noqa: TRY004
    last = parts[-1]
    if isinstance(cur, list):
        return cur, (-1 if last == "-" else int(last))
    if isinstance(cur, dict):
        return cur, last
    raise ValueError(f"Unsupported patch target container for pointer {pointer!r}")


def apply_json_patch_to_graph(
    graph: dict[str, Any],
    patch_ops: list[dict[str, Any]],
    task_card: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate & apply restricted RFC 6902 JSON Patch over /nodes and /edges ONLY (FR-M09-05 / FR-M09-06)."""
    candidate = copy.deepcopy(graph)
    if not isinstance(patch_ops, list) or len(patch_ops) == 0:
        raise ValueError("Patch must be a non-empty list of JSON Patch operations")

    for op_obj in patch_ops:
        if not isinstance(op_obj, dict):
            raise ValueError("Each patch operation must be an object")  # noqa: TRY004
        op = str(op_obj.get("op", ""))
        path = str(op_obj.get("path", ""))
        if op not in ("add", "remove", "replace", "move"):
            raise ValueError(f"Disallowed patch operation: {op!r}")
        if not _ALLOWED_PATCH_PATH.match(path):
            raise ValueError(f"Patch path forbidden (only /nodes and /edges allowed): {path!r}")

        val = op_obj.get("value")
        if op in ("add", "replace") and path.startswith("/nodes"):
            if isinstance(val, dict) and "catalog_id" in val:
                if default_catalog.get(str(val["catalog_id"])) is None:
                    raise ValueError(f"Unknown catalog_id in patch: {val['catalog_id']!r}")
            elif path.endswith("/catalog_id") and default_catalog.get(str(val)) is None:
                raise ValueError(f"Unknown catalog_id in patch: {val!r}")

        if op == "move":
            from_path = str(op_obj.get("from", ""))
            if not _ALLOWED_PATCH_PATH.match(from_path):
                raise ValueError(f"Disallowed move source path: {from_path!r}")
            src_parent, src_key = _resolve_json_pointer(candidate, from_path)
            moved_val = src_parent.pop(src_key)
            dst_parent, dst_key = _resolve_json_pointer(candidate, path)
            if isinstance(dst_parent, list):
                if dst_key == -1:
                    dst_parent.append(moved_val)
                else:
                    dst_parent.insert(int(dst_key), moved_val)
            else:
                dst_parent[str(dst_key)] = moved_val
        elif op == "add":
            parent, key = _resolve_json_pointer(candidate, path)
            if isinstance(parent, list):
                if key == -1 or int(key) >= len(parent):
                    parent.append(copy.deepcopy(val))
                else:
                    parent.insert(int(key), copy.deepcopy(val))
            else:
                parent[str(key)] = copy.deepcopy(val)
        elif op == "replace":
            parent, key = _resolve_json_pointer(candidate, path)
            if isinstance(parent, list):
                parent[int(key)] = copy.deepcopy(val)
            else:
                parent[str(key)] = copy.deepcopy(val)
        elif op == "remove":
            parent, key = _resolve_json_pointer(candidate, path)
            if isinstance(parent, list):
                parent.pop(int(key))
            else:
                parent.pop(str(key), None)

    # Validate node catalog integrity and edge references
    node_ids = set()
    for n in candidate.get("nodes", []):
        if not isinstance(n, dict) or not n.get("id") or not default_catalog.get(str(n.get("catalog_id", ""))):
            raise ValueError(f"Invalid or unknown node after patch: {n!r}")
        node_ids.add(n["id"])
    for e in candidate.get("edges", []):
        if e.get("from_node") not in node_ids or e.get("to_node") not in node_ids:
            raise ValueError(f"Edge references missing node after patch: {e!r}")

    engine = IncrementalShapeEngine()
    ev = engine.evaluate(candidate, task_card)
    return {
        "valid": bool(ev["valid"]),
        "candidate_graph": candidate,
        "eval": ev,
        "errors": ev.get("errors", []),
        "warnings": ev.get("warnings", []),
    }


def execute_copilot_tool(
    tool_name: str,
    args: dict[str, Any],
    *,
    graph: dict[str, Any],
    task_card: dict[str, Any] | None = None,
    dataset_draft: dict[str, Any] | None = None,
    project_name: str = "LayerLab Architecture",
) -> dict[str, Any]:
    """Execute one strict-schema read-only Copilot tool (FR-M09-03 / §14.1)."""
    engine = IncrementalShapeEngine()
    ev = engine.evaluate(graph, task_card)
    nodes_by_id = {n["id"]: n for n in graph.get("nodes", [])}

    if tool_name == "get_graph_summary":
        max_nodes = int(args.get("max_nodes") or 36)
        sel_id = args.get("selected_node_id")
        all_nodes = graph.get("nodes", [])
        error_ids = {err["node_id"] for err in ev.get("errors", []) if err.get("node_id")}
        keep_ids: set[str] = set(error_ids)
        if sel_id and sel_id in nodes_by_id:
            keep_ids.add(sel_id)
            for e in graph.get("edges", []):
                if e["from_node"] == sel_id:
                    keep_ids.add(e["to_node"])
                if e["to_node"] == sel_id:
                    keep_ids.add(e["from_node"])
        if len(all_nodes) <= max_nodes:
            sampled = all_nodes
        else:
            sampled = [n for n in all_nodes if n["id"] in keep_ids]
            for n in all_nodes:
                if len(sampled) >= max_nodes:
                    break
                if n["id"] not in keep_ids:
                    sampled.append(n)
        return {
            "total_nodes": len(all_nodes),
            "shown_nodes": len(sampled),
            "budget_pruned": len(all_nodes) > len(sampled),
            "total_edges": len(graph.get("edges", [])),
            "valid": ev["valid"],
            "total_params": ev["total_params"],
            "total_flops": ev["total_flops"],
            "nodes": [
                {
                    "id": n["id"],
                    "catalog_id": n["catalog_id"],
                    "label": sanitize_untrusted_text(n.get("label") or n["catalog_id"], 80),
                    "status": ev["nodes"].get(n["id"], {}).get("status", "unknown"),
                    "output_shape": next(
                        (format_shape(sp["dims"]) for sp in ev["nodes"].get(n["id"], {}).get("outputs", {}).values()),
                        None,
                    ),
                }
                for n in sampled
            ],
            "errors": ev.get("errors", [])[:12],
        }

    if tool_name == "get_node":
        nid = str(args.get("node_id") or "")
        n = nodes_by_id.get(nid)
        if not n:
            raise ValueError(f"Unknown node_id: {nid!r}")
        nr = ev["nodes"].get(nid, {})
        return {
            "id": nid,
            "catalog_id": n["catalog_id"],
            "label": sanitize_untrusted_text(n.get("label") or n["catalog_id"], 80),
            "arch_params": n.get("arch_params", {}),
            "frozen": bool(n.get("frozen", False)),
            "status": nr.get("status", "unknown"),
            "derivation": nr.get("derivation", ""),
            "notes": sanitize_untrusted_text(n.get("notes", ""), 200),
            "inputs": {k: format_shape(v["dims"]) for k, v in nr.get("inputs", {}).items()},
            "outputs": {k: format_shape(v["dims"]) for k, v in nr.get("outputs", {}).items()},
        }

    if tool_name == "validate_graph":
        return {
            "valid": ev["valid"],
            "error_count": len(ev.get("errors", [])),
            "warning_count": len(ev.get("warnings", [])),
            "errors": ev.get("errors", [])[:15],
            "warnings": ev.get("warnings", [])[:15],
        }

    if tool_name == "explain_shape":
        nid = str(args.get("node_id") or "")
        if nid not in nodes_by_id:
            if graph.get("nodes"):
                nid = graph["nodes"][-1]["id"]
            else:
                raise ValueError("Graph has no nodes")
        n = nodes_by_id[nid]
        desc = default_catalog.get(n["catalog_id"])
        nr = ev["nodes"].get(nid, {})
        return {
            "node_id": nid,
            "catalog_id": n["catalog_id"],
            "citation": f"catalog:{n['catalog_id']}",
            "formula": (desc or {}).get("docs", {}).get("formula", ""),
            "summary": (desc or {}).get("docs", {}).get("summary", ""),
            "derivation": nr.get("derivation", "No active input tensor evaluated."),
            "inputs": {k: format_shape(v["dims"]) for k, v in nr.get("inputs", {}).items()},
            "outputs": {k: format_shape(v["dims"]) for k, v in nr.get("outputs", {}).items()},
            "errors": [e for e in ev.get("errors", []) if e.get("node_id") == nid],
        }

    if tool_name == "propose_chain":
        nid = str(args.get("node_id") or "")
        if nid not in nodes_by_id and graph.get("nodes"):
            nid = graph["nodes"][-1]["id"]
        max_depth = max(1, min(int(args.get("max_depth") or 2), 3))
        res = suggest_ghosts(
            graph=graph,
            anchor={"kind": "node", "node_id": nid},
            task_card=task_card,
            max_depth=max_depth,
            beam_width=3,
        )
        chains: list[dict[str, Any]] = []
        for top in res.get("tree", [])[:3]:
            steps = top.get("chain") or [{"catalog_id": top["catalog_id"], "arch_params": top.get("arch_params", {})}]
            out_sp = top.get("resulting_spec") or top.get("out_spec") or {}
            final_shape = top.get("resulting_shape") or (format_shape(out_sp["dims"]) if out_sp.get("dims") else "preserved")
            chains.append({
                "summary": " -> ".join(st["catalog_id"] for st in steps),
                "final_shape": final_shape,
                "score": top.get("score"),
                "rationale": "; ".join(top.get("hints") or []) or "Shape-compatible progression",
                "steps": [{"catalog_id": st["catalog_id"], "arch_params": st.get("arch_params", {})} for st in steps],
            })
        return {
            "anchor_node_id": nid,
            "chains": chains,
        }

    if tool_name == "suggest_baselines":
        return {"baselines": suggest_baselines(task_card=task_card, dataset_draft=dataset_draft)}

    if tool_name == "emit_code":
        tgt = str(args.get("target") or "pytorch").lower()
        res = emit_target_module(graph, target=tgt, task_card=task_card, project_name=project_name, eval_res=ev)
        return {
            "target": tgt,
            "code": res["code"][:3500],
            "truncated": len(res["code"]) > 3500,
            "total_params": res["ir"]["total_params"],
        }

    if tool_name == "diff_code":
        tgt = str(args.get("target") or "pytorch").lower()
        res = emit_target_module(graph, target=tgt, task_card=task_card, project_name=project_name, eval_res=ev)
        prev = str(args.get("previous_code") or "")
        return {"target": tgt, "diff": compute_unified_diff(prev, res["code"])[:3000]}

    if tool_name == "propose_patch":
        patch = args.get("patch") or []
        checked = apply_json_patch_to_graph(graph, patch, task_card=task_card)
        return {
            "valid": checked["valid"],
            "patch": patch,
            "rationale": sanitize_untrusted_text(str(args.get("rationale") or "Proposed architecture patch"), 300),
            "errors": checked["errors"],
            "total_params": checked["eval"]["total_params"],
        }

    if tool_name == "draft_run_config":
        task = (task_card or {}).get("task", "image_classification")
        modality = (task_card or {}).get("modality", "image")
        loss = "mse" if "regression" in task else "cross_entropy"
        lr = 0.0005 if modality == "text" else 0.001
        bs = 8 if ev["total_params"] > 1_000_000 else 16
        draft_cfg = {
            "device": "auto",
            "epochs": 5,
            "batch_size": bs,
            "optimizer": "adamw",
            "lr": lr,
            "scheduler": "cosine",
            "weight_decay": 0.01,
            "loss": loss,
            "determinism": True,
            "finetune_preset": "full",
        }
        train_py = emit_train_module(task_card, emit_target_module(graph, target="pytorch", task_card=task_card, eval_res=ev)["ir"])
        return {"run_config": draft_cfg, "train_snippet": train_py[:1500]}

    raise ValueError(f"Unknown or disallowed copilot tool: {tool_name!r}")


def _build_add_layer_patch(graph: dict[str, Any], anchor_node_id: str, catalog_id: str, arch_params: dict[str, Any] | None = None, task_card: dict[str, Any] | None = None) -> dict[str, Any] | None:
    desc = default_catalog.get(catalog_id)
    if not desc:
        return None
    anchor = next((n for n in graph.get("nodes", []) if n["id"] == anchor_node_id), None)
    if not anchor:
        return None
    existing_ids = {n["id"] for n in graph.get("nodes", [])}
    idx = 1
    while f"cp_{catalog_id}_{idx}" in existing_ids:
        idx += 1
    new_id = f"cp_{catalog_id}_{idx}"
    pos = anchor.get("position") or {"x": 100, "y": 100}
    in_port = desc["ports"]["inputs"][0]["id"] if desc["ports"]["inputs"] else "in"
    out_edges = [e for e in graph.get("edges", []) if e["from_node"] == anchor_node_id]

    new_node = {
        "id": new_id,
        "label": desc["name"],
        "catalog_id": catalog_id,
        "catalog_version": "1.0.0",
        "arch_params": arch_params or {p["name"]: p["default"] for p in desc.get("params", [])},
        "train_attrs": {},
        "derived_params": [],
        "locked_by": None,
        "frozen": False,
        "pinned_shape": None,
        "position": {"x": float(pos["x"]) + 210.0, "y": float(pos["y"])},
        "notes": "Proposed by LayerLab Copilot",
    }
    patch: list[dict[str, Any]] = [{"op": "add", "path": "/nodes/-", "value": new_node}]
    from_port = out_edges[0]["from_port"] if out_edges else "out"
    patch.append({
        "op": "add",
        "path": "/edges/-",
        "value": {
            "id": f"e_{anchor_node_id}_{new_id}",
            "from_node": anchor_node_id,
            "from_port": from_port,
            "to_node": new_id,
            "to_port": in_port,
        },
    })
    if out_edges and desc["ports"]["outputs"]:
        first_e_idx = next(i for i, e in enumerate(graph.get("edges", [])) if e["id"] == out_edges[0]["id"])
        patch.append({
            "op": "replace",
            "path": f"/edges/{first_e_idx}/from_node",
            "value": new_id,
        })
        patch.append({
            "op": "replace",
            "path": f"/edges/{first_e_idx}/from_port",
            "value": desc["ports"]["outputs"][0]["id"],
        })

    try:
        res = apply_json_patch_to_graph(graph, patch, task_card=task_card)
        return {"patch": patch, "valid": res["valid"], "errors": res["errors"], "rationale": f"Insert {desc['name']} after {anchor_node_id}"}
    except (ValueError, KeyError, IndexError):
        return None


def _run_offline_copilot(
    *,
    prompt: str,
    preset: str | None,
    graph: dict[str, Any],
    task_card: dict[str, Any] | None,
    dataset_draft: dict[str, Any] | None,
    selected_node_id: str | None,
    target: str,
    project_name: str,
    setup_reason: str,
) -> dict[str, Any]:
    tools_log: list[dict[str, Any]] = []
    p_low = prompt.lower()
    summary = execute_copilot_tool("get_graph_summary", {"selected_node_id": selected_node_id}, graph=graph, task_card=task_card, dataset_draft=dataset_draft, project_name=project_name)
    tools_log.append({"tool": "get_graph_summary", "args": {"selected_node_id": selected_node_id}, "output": summary})

    anchor_id = selected_node_id or (graph["nodes"][-1]["id"] if graph.get("nodes") else None)
    citations = search_rag_docs(f"{preset or ''} {prompt}", top_k=4)
    patch_proposal: dict[str, Any] | None = None
    lines: list[str] = []

    if preset == "why_invalid" or "invalid" in p_low or "error" in p_low or "fix" in p_low:
        val_out = execute_copilot_tool("validate_graph", {}, graph=graph, task_card=task_card)
        tools_log.append({"tool": "validate_graph", "args": {}, "output": val_out})
        if val_out["valid"]:
            lines.append(f"The graph is currently **valid at L1** ({summary['total_nodes']} nodes, {summary['total_params']:,} params).")
        else:
            lines.append(f"Found **{val_out['error_count']} validation error(s)**:")
            for err in val_out["errors"][:5]:
                lines.append(f"- `{err.get('code')}` on `{err.get('node_id')}`: {err.get('message')}")
            if not any(n.get("catalog_id", "").startswith("head_") for n in graph.get("nodes", [])) and anchor_id and task_card:
                head_cid = task_card.get("required_head", "head_image_classification")
                patch_proposal = _build_add_layer_patch(graph, anchor_id, head_cid, {"num_classes": task_card.get("num_classes", 10)}, task_card=task_card)
                if patch_proposal:
                    tools_log.append({"tool": "propose_patch", "args": {"patch": patch_proposal["patch"]}, "output": {"valid": patch_proposal["valid"]}})
    elif preset == "convert_target" or "keras" in p_low or "flax" in p_low:
        conv_tgt = "flax" if "flax" in p_low else ("keras" if "keras" in p_low else (target if target != "pytorch" else "keras"))
        emitted = execute_copilot_tool("emit_code", {"target": conv_tgt}, graph=graph, task_card=task_card, project_name=project_name)
        tools_log.append({"tool": "emit_code", "args": {"target": conv_tgt}, "output": {"target": conv_tgt, "total_params": emitted["total_params"]}})
        lines.append(f"Converted architecture to **{conv_tgt.upper()}** (L1-L4 target tier, explicit NHWC/NCHW transposes):\n\n```python\n{emitted['code'][:1200]}\n```")
    elif preset == "suggest_next_layers" or "suggest" in p_low or "next" in p_low:
        if anchor_id:
            chains_res = execute_copilot_tool("propose_chain", {"node_id": anchor_id, "max_depth": 2}, graph=graph, task_card=task_card)
            tools_log.append({"tool": "propose_chain", "args": {"node_id": anchor_id, "max_depth": 2}, "output": chains_res})
            lines.append(f"Top valid next-layer chains after {anchor_id}:")
            for ch in chains_res["chains"]:
                lines.append(f"• {ch['summary']} -> {ch['final_shape']} ({ch['rationale']})")
            if chains_res["chains"]:
                first_step = chains_res["chains"][0]["steps"][0]
                patch_proposal = _build_add_layer_patch(graph, anchor_id, first_step["catalog_id"], first_step.get("arch_params"), task_card=task_card)
                if patch_proposal:
                    tools_log.append({"tool": "propose_patch", "args": {"patch": patch_proposal["patch"]}, "output": {"valid": patch_proposal["valid"]}})
    elif preset == "draft_training_script" or "train" in p_low or "run config" in p_low:
        cfg_res = execute_copilot_tool("draft_run_config", {}, graph=graph, task_card=task_card, project_name=project_name)
        tools_log.append({"tool": "draft_run_config", "args": {}, "output": cfg_res["run_config"]})
        lines.append(f"Recommended RunConfig:\n```json\n{json.dumps(cfg_res['run_config'], indent=2)}\n```")
    elif "baseline" in p_low:
        bl = execute_copilot_tool("suggest_baselines", {}, graph=graph, task_card=task_card, dataset_draft=dataset_draft)
        tools_log.append({"tool": "suggest_baselines", "args": {}, "output": bl})
        lines.append("Recommended baselines for the active Task Card:")
        for b in bl["baselines"][:3]:
            lines.append(f"- **{b['name']}** (`{b['template_id']}`): {b['rationale']}")
    else:
        if anchor_id:
            exp = execute_copilot_tool("explain_shape", {"node_id": anchor_id}, graph=graph, task_card=task_card)
            tools_log.append({"tool": "explain_shape", "args": {"node_id": anchor_id}, "output": exp})
            lines.append(
                f"**{exp['catalog_id']} (`{exp['node_id']}`)** — {exp['summary']}\n"
                f"- Formula: `{exp['formula']}`\n"
                f"- Derivation: `{exp['derivation']}`\n"
                f"- Inputs: `{exp['inputs']}` -> Outputs: `{exp['outputs']}` [{exp['citation']}]"
            )
            if "add " in p_low:
                for layer in default_catalog.layers:
                    if layer["id"].replace("_", " ") in p_low or layer["id"] in p_low:
                        patch_proposal = _build_add_layer_patch(graph, anchor_id, layer["id"], task_card=task_card)
                        break

    if citations and preset not in ("suggest_next_layers",):
        cite_str = ", ".join(f"[{c['source_id']}]" for c in citations)
        lines.append(f"\nReferences: {cite_str}")

    return {
        "mode": "offline_deterministic",
        "llm_configured": False,
        "setup_guidance": setup_reason,
        "reply": "\n".join(lines),
        "tools_used": tools_log,
        "citations": citations,
        "patch_proposal": patch_proposal,
    }


def run_copilot_chat(
    db: Any,
    *,
    user: dict[str, Any],
    project_id: str | None,
    graph: dict[str, Any],
    task_card: dict[str, Any] | None = None,
    dataset_draft: dict[str, Any] | None = None,
    prompt: str,
    preset: str | None = None,
    selected_node_id: str | None = None,
    target: str = "keras",
    offline_only: bool = False,
    pasted_excerpt: str | None = None,
    project_name: str = "LayerLab Architecture",
) -> dict[str, Any]:
    """Run AI Copilot with strict tool schemas, RAG docs, injection defense & T8 offline fallback."""
    inj_err = detect_prompt_injection(prompt) or detect_prompt_injection(pasted_excerpt)
    safe_prompt = sanitize_untrusted_text(prompt, 4000)
    if inj_err:
        return {
            "mode": "blocked_injection",
            "llm_configured": False,
            "blocked": True,
            "reply": f"Request blocked by Copilot prompt-injection & secret-isolation guardrail ({inj_err}). Tools are strictly read-only and never expose credentials or dataset contents.",
            "tools_used": [],
            "citations": search_rag_docs("security copilot", top_k=2),
            "patch_proposal": None,
            "audit_id": None,
        }

    cfg = get_decrypted_llm_config(db)
    has_llm = bool(cfg["api_key"] and cfg["endpoint"]) and not offline_only
    result: dict[str, Any] | None = None

    if has_llm:
        try:
            tools_log: list[dict[str, Any]] = []
            summary = execute_copilot_tool("get_graph_summary", {"selected_node_id": selected_node_id}, graph=graph, task_card=task_card)
            tools_log.append({"tool": "get_graph_summary", "args": {"selected_node_id": selected_node_id}, "output": summary})

            sel_detail: dict[str, Any] | None = None
            sel_neighbors: dict[str, Any] | None = None
            rag_query = f"{preset or ''} {safe_prompt}"
            if selected_node_id and any(n.get("id") == selected_node_id for n in graph.get("nodes", [])):
                node_info = execute_copilot_tool("get_node", {"node_id": selected_node_id}, graph=graph, task_card=task_card)
                shape_info = execute_copilot_tool("explain_shape", {"node_id": selected_node_id}, graph=graph, task_card=task_card)
                tools_log.append({"tool": "get_node", "args": {"node_id": selected_node_id}, "output": node_info})
                tools_log.append({"tool": "explain_shape", "args": {"node_id": selected_node_id}, "output": shape_info})
                preds = [e["from_node"] for e in graph.get("edges", []) if e.get("to_node") == selected_node_id]
                succs = [e["to_node"] for e in graph.get("edges", []) if e.get("from_node") == selected_node_id]
                sel_neighbors = {"incoming_from": preds, "outgoing_to": succs}
                sel_detail = {"node": node_info, "shape_math": shape_info, "connections": sel_neighbors}
                rag_query = f"{node_info['catalog_id']} {node_info['label']} {preset or ''} {safe_prompt}"

            patch_proposal: dict[str, Any] | None = None
            extra_tool_ctx: dict[str, Any] = {}
            if preset == "why_invalid" or "invalid" in safe_prompt.lower() or "error" in safe_prompt.lower():
                val_out = execute_copilot_tool("validate_graph", {}, graph=graph, task_card=task_card)
                tools_log.append({"tool": "validate_graph", "args": {}, "output": val_out})
                extra_tool_ctx["validation"] = val_out
            elif preset == "suggest_next_layers":
                anchor = selected_node_id or (graph["nodes"][-1]["id"] if graph.get("nodes") else None)
                if anchor:
                    ch_res = execute_copilot_tool("propose_chain", {"node_id": anchor, "max_depth": 2}, graph=graph, task_card=task_card)
                    tools_log.append({"tool": "propose_chain", "args": {"node_id": anchor, "max_depth": 2}, "output": ch_res})
                    extra_tool_ctx["proposed_chains"] = ch_res
                    if ch_res.get("chains"):
                        fs = ch_res["chains"][0]["steps"][0]
                        patch_proposal = _build_add_layer_patch(graph, anchor, fs["catalog_id"], fs.get("arch_params"), task_card=task_card)
            elif preset == "convert_target":
                conv_tgt = target if target != "pytorch" else "keras"
                em_res = execute_copilot_tool("emit_code", {"target": conv_tgt}, graph=graph, task_card=task_card, project_name=project_name)
                tools_log.append({"tool": "emit_code", "args": {"target": conv_tgt}, "output": {"target": conv_tgt, "total_params": em_res["total_params"]}})
                extra_tool_ctx["emitted_code"] = em_res
            elif preset == "draft_training_script":
                cfg_res = execute_copilot_tool("draft_run_config", {}, graph=graph, task_card=task_card, project_name=project_name)
                tools_log.append({"tool": "draft_run_config", "args": {}, "output": cfg_res["run_config"]})
                extra_tool_ctx["run_config_draft"] = cfg_res

            citations = search_rag_docs(rag_query, top_k=4)
            sys_msg = (
                "You are LayerLab Copilot. You MUST use only verified graph stats, selected node details, and catalog docs provided. "
                "When Selected Block Detail is provided, focus directly on explaining that exact selected node FIRST "
                "(its id, catalog layer type, exact arch_params, incoming/outgoing connections, exact input -> output shapes, "
                "substituted formula math, and its architectural purpose—e.g. downsample/projection shortcut if it feeds a skip add). "
                "Never emit secret credentials. Never mutate state directly; propose RFC 6902 JSON patches under /nodes and /edges only. "
                "Format replies in clean concise Markdown (headings, bullets, inline `code`, and fenced python/json blocks). "
                "Do NOT use LaTeX $, $$, \\left, or \\right delimiters; write shapes and equations using readable Unicode (e.g. `B×3×48×48`, `Y = X·Wᵀ + b`, `→`)."
            )
            ctx_parts = [f"Preset: {preset or 'none'}"]
            if sel_detail is not None:
                ctx_parts.append(f"Selected Block Detail ({selected_node_id}): {json.dumps(sel_detail)}")
            if extra_tool_ctx:
                ctx_parts.append(f"Tool Outputs: {json.dumps(extra_tool_ctx)}")
            ctx_parts.append(f"Graph Summary: {json.dumps(summary)}")
            ctx_parts.append(f"RAG Citations: {json.dumps(citations)}")
            if pasted_excerpt:
                ctx_parts.append(f"Explicit User Excerpt: {sanitize_untrusted_text(pasted_excerpt, 800)}")
            user_ctx = "\n".join(ctx_parts)

            payload = {
                "model": cfg["model"],
                "temperature": cfg["temperature"],
                "max_tokens": min(1200, max(256, cfg["context_window"] // 4)),
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"{user_ctx}\n\nRequest: {safe_prompt}"},
                ],
            }
            url = cfg["endpoint"].rstrip("/") + "/chat/completions"
            headers = {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(url, json=payload, headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                text_out = sanitize_untrusted_text(
                    ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "",
                    max_len=8000,
                )
                if text_out:
                    result = {
                        "mode": "llm_connected",
                        "llm_configured": True,
                        "setup_guidance": None,
                        "reply": text_out,
                        "tools_used": tools_log,
                        "citations": citations,
                        "patch_proposal": patch_proposal,
                    }
                else:
                    setup_reason = "LLM endpoint returned empty completion; using deterministic offline copilot."
            else:
                err_snippet = sanitize_untrusted_text(resp.text, max_len=240)
                setup_reason = f"LLM endpoint HTTP {resp.status_code}: {err_snippet}"
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            setup_reason = f"LLM endpoint fallback ({type(exc).__name__}): showing deterministic offline copilot output."
    else:
        setup_reason = (
            "LLM provider is not configured (or offline mode selected). All deterministic tools, RAG catalog docs, "
            "shape explanations, code conversion, and JSON patch checks remain active. Configure an OpenAI-compatible "
            "endpoint and encrypted API key in Workspace Security -> Settings."
        )

    if result is None:
        result = _run_offline_copilot(
            prompt=safe_prompt,
            preset=preset,
            graph=graph,
            task_card=task_card,
            dataset_draft=dataset_draft,
            selected_node_id=selected_node_id,
            target=target,
            project_name=project_name,
            setup_reason=setup_reason,
        )

    audit_id = None
    if project_id:
        proj = db.get_project(project_id)
        if proj and not proj.get("copilot_audit_opt_out"):
            audit_id = db.add_copilot_audit(
                user_id=user["id"],
                project_id=project_id,
                preset=preset,
                prompt=safe_prompt[:500],
                response_summary=result["reply"][:500],
                tools_used=result["tools_used"],
                patch=(result["patch_proposal"] or {}).get("patch") if result.get("patch_proposal") else None,
            )
    result["audit_id"] = audit_id
    return result


def test_llm_connection(db: Any, *, endpoint: str | None = None, model: str | None = None, api_key: str | None = None) -> dict[str, Any]:
    """Test configured OpenAI-compatible endpoint cleanly with short timeout (FR-M09-01)."""
    cfg = get_decrypted_llm_config(db)
    ep = (endpoint or cfg["endpoint"] or "").strip().rstrip("/")
    mdl = (model or cfg["model"] or "").strip()
    key = (api_key or cfg["api_key"] or "").strip()
    if not ep:
        return {"ok": False, "error": "Missing LLM endpoint URL."}
    if not key:
        return {"ok": False, "endpoint": ep, "model": mdl, "error": "No LLM API key configured. Deterministic offline copilot mode is active."}

    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(f"{ep}/models", headers={"Authorization": f"Bearer {key}"})
        dur = round((time.perf_counter() - t0) * 1000.0, 1)
        if resp.status_code >= 400:
            return {"ok": False, "endpoint": ep, "model": mdl, "status_code": resp.status_code, "latency_ms": dur, "error": f"Endpoint returned HTTP {resp.status_code}"}
        models = [m.get("id") for m in (resp.json().get("data") or [])[:10] if isinstance(m, dict)]
        return {"ok": True, "endpoint": ep, "model": mdl, "status_code": resp.status_code, "latency_ms": dur, "models": models}
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        dur = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"ok": False, "endpoint": ep, "model": mdl, "latency_ms": dur, "error": f"Connection failed ({type(exc).__name__}): {exc}"}


def stream_copilot_events(result: dict[str, Any]) -> Iterator[str]:
    """Format copilot result as SSE events so streaming tokens and cancel work for both live LLM & offline fallback (FR-M09-02)."""
    yield f"event: meta\ndata: {json.dumps({'mode': result.get('mode'), 'llm_configured': result.get('llm_configured'), 'audit_id': result.get('audit_id')})}\n\n"
    for tool_entry in result.get("tools_used", []):
        yield f"event: tool\ndata: {json.dumps(tool_entry)}\n\n"
    if result.get("citations"):
        yield f"event: citations\ndata: {json.dumps(result['citations'])}\n\n"
    if result.get("patch_proposal"):
        yield f"event: patch\ndata: {json.dumps(result['patch_proposal'])}\n\n"
    words = result.get("reply", "").split(" ")
    chunk_size = 6
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i : i + chunk_size])
        if i + chunk_size < len(words):
            chunk += " "
        yield f"event: token\ndata: {json.dumps({'text': chunk})}\n\n"
    yield f"event: done\ndata: {json.dumps({'done': True, 'setup_guidance': result.get('setup_guidance')})}\n\n"
