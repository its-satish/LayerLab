from __future__ import annotations

import copy
import threading
import time
from typing import Any

from .engine import CatalogIndex, IncrementalShapeEngine, default_catalog
from .engine.dim import dim_as_int, format_shape
from .engine.evaluator import evaluate_node

_ENGINE_TLS = threading.local()


def _get_engine(catalog: CatalogIndex) -> IncrementalShapeEngine:
    if catalog is default_catalog:
        eng = getattr(_ENGINE_TLS, "engine", None)
        if eng is None:
            eng = IncrementalShapeEngine(catalog)
            _ENGINE_TLS.engine = eng
        return eng
    return IncrementalShapeEngine(catalog)


def _default_arch_params_for_spec(
    desc: dict[str, Any],
    in_spec: dict[str, Any] | None,
    task_card: dict[str, Any] | None,
    preserve_width: bool = False,
) -> dict[str, Any]:
    """Auto-adapt shape-dependent parameters from upstream tensor spec and Task Card."""
    params: dict[str, Any] = {pd["name"]: pd["default"] for pd in desc.get("params", [])}
    rule_kind = desc.get("rule", {}).get("kind", "")

    if in_spec:
        dims = in_spec.get("dims", [])
        layout = in_spec.get("layout", "NCHW")
        if layout == "NCHW" and len(dims) == 4:
            c_in = dim_as_int(dims[1])
            if c_in is not None:
                if rule_kind in ("conv2d", "conv_transpose2d"):
                    params["in_channels"] = c_in
                    if "out_channels" in params and desc["id"] == "conv2d":
                        params["out_channels"] = c_in if (preserve_width or c_in >= 32) else max(32, c_in * 2)
                    if preserve_width and rule_kind == "conv_transpose2d" and "out_channels" in params:
                        params["out_channels"] = c_in
                elif rule_kind == "depthwise_conv2d":
                    params["channels"] = c_in
                elif rule_kind in ("batchnorm", "groupnorm", "norm_channels", "group_norm"):
                    if "num_features" in params:
                        params["num_features"] = c_in
                    if "num_channels" in params:
                        params["num_channels"] = c_in
                    if "num_groups" in params:
                        g = int(params["num_groups"])
                        if c_in % g != 0:
                            for cand_g in (8, 4, 2, 1):
                                if c_in % cand_g == 0:
                                    params["num_groups"] = cand_g
                                    break
        elif layout in ("BTD", "BD") and len(dims) >= 2:
            d_in = dim_as_int(dims[-1])
            if d_in is not None:
                for k in ("in_features", "num_features", "normalized_shape", "embed_dim", "input_size"):
                    if k in params:
                        params[k] = d_in
                if preserve_width and "out_features" in params and not desc.get("is_terminal"):
                    params["out_features"] = d_in
                if rule_kind == "attention" and "num_heads" in params:
                    heads = int(params["num_heads"])
                    if heads <= 0 or d_in % heads != 0:
                        for h in (8, 4, 2, 1):
                            if d_in % h == 0:
                                params["num_heads"] = h
                                break
        elif layout == "BCL" and len(dims) == 3:
            c_in = dim_as_int(dims[1])
            if c_in is not None and "in_channels" in params:
                params["in_channels"] = c_in
                if preserve_width and "out_channels" in params:
                    params["out_channels"] = c_in

    if task_card and desc.get("is_terminal") and "num_classes" in params:
        params["num_classes"] = int(task_card.get("num_classes", params["num_classes"]))

    return params


def _collect_upstream_history(
    graph: dict[str, Any],
    catalog: CatalogIndex,
    start_node_id: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    incoming: dict[str, str] = {}
    for e in graph.get("edges", []):
        if e["to_node"] not in incoming:
            incoming[e["to_node"]] = e["from_node"]
    node_map = {n["id"]: n for n in graph.get("nodes", [])}

    history: list[dict[str, Any]] = []
    cur: str | None = start_node_id
    visited: set[str] = set()
    while cur and cur not in visited and len(history) < limit:
        visited.add(cur)
        n = node_map.get(cur)
        if not n:
            break
        d = catalog.get(n["catalog_id"])
        if d:
            history.append(d)
        cur = incoming.get(cur)
    history.reverse()
    return history


def _canonical_step_key(desc: dict[str, Any], arch_params: dict[str, Any]) -> tuple[str, tuple[tuple[str, str], ...]]:
    shape_items: list[tuple[str, str]] = []
    for pd in desc.get("params", []):
        if pd.get("affects_shape"):
            val = arch_params.get(pd["name"], pd.get("default"))
            shape_items.append((pd["name"], repr(val)))
    return (desc["id"], tuple(sorted(shape_items)))


def _canonical_chain_key(steps: list[tuple[dict[str, Any], dict[str, Any]]]) -> tuple[Any, ...]:
    """Canonicalize chains: collapse consecutive identical activations for dedupe (PRD FR-M05-03)."""
    collapsed: list[tuple[str, tuple[tuple[str, str], ...]]] = []
    for desc, params in steps:
        key = _canonical_step_key(desc, params)
        if (
            collapsed
            and desc.get("category") == "activation"
            and collapsed[-1][0] == key[0]
        ):
            continue
        collapsed.append(key)
    return tuple(collapsed)


def _evaluate_anti_patterns(
    history_descs: list[dict[str, Any]],
    chain_descs: list[dict[str, Any]],
    last_in_spec: dict[str, Any] | None,
    profile: dict[str, Any],
    is_edge_insert: bool,
) -> tuple[float, list[dict[str, str]], list[str]]:
    """Evaluate PRD §10.3 anti-patterns returning (penalty, warnings, hints)."""
    penalties_cfg = profile.get("anti_pattern_penalties", {})
    full_descs = history_descs + chain_descs
    warnings: list[dict[str, str]] = []
    hints: list[str] = []
    penalty = 0.0

    cur = chain_descs[-1]
    prev = full_descs[-2] if len(full_descs) >= 2 else None

    # 1. Consecutive identical activations
    if prev and cur.get("category") == "activation" and prev.get("category") == "activation" and cur["id"] == prev["id"]:
        penalty += float(penalties_cfg.get("consecutive_identical_activation", 4.5))
        warnings.append({
            "pattern": "consecutive_identical_activation",
            "severity": "medium",
            "message": f"Consecutive identical {cur['name']} activations collapse redundantly",
        })

    # 2. Conv without norm or activation nearby
    if prev and prev.get("category") == "conv" and cur.get("category") == "conv":
        penalty += float(penalties_cfg.get("conv_without_norm_or_activation", 1.4))
        hints.append("Consider BatchNorm2d/GroupNorm or activation between consecutive Conv layers")

    # 3. More than two consecutive Dropout
    consec_drop = 0
    for d in reversed(full_descs):
        if "dropout" in d["id"]:
            consec_drop += 1
        else:
            break
    if consec_drop > 2:
        penalty += float(penalties_cfg.get("excessive_dropout", 3.5))
        warnings.append({
            "pattern": "excessive_dropout",
            "severity": "medium",
            "message": "More than two consecutive Dropout layers degrades feature flow",
        })

    # 4. More than one Softmax
    softmax_count = sum(1 for d in full_descs if d["id"] == "softmax")
    if softmax_count > 1 and cur["id"] == "softmax":
        penalty += float(penalties_cfg.get("multiple_softmax", 4.0))
        warnings.append({
            "pattern": "multiple_softmax",
            "severity": "medium",
            "message": "Multiple Softmax layers distort probability calibration",
        })

    # 5. Attention on padded/variable-length sequence without mask
    if cur.get("category") == "attention" and last_in_spec and last_in_spec.get("has_runtime_dim"):
        penalty += float(penalties_cfg.get("attention_without_mask", 0.9))
        warnings.append({
            "pattern": "attention_without_mask",
            "severity": "high",
            "message": "Attention on sequence with runtime dim has no explicit padding mask",
        })

    # 6. Terminal head mid-graph (excluded separately, double guarded here)
    if cur.get("is_terminal") and is_edge_insert:
        penalty += 999.0
        warnings.append({
            "pattern": "terminal_head_mid_graph",
            "severity": "critical",
            "message": "Terminal classification/regression head cannot appear mid-graph",
        })

    return penalty, warnings, hints


def _task_modality_tag(task_card: dict[str, Any] | None) -> str | None:
    if not task_card:
        return None
    mod = task_card.get("modality")
    if mod == "image":
        return "vision"
    if mod in ("text", "tabular", "audio"):
        return str(mod)
    return None


def _estimate_vram_delta_mb(params_delta: int, flops_delta: float) -> float:
    # Fast analytical VRAM heuristic matching FR-M05-07 budget screening
    return (params_delta * 16.0 + flops_delta * 0.002) / (1024.0 * 1024.0)


def _check_budget(
    base_params: int,
    base_flops: float,
    cum_params: int,
    cum_flops: float,
    budget: dict[str, Any] | None,
) -> tuple[bool, float, list[str]]:
    if not budget:
        return False, 1.0, []
    reasons: list[str] = []
    fit = 1.0
    max_p = budget.get("max_params")
    max_f = budget.get("max_flops")
    max_v = budget.get("max_vram_mb")

    total_p = base_params + cum_params
    total_f = base_flops + cum_flops
    est_vram = _estimate_vram_delta_mb(total_p, total_f)

    if max_p is not None and total_p > max_p:
        reasons.append(f"Params {total_p:,} > budget {max_p:,}")
    elif max_p is not None and max_p > 0:
        fit = min(fit, max(0.0, 1.0 - (cum_params / max_p)))

    if max_f is not None and total_f > max_f:
        reasons.append(f"FLOPs {int(total_f):,} > budget {max_f:,}")
    elif max_f is not None and max_f > 0:
        fit = min(fit, max(0.0, 1.0 - (cum_flops / max_f)))

    if max_v is not None and est_vram > max_v:
        reasons.append(f"Est. VRAM {est_vram:.1f} MB > budget {max_v:.1f} MB")

    return len(reasons) > 0, fit, reasons


def _score_step(
    desc: dict[str, Any],
    prev_desc: dict[str, Any] | None,
    cur_spec: dict[str, Any],
    task_card: dict[str, Any] | None,
    profile: dict[str, Any],
    anti_penalty: float,
    over_budget: bool,
    budget_fit: float,
    recent_ids: set[str],
) -> float:
    weights = profile.get("weights", {})
    w_task = float(weights.get("w_task", 2.2))
    w_prior = float(weights.get("w_prior", 1.8))
    w_budget = float(weights.get("w_budget", 2.5))
    w_pre = float(weights.get("w_pretrained", 0.6))
    w_hist = float(weights.get("w_history", 0.8))
    w_anti = float(weights.get("w_anti", 3.0))

    mod_tag = _task_modality_tag(task_card)
    cat_aff = float(profile.get("category_affinities", {}).get(desc["category"], 0.6))
    affinity = cat_aff * (1.2 if (mod_tag is None or mod_tag in desc.get("tasks", [])) else 0.35)
    if (
        task_card
        and desc.get("is_terminal")
        and desc["id"] == task_card.get("required_head")
        and len(cur_spec.get("dims", [])) <= 2
    ):
        # Mild boost for valid required terminal head when already at vector stage
        affinity += 0.45

    prev_cat = prev_desc["category"] if prev_desc else "input"
    pref_list = profile.get("preferred_transitions", {}).get(prev_cat, [])
    if desc["id"] in pref_list:
        pos = pref_list.index(desc["id"])
        pattern_prior = max(0.35, 1.35 - pos * 0.12)
    else:
        pattern_prior = 0.2

    availability = 0.5
    familiarity = 0.7 if desc["id"] in recent_ids else 0.15

    if over_budget:
        over_pen = float(profile.get("anti_pattern_penalties", {}).get("over_budget", 12.0))
        budget_term = -over_pen
    else:
        budget_term = w_budget * budget_fit

    return round(
        w_task * affinity
        + w_prior * pattern_prior
        + budget_term
        + w_pre * availability
        + w_hist * familiarity
        - w_anti * anti_penalty,
        4,
    )


def _make_downstream_check(
    downstream_desc: dict[str, Any] | None,
    downstream_node: dict[str, Any] | None,
    target_port: str,
    candidate_out_spec: dict[str, Any],
    downstream_other_inputs: dict[str, dict[str, Any]],
    last_layer_name: str,
    task_card: dict[str, Any] | None,
) -> bool:
    if downstream_desc is None or downstream_node is None:
        return True
    inputs = dict(downstream_other_inputs)
    inputs[target_port] = candidate_out_spec
    test_node = copy.deepcopy(downstream_node)
    ev = evaluate_node(
        test_node,
        downstream_desc,
        inputs=inputs,
        upstream_owners={target_port: last_layer_name},
        task_card=task_card,
    )
    return ev["status"] != "error"


def suggest_ghosts(
    graph: dict[str, Any],
    anchor: dict[str, Any],
    task_card: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    max_depth: int = 3,
    beam_width: int = 3,
    scoring_profile_override: dict[str, Any] | None = None,
    recent_layer_ids: list[str] | None = None,
    catalog: CatalogIndex = default_catalog,
) -> dict[str, Any]:
    """Depth-3 width-3 beam search generating shape-validated Ghost Tree (PRD §10 & FR-M05)."""
    t0 = time.perf_counter()
    engine = _get_engine(catalog)
    base_eval = engine.evaluate(graph, task_card)
    base_params = int(base_eval.get("total_params", 0))
    base_flops = float(base_eval.get("total_flops", 0.0))

    node_map = {n["id"]: n for n in graph.get("nodes", [])}
    edge_map = {e["id"]: e for e in graph.get("edges", [])}
    kind = anchor.get("kind", "node")

    anchor_node: dict[str, Any] | None = None
    anchor_out_spec: dict[str, Any] | None = None
    downstream_node: dict[str, Any] | None = None
    downstream_desc: dict[str, Any] | None = None
    downstream_port = "in"
    downstream_other_inputs: dict[str, dict[str, Any]] = {}
    is_edge_insert = kind == "edge"

    if is_edge_insert:
        edge = edge_map.get(anchor.get("edge_id") or "")
        if edge is None:
            raise ValueError(f"Anchor edge '{anchor.get('edge_id')}' not found")
        anchor_node = node_map.get(edge["from_node"])
        from_res = base_eval["nodes"].get(edge["from_node"])
        if anchor_node and from_res:
            anchor_out_spec = from_res["outputs"].get(edge["from_port"]) or next(iter(from_res["outputs"].values()), None)
        downstream_node = node_map.get(edge["to_node"])
        if downstream_node:
            downstream_desc = catalog.get(downstream_node["catalog_id"])
            downstream_port = edge["to_port"]
            to_res = base_eval["nodes"].get(edge["to_node"])
            if to_res:
                for k, v in to_res.get("inputs", {}).items():
                    if k != downstream_port:
                        downstream_other_inputs[k] = v
    else:
        nid = anchor.get("node_id")
        if not nid or nid not in node_map:
            raise ValueError(f"Anchor node '{nid}' not found")
        anchor_node = node_map[nid]
        nres = base_eval["nodes"].get(nid)
        if nres:
            req_port = anchor.get("port_id")
            if req_port and req_port in nres.get("outputs", {}):
                anchor_out_spec = nres["outputs"][req_port]
            else:
                anchor_out_spec = next(iter(nres.get("outputs", {}).values()), None)

    if anchor_node is None or anchor_out_spec is None:
        return {
            "anchor": anchor,
            "profile_id": "default",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 3),
            "base_params": base_params,
            "base_flops": base_flops,
            "tree": [],
            "excluded_count": 0,
            "deduped_count": 0,
        }

    target_task = (task_card or {}).get("task")
    profile = scoring_profile_override or catalog.get_scoring_profile(target_task)
    profile_id = str(profile.get("id", "default"))
    recent_set = set(recent_layer_ids or [])
    upstream_history = _collect_upstream_history(graph, catalog, anchor_node["id"], limit=5)

    # Pre-filter catalog candidates once per request for < 50ms latency even at 200+ nodes
    mod_tag = _task_modality_tag(task_card)
    candidate_pool: list[dict[str, Any]] = []
    excluded_count = 0
    for desc in catalog.layers:
        if desc["category"] in ("input", "custom"):
            continue
        if desc.get("phase") == "P8" and target_task not in ("object_detection", "semantic_segmentation", "audio_classification"):
            continue
        # Single-stream ghost search requires at least 1 input and <=1 required input
        req_inputs = [p for p in desc["ports"]["inputs"] if not p.get("optional", False)]
        if len(req_inputs) != 1:
            continue
        if desc.get("is_terminal"):
            if is_edge_insert or len(desc["ports"]["outputs"]) == 0:
                excluded_count += 1
                continue
            head_ok = task_card is None or desc["id"] == task_card.get("required_head") or (
                target_task == "audio_classification" and desc["id"] == "head_audio_classification"
            )
            if not head_ok:
                excluded_count += 1
                continue
        if mod_tag and mod_tag not in desc.get("tasks", []) and desc["category"] not in ("activation", "regularization", "norm", "linear", "reshape"):
            continue
        candidate_pool.append(desc)

    deduped_count = 0
    seen_global_chains: set[tuple[Any, ...]] = set()
    ghost_seq = 0

    def expand_level(
        depth: int,
        cur_spec: dict[str, Any],
        prev_desc: dict[str, Any],
        chain_so_far: list[dict[str, Any]],
        chain_descs: list[dict[str, Any]],
        cum_params: int,
        cum_flops: float,
    ) -> list[dict[str, Any]]:
        nonlocal excluded_count, deduped_count, ghost_seq
        if depth > max_depth or prev_desc.get("is_terminal"):
            return []

        raw_candidates: list[dict[str, Any]] = []
        cur_layout = cur_spec.get("layout", "NCHW")

        for desc in candidate_pool:
            if desc.get("is_terminal") and (is_edge_insert or depth < 1):
                excluded_count += 1
                continue

            in_port = desc["ports"]["inputs"][0]
            allowed = in_port.get("layouts", ["ANY"])
            if "ANY" not in allowed and cur_layout not in allowed:
                excluded_count += 1
                continue

            params = _default_arch_params_for_spec(desc, cur_spec, task_card, preserve_width=is_edge_insert)
            synth_id = f"__ghost_{depth}_{desc['id']}"
            synth_node = {
                "id": synth_id,
                "label": desc["name"],
                "catalog_id": desc["id"],
                "catalog_version": desc["version"],
                "arch_params": params,
                "train_attrs": {},
                "derived_params": [],
                "locked_by": None,
                "frozen": False,
                "pinned_shape": None,
                "position": {"x": 0.0, "y": 0.0},
                "notes": "",
            }
            ev = evaluate_node(
                synth_node,
                desc,
                inputs={in_port["id"]: cur_spec},
                upstream_owners={in_port["id"]: prev_desc["id"]},
                task_card=task_card,
            )
            if ev["status"] == "error" or not ev.get("outputs"):
                excluded_count += 1
                continue

            out_spec = next(iter(ev["outputs"].values()))
            if is_edge_insert and not _make_downstream_check(
                downstream_desc,
                downstream_node,
                downstream_port,
                out_spec,
                downstream_other_inputs,
                desc["id"],
                task_card,
            ):
                excluded_count += 1
                continue

            next_chain_descs = chain_descs + [desc]
            anti_pen, warnings, hints = _evaluate_anti_patterns(
                upstream_history,
                next_chain_descs,
                cur_spec,
                profile,
                is_edge_insert=is_edge_insert,
            )
            step_params = int(ev.get("params_count", 0))
            step_flops = float(ev.get("flops_count", 0.0))
            next_cum_params = cum_params + step_params
            next_cum_flops = cum_flops + step_flops

            over_budget, budget_fit, budget_reasons = _check_budget(
                base_params, base_flops, next_cum_params, next_cum_flops, budget
            )
            step_score = _score_step(
                desc,
                prev_desc,
                cur_spec,
                task_card,
                profile,
                anti_pen,
                over_budget,
                budget_fit,
                recent_set,
            )
            canon_pairs = [(d, s["arch_params"]) for d, s in zip(chain_descs, chain_so_far)] + [(desc, params)]
            canon_key = _canonical_chain_key(canon_pairs)

            step_obj = {
                "catalog_id": desc["id"],
                "name": desc["name"],
                "category": desc["category"],
                "arch_params": params,
                "resulting_shape": format_shape(out_spec["dims"]),
                "resulting_spec": out_spec,
                "param_delta": step_params,
                "flops_delta": step_flops,
            }
            raw_candidates.append({
                "canon_key": canon_key,
                "desc": desc,
                "out_spec": out_spec,
                "step_obj": step_obj,
                "next_chain": chain_so_far + [step_obj],
                "next_descs": next_chain_descs,
                "cum_params": next_cum_params,
                "cum_flops": next_cum_flops,
                "score": step_score,
                "warnings": warnings,
                "hints": hints,
                "over_budget": over_budget,
                "budget_reasons": budget_reasons,
            })

        # Sort descending by score before deduplication so best instance wins
        raw_candidates.sort(key=lambda item: (-item["score"], item["desc"]["id"]))

        selected: list[dict[str, Any]] = []
        for cand in raw_candidates:
            ck = cand["canon_key"]
            if ck in seen_global_chains:
                deduped_count += 1
                continue
            seen_global_chains.add(ck)
            selected.append(cand)
            if len(selected) >= beam_width:
                break

        result_nodes: list[dict[str, Any]] = []
        for cand in selected:
            ghost_seq += 1
            step = cand["step_obj"]
            children = expand_level(
                depth + 1,
                cand["out_spec"],
                cand["desc"],
                cand["next_chain"],
                cand["next_descs"],
                cand["cum_params"],
                cand["cum_flops"],
            )
            result_nodes.append({
                "ghost_id": f"ghost_{depth}_{ghost_seq}",
                "catalog_id": step["catalog_id"],
                "name": step["name"],
                "category": step["category"],
                "depth": depth,
                "arch_params": step["arch_params"],
                "resulting_shape": step["resulting_shape"],
                "resulting_spec": step["resulting_spec"],
                "param_delta": step["param_delta"],
                "flops_delta": step["flops_delta"],
                "cumulative_param_delta": cand["cum_params"],
                "cumulative_flops_delta": cand["cum_flops"],
                "score": cand["score"],
                "warnings": cand["warnings"],
                "hints": cand["hints"],
                "over_budget": cand["over_budget"],
                "budget_reasons": cand["budget_reasons"],
                "chain": cand["next_chain"],
                "children": children,
            })
        return result_nodes

    anchor_desc = catalog.get(anchor_node["catalog_id"]) or {"id": anchor_node["catalog_id"], "category": "input", "is_terminal": False}
    tree = expand_level(1, anchor_out_spec, anchor_desc, [], [], 0, 0.0)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)

    return {
        "anchor": anchor,
        "profile_id": profile_id,
        "elapsed_ms": elapsed_ms,
        "base_params": base_params,
        "base_flops": base_flops,
        "tree": tree,
        "excluded_count": excluded_count,
        "deduped_count": deduped_count,
    }


def _next_node_id(existing: set[str], prefix: str) -> str:
    idx = 1
    while f"{prefix}_{idx}" in existing:
        idx += 1
    nid = f"{prefix}_{idx}"
    existing.add(nid)
    return nid


def _next_edge_id(existing: set[str]) -> str:
    idx = len(existing) + 1
    while f"e_{idx}" in existing:
        idx += 1
    eid = f"e_{idx}"
    existing.add(eid)
    return eid


def commit_ghost_chain(
    graph: dict[str, Any],
    anchor: dict[str, Any],
    chain: list[dict[str, Any]],
    task_card: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
    expected_out_shape: str | None = None,
    catalog: CatalogIndex = default_catalog,
) -> dict[str, Any]:
    """Atomic Commit Protocol (PRD §10.4): build patch, revalidate full graph server-side, rollback on any error."""
    original_snapshot = copy.deepcopy(graph)
    patched = copy.deepcopy(graph)

    if not chain:
        return {
            "committed": False,
            "graph": original_snapshot,
            "added_node_ids": [],
            "removed_edge_ids": [],
            "added_edge_ids": [],
            "patch_summary": [],
            "eval": None,
            "error": "Ghost chain cannot be empty",
            "fix_options": ["Select a valid suggestion branch of depth 1 to 3"],
        }

    engine = IncrementalShapeEngine(catalog)
    base_eval = engine.evaluate(original_snapshot, task_card)

    node_map = {n["id"]: n for n in patched.get("nodes", [])}
    edge_map = {e["id"]: e for e in patched.get("edges", [])}
    existing_node_ids = set(node_map.keys())
    existing_edge_ids = set(edge_map.keys())

    kind = anchor.get("kind", "node")
    from_node_id: str | None = None
    from_port_id = "out"
    to_node_id: str | None = None
    to_port_id = "in"
    removed_edge_ids: list[str] = []

    if kind == "edge":
        eid = anchor.get("edge_id") or ""
        edge = edge_map.get(eid)
        if edge is None:
            return {
                "committed": False,
                "graph": original_snapshot,
                "added_node_ids": [],
                "removed_edge_ids": [],
                "added_edge_ids": [],
                "patch_summary": [],
                "eval": base_eval,
                "error": f"Anchor edge '{eid}' not found",
                "fix_options": ["Refresh suggestions for an existing edge"],
            }
        from_node_id = edge["from_node"]
        from_port_id = edge["from_port"]
        to_node_id = edge["to_node"]
        to_port_id = edge["to_port"]
        removed_edge_ids.append(eid)
        patched["edges"] = [e for e in patched["edges"] if e["id"] != eid]
    else:
        nid = anchor.get("node_id") or ""
        anchor_node = node_map.get(nid)
        if anchor_node is None:
            return {
                "committed": False,
                "graph": original_snapshot,
                "added_node_ids": [],
                "removed_edge_ids": [],
                "added_edge_ids": [],
                "patch_summary": [],
                "eval": base_eval,
                "error": f"Anchor node '{nid}' not found",
                "fix_options": ["Select a valid node on the canvas"],
            }
        anchor_desc = catalog.get(anchor_node["catalog_id"])
        from_node_id = nid
        from_port_id = anchor.get("port_id") or (anchor_desc["ports"]["outputs"][0]["id"] if anchor_desc and anchor_desc["ports"]["outputs"] else "out")

    from_node = node_map.get(from_node_id)
    if from_node is None:
        return {
            "committed": False,
            "graph": original_snapshot,
            "added_node_ids": [],
            "removed_edge_ids": [],
            "added_edge_ids": [],
            "patch_summary": [],
            "eval": base_eval,
            "error": "Upstream node missing",
            "fix_options": [],
        }

    # Check descriptors & position layout
    start_x = float(from_node["position"]["x"])
    start_y = float(from_node["position"]["y"])
    end_node = node_map.get(to_node_id) if to_node_id else None
    step_x = (float(end_node["position"]["x"]) - start_x) / (len(chain) + 1) if end_node else 264.0
    if end_node and step_x < 240.0:
        # Shift downstream nodes slightly right to preserve clean visual spacing
        shift = (len(chain) * 252.0) - (float(end_node["position"]["x"]) - start_x - 252.0)
        if shift > 0:
            threshold_x = float(end_node["position"]["x"]) - 1.0
            for n in patched["nodes"]:
                if float(n["position"]["x"]) >= threshold_x:
                    n["position"]["x"] = round(float(n["position"]["x"]) + shift, 1)
        step_x = 252.0

    added_nodes: list[dict[str, Any]] = []
    added_node_ids: list[str] = []
    added_edge_ids: list[str] = []
    patch_summary: list[str] = []

    prev_nid = from_node_id
    prev_out_port = from_port_id

    for idx, step in enumerate(chain):
        cid = step.get("catalog_id", "")
        desc = catalog.get(cid)
        if desc is None:
            return {
                "committed": False,
                "graph": original_snapshot,
                "added_node_ids": [],
                "removed_edge_ids": [],
                "added_edge_ids": [],
                "patch_summary": [],
                "eval": base_eval,
                "error": f"Unknown catalog layer '{cid}'",
                "fix_options": ["Choose a layer present in catalog v1.0.0"],
            }
        if not desc["ports"]["inputs"]:
            return {
                "committed": False,
                "graph": original_snapshot,
                "added_node_ids": [],
                "removed_edge_ids": [],
                "added_edge_ids": [],
                "patch_summary": [],
                "eval": base_eval,
                "error": f"Layer '{desc['name']}' has no input port and cannot be chained",
                "fix_options": ["Use an intermediate or terminal layer instead of an Input source"],
            }
        if kind == "edge" and (desc.get("is_terminal") or not desc["ports"]["outputs"]):
            return {
                "committed": False,
                "graph": original_snapshot,
                "added_node_ids": [],
                "removed_edge_ids": [],
                "added_edge_ids": [],
                "patch_summary": [],
                "eval": base_eval,
                "error": f"Terminal layer '{desc['name']}' cannot be inserted mid-edge",
                "fix_options": ["Append terminal heads at the end of the graph"],
            }

        nid = _next_node_id(existing_node_ids, cid)
        defaults = {pd["name"]: pd["default"] for pd in desc.get("params", [])}
        merged_params = {**defaults, **(step.get("arch_params") or {})}
        new_node = {
            "id": nid,
            "label": desc["name"],
            "catalog_id": cid,
            "catalog_version": desc["version"],
            "arch_params": merged_params,
            "train_attrs": {},
            "derived_params": [],
            "locked_by": None,
            "frozen": False,
            "pinned_shape": None,
            "position": {
                "x": round((start_x + (idx + 1) * step_x) / 12.0) * 12.0,
                "y": round(start_y / 12.0) * 12.0,
            },
            "notes": "",
        }
        patched["nodes"].append(new_node)
        added_nodes.append(new_node)
        added_node_ids.append(nid)

        in_port = desc["ports"]["inputs"][0]["id"]
        eid = _next_edge_id(existing_edge_ids)
        patched["edges"].append({
            "id": eid,
            "from_node": prev_nid,
            "from_port": prev_out_port,
            "to_node": nid,
            "to_port": in_port,
        })
        added_edge_ids.append(eid)
        patch_summary.append(f"+ {desc['name']} ({nid}) wired {prev_nid}:{prev_out_port} -> {nid}:{in_port}")

        prev_nid = nid
        if desc["ports"]["outputs"]:
            prev_out_port = desc["ports"]["outputs"][0]["id"]
        elif idx < len(chain) - 1:
            return {
                "committed": False,
                "graph": original_snapshot,
                "added_node_ids": [],
                "removed_edge_ids": [],
                "added_edge_ids": [],
                "patch_summary": [],
                "eval": base_eval,
                "error": f"Layer '{desc['name']}' has no output ports to continue chain",
                "fix_options": ["Terminate chain at this layer"],
            }

    if kind == "edge" and to_node_id:
        eid = _next_edge_id(existing_edge_ids)
        patched["edges"].append({
            "id": eid,
            "from_node": prev_nid,
            "from_port": prev_out_port,
            "to_node": to_node_id,
            "to_port": to_port_id,
        })
        added_edge_ids.append(eid)
        patch_summary.append(f"~ Rewired {prev_nid}:{prev_out_port} -> {to_node_id}:{to_port_id} (replaced {removed_edge_ids[0]})")

    # Authoritative full-graph validation (PRD §10.4 step 2)
    new_eval = engine.evaluate(patched, task_card)
    touched_ids = set(added_node_ids)
    if to_node_id:
        touched_ids.add(to_node_id)

    relevant_errors = [
        iss for iss in new_eval.get("issues", [])
        if iss.get("severity") == "error" and (iss.get("node_id") in touched_ids or iss.get("node_id") is None)
    ]

    if relevant_errors or (base_eval.get("valid") and not new_eval.get("valid")):
        first_err = relevant_errors[0] if relevant_errors else new_eval["issues"][0]
        fixes = list(first_err.get("fixes") or [])
        if not fixes:
            fixes = ["Choose a shape-compatible layer or insert an adapter (e.g. Flatten / GlobalAvgPool2d)"]
        return {
            "committed": False,
            "graph": original_snapshot,
            "added_node_ids": [],
            "removed_edge_ids": [],
            "added_edge_ids": [],
            "patch_summary": [],
            "eval": new_eval,
            "error": f"[{first_err.get('code', 'SHAPE-001')}] {first_err.get('message', 'Validation failed')}",
            "fix_options": fixes,
        }

    # Check expected_out_shape if client pinned expectation
    if expected_out_shape and added_node_ids:
        last_nr = new_eval["nodes"].get(added_node_ids[-1])
        last_out = next(iter((last_nr or {}).get("outputs", {}).values()), None)
        actual_str = format_shape(last_out["dims"]) if last_out else ""
        if actual_str and actual_str != expected_out_shape:
            return {
                "committed": False,
                "graph": original_snapshot,
                "added_node_ids": [],
                "removed_edge_ids": [],
                "added_edge_ids": [],
                "patch_summary": [],
                "eval": new_eval,
                "error": f"Server shape {actual_str} diverged from expected ghost preview {expected_out_shape}",
                "fix_options": ["Re-run ghost suggestions after recent parameter edits"],
            }

    if budget:
        over_b, _, b_reasons = _check_budget(
            0, 0.0, int(new_eval.get("total_params", 0)), float(new_eval.get("total_flops", 0.0)), budget
        )
        if over_b:
            patch_summary.append(f"! Warning: Exceeds budget ({'; '.join(b_reasons)})")

    return {
        "committed": True,
        "graph": patched,
        "added_node_ids": added_node_ids,
        "removed_edge_ids": removed_edge_ids,
        "added_edge_ids": added_edge_ids,
        "patch_summary": patch_summary,
        "eval": new_eval,
        "error": None,
        "fix_options": [],
    }
