"""PyTorch Forward & Backward propagation probe with per-layer stats, Grad-CAM, and feature-map PNG visuals."""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from .codegen import emit_preprocess_module, emit_pytorch_module
from .db import ProjectDatabase
from .engine import IncrementalShapeEngine


def _array_to_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _render_feature_grid_b64(act: torch.Tensor, max_ch: int = 8) -> str | None:
    """Render up to max_ch normalized spatial feature maps into a compact horizontal PNG strip."""
    if act.ndim != 4 or act.shape[0] < 1 or act.shape[1] < 1 or act.shape[2] < 1 or act.shape[3] < 1:
        return None
    sample = act[0].detach().cpu().float()
    c_take = min(int(sample.shape[0]), max_ch)
    tile = 36
    gap = 3
    canvas = Image.new("RGB", (c_take * tile + max(0, c_take - 1) * gap, tile), (15, 20, 30))
    for i in range(c_take):
        ch = sample[i].numpy()
        c_min, c_max = float(ch.min()), float(ch.max())
        norm = ((ch - c_min) / max(c_max - c_min, 1e-6) * 255.0).clip(0, 255).astype(np.uint8)
        # Cyan-purple-amber false-color map for dark studio readability
        rgb = np.stack(
            [
                np.clip(norm * 0.9, 0, 255),
                np.clip(norm * 0.72 + 24, 0, 255),
                np.clip(255 - norm * 0.35, 40, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        tile_im = Image.fromarray(rgb).resize((tile, tile), Image.Resampling.NEAREST)
        canvas.paste(tile_im, (i * (tile + gap), 0))
    return _array_to_png_b64(canvas)


def _render_heatmap_overlay_b64(
    inp: torch.Tensor,
    heat_2d: np.ndarray,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    out_size: int = 160,
) -> str | None:
    """Overlay normalized 2D saliency / Grad-CAM heatmap on the RGB input image."""
    if inp.ndim != 4 or inp.shape[0] < 1 or inp.shape[1] < 1:
        return None
    x0 = inp[0].detach().cpu().float().clone()
    if x0.shape[0] >= 3 and len(mean) >= 3 and len(std) >= 3:
        m = torch.tensor(mean[:3], dtype=torch.float32).view(3, 1, 1)
        s = torch.tensor(std[:3], dtype=torch.float32).view(3, 1, 1)
        x0[:3] = x0[:3] * s + m
    x0_rgb = x0[:3] if x0.shape[0] >= 3 else x0[:1].repeat(3, 1, 1)
    rgb_np = (x0_rgb.permute(1, 2, 0).numpy().clip(0.0, 1.0) * 255.0).astype(np.float32)
    h_img, w_img = rgb_np.shape[:2]

    hm = heat_2d.astype(np.float32)
    hm_min, hm_max = float(hm.min()), float(hm.max())
    hm_norm = (hm - hm_min) / max(hm_max - hm_min, 1e-6)
    hm_im = Image.fromarray((hm_norm * 255.0).clip(0, 255).astype(np.uint8)).resize((w_img, h_img), Image.Resampling.BILINEAR)
    hm_arr = np.asarray(hm_im, dtype=np.float32) / 255.0

    # Warm orange-red heatmap tint proportional to intensity
    heat_rgb = np.stack(
        [
            np.clip(hm_arr * 255.0, 0, 255),
            np.clip((1.0 - np.abs(hm_arr - 0.5) * 2.0) * 220.0, 0, 255),
            np.clip((1.0 - hm_arr) * 180.0, 0, 255),
        ],
        axis=-1,
    )
    alpha = (0.18 + 0.55 * hm_arr)[..., None]
    blended = np.clip(rgb_np * (1.0 - alpha) + heat_rgb * alpha, 0, 255).astype(np.uint8)
    out_im = Image.fromarray(blended).resize((out_size, out_size), Image.Resampling.BILINEAR)
    return _array_to_png_b64(out_im)


def _compute_scalar_loss(logits: torch.Tensor, task: str, targets: torch.Tensor | None) -> torch.Tensor:
    if task == "semantic_segmentation" and logits.ndim == 4:
        if targets is not None and targets.ndim == 3:
            tgt = F.interpolate(targets.unsqueeze(1).float(), size=logits.shape[2:], mode="nearest").squeeze(1).long()
            tgt = tgt.clamp(0, max(logits.shape[1] - 1, 0))
        else:
            tgt = torch.zeros((logits.shape[0], logits.shape[2], logits.shape[3]), dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, tgt)
    if task == "object_detection" and logits.ndim == 4:
        return F.smooth_l1_loss(torch.sigmoid(logits[:, :4, :, :]), torch.full_like(logits[:, :4, :, :], 0.5))
    if "regression" in task:
        tgt = targets.float().reshape_as(logits) if targets is not None else torch.zeros_like(logits)
        return F.mse_loss(logits.float(), tgt)
    if logits.ndim >= 2:
        flat = logits.reshape(logits.shape[0], -1) if logits.ndim > 2 else logits
        if targets is not None and targets.ndim == 1 and targets.shape[0] == flat.shape[0]:
            tgt = targets.long().clamp(0, max(flat.shape[1] - 1, 0))
        else:
            tgt = torch.zeros((flat.shape[0],), dtype=torch.long, device=flat.device)
        return F.cross_entropy(flat, tgt)
    return logits.float().pow(2).mean()


def _load_optional_pretrained_weights(model: nn.Module, project: dict[str, Any] | None) -> int:
    if not project:
        return 0
    prov = project.get("import_provenance") or {}
    ckpt_raw = prov.get("checkpoint_path")
    kmap = prov.get("weight_key_map") or {}
    if not ckpt_raw or not kmap:
        return 0
    ckpt = Path(str(ckpt_raw))
    if not ckpt.exists():
        return 0
    from safetensors.torch import load_file as st_load

    raw_sd = st_load(str(ckpt), device="cpu")
    cur_sd = model.state_dict()
    mapped = {dst: raw_sd[src].clone() for src, dst in kmap.items() if src in raw_sd and dst in cur_sd and cur_sd[dst].shape == raw_sd[src].shape}
    if mapped:
        model.load_state_dict(mapped, strict=False)
    return len(mapped)


def _health_tag(
    *,
    finite: bool,
    grad_finite: bool,
    frozen: bool,
    zero_fraction: float,
    grad_norm: float | None,
) -> str:
    if not finite or not grad_finite:
        return "non_finite"
    if frozen:
        return "frozen"
    if grad_norm is not None:
        if not math.isfinite(grad_norm):
            return "non_finite"
        if grad_norm > 1e3:
            return "exploding"
        if grad_norm < 1e-7:
            return "vanishing"
    if zero_fraction > 0.92:
        return "dead"
    return "healthy"


def probe_forward_backward(
    db: ProjectDatabase,
    *,
    graph: dict[str, Any],
    task_card: dict[str, Any] | None = None,
    project_id: str | None = None,
    dataset_id: str | None = None,
    split: str = "val",
    sample_index: int = 0,
    batch_size: int = 2,
) -> dict[str, Any]:
    """Run one instrumented forward + backward pass on real or synthetic inputs."""
    proj = db.get_project(project_id) if project_id else None
    eff_task_card = task_card or (proj.get("task_card") if proj else None)
    eff_ds_id = dataset_id or (proj.get("dataset_id") if proj else None)
    ds = db.get_dataset(eff_ds_id) if eff_ds_id else None

    eval_res = IncrementalShapeEngine().evaluate(graph, eff_task_card)
    if not eval_res["valid"]:
        raise ValueError(f"Graph must pass L1 validation before probing propagation ({len(eval_res['issues'])} issues).")

    emitted = emit_pytorch_module(graph, task_card=eff_task_card, eval_res=eval_res)
    preprocess_src = emit_preprocess_module(
        proj.get("dataset_draft") if proj else None,
        eff_task_card,
        emitted["ir"],
        preprocess_contract=ds["preprocess"] if ds else None,
    )

    model_ns: dict[str, Any] = {}
    exec(emitted["code"], model_ns)  # noqa: S102
    prep_ns: dict[str, Any] = {}
    exec(preprocess_src, prep_ns)  # noqa: S102

    torch.manual_seed(42)
    model: nn.Module = model_ns["LayerLabModel"]()
    loaded_weights = _load_optional_pretrained_weights(model, proj)
    model.train()

    prep_cfg = prep_ns["PreprocessConfig"]()
    task = str((eff_task_card or {}).get("task") or prep_cfg.task)
    used_real_sample = False
    sample_label: Any = None
    sample_rel_path: str | None = None

    targets: torch.Tensor | None = None
    if ds is not None and ds.get("manifest"):
        splits_map = ds["manifest"].get("splits") or {}
        pool = list(splits_map.get(split) or splits_map.get("train") or [])
        if pool:
            start = min(sample_index, max(len(pool) - 1, 0))
            picked = [pool[(start + i) % len(pool)] for i in range(min(batch_size, len(pool)))]
            inputs_dict, targets = prep_ns["collate_manifest_batch"](picked, prep_cfg)
            sample_label = picked[0].get("label")
            sample_rel_path = picked[0].get("rel_path")
            used_real_sample = True
        else:
            inputs_dict, targets = prep_ns["make_synthetic_batch"](batch_size=batch_size, seed=42, config=prep_cfg)
    else:
        inputs_dict, targets = prep_ns["make_synthetic_batch"](batch_size=batch_size, seed=42, config=prep_cfg)

    for k, v in list(inputs_dict.items()):
        if v.is_floating_point():
            v = v.detach().clone().requires_grad_(True)
            inputs_dict[k] = v

    # Map node ids -> submodules and record forward/backward stats
    fwd_stats: dict[str, dict[str, Any]] = {}
    bwd_stats: dict[str, dict[str, Any]] = {}
    feature_grids: dict[str, str] = {}
    spatial_acts_and_grads: list[tuple[str, torch.Tensor, torch.Tensor | None]] = []
    last_conv_cache: dict[str, torch.Tensor] = {}
    hooks: list[Any] = []

    ir_nodes = emitted["ir"]["nodes"]
    attr_by_nid = {n["id"]: n["attr_name"] for n in ir_nodes}
    nid_by_attr = {n["attr_name"]: n["id"] for n in ir_nodes}
    frozen_by_nid = {n["id"]: bool(n.get("frozen", False)) for n in graph.get("nodes", [])}

    for nid, attr in attr_by_nid.items():
        sub = getattr(model, attr, None)
        if sub is None:
            continue

        def _make_fwd(node_id: str, cid: str):
            def _fwd_hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
                t = output[0] if isinstance(output, (tuple, list)) else output
                if not isinstance(t, torch.Tensor):
                    return
                det = t.detach().float()
                finite = bool(torch.isfinite(det).all().item())
                zero_frac = float((det.abs() < 1e-6).float().mean().item()) if det.numel() > 0 else 0.0
                fwd_stats[node_id] = {
                    "out_shape": list(t.shape),
                    "mean": round(float(det.mean().item()), 6) if finite and det.numel() else 0.0,
                    "std": round(float(det.std().item()), 6) if finite and det.numel() > 1 else 0.0,
                    "min": round(float(det.min().item()), 6) if finite and det.numel() else 0.0,
                    "max": round(float(det.max().item()), 6) if finite and det.numel() else 0.0,
                    "l2_norm": round(float(torch.linalg.vector_norm(det).item()), 6) if finite and det.numel() else 0.0,
                    "zero_fraction": round(zero_frac, 4),
                    "finite": finite,
                }
                if det.ndim == 4 and len(feature_grids) < 12 and cid not in ("input_image",):
                    grid_b64 = _render_feature_grid_b64(det)
                    if grid_b64:
                        feature_grids[node_id] = grid_b64
                if det.ndim == 4 and t.requires_grad and cid not in ("input_image",):
                    last_conv_cache[node_id] = det
                    t.retain_grad()

                    def _save_grad(g: torch.Tensor, _nid: str = node_id) -> None:
                        spatial_acts_and_grads.append((_nid, last_conv_cache[_nid], g.detach().float()))

                    t.register_hook(_save_grad)

            return _fwd_hook

        def _make_bwd(node_id: str):
            def _bwd_hook(_mod: nn.Module, _grad_in: Any, grad_out: Any) -> None:
                g = grad_out[0] if isinstance(grad_out, (tuple, list)) and grad_out else grad_out
                if not isinstance(g, torch.Tensor):
                    return
                det = g.detach().float()
                finite = bool(torch.isfinite(det).all().item())
                bwd_stats[node_id] = {
                    "grad_shape": list(det.shape),
                    "grad_l2_norm": round(float(torch.linalg.vector_norm(det).item()), 6) if finite and det.numel() else 0.0,
                    "grad_mean": round(float(det.abs().mean().item()), 6) if finite and det.numel() else 0.0,
                    "grad_max": round(float(det.abs().max().item()), 6) if finite and det.numel() else 0.0,
                    "finite": finite,
                }

            return _bwd_hook

        cid_val = next((n["catalog_id"] for n in ir_nodes if n["id"] == nid), "")
        hooks.append(sub.register_forward_hook(_make_fwd(nid, cid_val)))
        hooks.append(sub.register_full_backward_hook(_make_bwd(nid)))

    try:
        out = model(**inputs_dict)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        loss = _compute_scalar_loss(logits, task, targets)
        model.zero_grad(set_to_none=True)
        loss.backward()
    finally:
        for h in hooks:
            h.remove()

    # Collect per-module parameter grad norms
    param_grads: dict[str, float] = {}
    for pname, pt in model.named_parameters():
        if pt.grad is None:
            continue
        top_attr = pname.split(".")[0]
        nid = nid_by_attr.get(top_attr)
        if nid:
            param_grads[nid] = param_grads.get(nid, 0.0) + float(torch.linalg.vector_norm(pt.grad.detach().float()).item() ** 2)
    param_grads = {k: round(math.sqrt(v), 6) for k, v in param_grads.items()}

    # Build Grad-CAM / input saliency overlay for vision inputs
    first_in_key = next(iter(inputs_dict), None)
    first_in = inputs_dict[first_in_key] if first_in_key else None
    saliency_b64: str | None = None
    gradcam_b64: str | None = None
    gradcam_node_id: str | None = None
    if first_in is not None and first_in.ndim == 4:
        if first_in.grad is not None:
            sal_map = first_in.grad[0].detach().abs().sum(dim=0).cpu().numpy()
            saliency_b64 = _render_heatmap_overlay_b64(first_in, sal_map, prep_cfg.mean, prep_cfg.std)
        if spatial_acts_and_grads:
            gc_nid, gc_act, gc_grad = spatial_acts_and_grads[-1]
            if gc_grad is not None and gc_act.ndim == 4 and gc_grad.ndim == 4:
                weights = gc_grad[0].mean(dim=(1, 2), keepdim=True)
                cam = torch.relu((weights * gc_act[0]).sum(dim=0)).cpu().numpy()
                gradcam_b64 = _render_heatmap_overlay_b64(first_in, cam, prep_cfg.mean, prep_cfg.std)
                gradcam_node_id = gc_nid

    # Assemble per-node report in topological order
    node_reports: list[dict[str, Any]] = []
    health_counts: dict[str, int] = {"healthy": 0, "vanishing": 0, "exploding": 0, "dead": 0, "non_finite": 0, "frozen": 0}
    for n in ir_nodes:
        nid = n["id"]
        f_stat = fwd_stats.get(nid, {"out_shape": [], "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "l2_norm": 0.0, "zero_fraction": 0.0, "finite": True})
        b_stat = bwd_stats.get(nid, {"grad_shape": [], "grad_l2_norm": None, "grad_mean": None, "grad_max": None, "finite": True})
        gnorm = b_stat.get("grad_l2_norm")
        p_gnorm = param_grads.get(nid)
        eff_gnorm = gnorm if gnorm is not None else p_gnorm
        health = _health_tag(
            finite=bool(f_stat.get("finite", True)),
            grad_finite=bool(b_stat.get("finite", True)),
            frozen=frozen_by_nid.get(nid, False),
            zero_fraction=float(f_stat.get("zero_fraction", 0.0)),
            grad_norm=eff_gnorm,
        )
        health_counts[health] = health_counts.get(health, 0) + 1
        node_reports.append({
            "node_id": nid,
            "label": next((gn.get("label") or gn["catalog_id"] for gn in graph.get("nodes", []) if gn["id"] == nid), nid),
            "catalog_id": n["catalog_id"],
            "attr_name": n["attr_name"],
            "forward": f_stat,
            "backward": {
                **b_stat,
                "param_grad_norm": p_gnorm,
            },
            "health": health,
            "feature_grid_b64": feature_grids.get(nid),
        })

    # Prediction summary
    pred_summary: dict[str, Any] = {"task": task}
    if "regression" in task:
        pred_summary["predicted_value"] = round(float(logits.detach().reshape(-1)[0].item()), 5)
    elif logits.ndim == 2:
        probs = torch.softmax(logits[0].detach().float(), dim=0).cpu().tolist()
        best_i = int(max(range(len(probs)), key=lambda i: probs[i]))
        cname = prep_cfg.class_names[best_i] if best_i < len(prep_cfg.class_names) else f"class_{best_i}"
        pred_summary["predicted_class"] = cname
        pred_summary["confidence"] = round(float(probs[best_i]), 4)
        pred_summary["top_probs"] = [
            {"label": prep_cfg.class_names[i] if i < len(prep_cfg.class_names) else f"class_{i}", "prob": round(float(probs[i]), 4)}
            for i in sorted(range(len(probs)), key=lambda idx: -probs[idx])[:5]
        ]
    else:
        pred_summary["output_shape"] = list(logits.shape)

    return {
        "task": task,
        "loss_value": round(float(loss.detach().cpu().item()), 6),
        "used_real_sample": used_real_sample,
        "sample_label": sample_label,
        "sample_rel_path": sample_rel_path,
        "loaded_pretrained_tensors": loaded_weights,
        "topo_order": [n["id"] for n in ir_nodes],
        "health_summary": health_counts,
        "prediction": pred_summary,
        "saliency_overlay_b64": saliency_b64,
        "gradcam_overlay_b64": gradcam_b64,
        "gradcam_node_id": gradcam_node_id,
        "nodes": node_reports,
    }
