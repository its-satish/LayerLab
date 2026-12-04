from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import sys
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .codegen import emit_preprocess_module, emit_pytorch_module
from .db import ProjectDatabase
from .diagnostics import collect_diagnostics
from .engine import IncrementalShapeEngine
from .evaluation import (
    evaluate_classification,
    evaluate_detection,
    evaluate_regression,
    evaluate_segmentation,
)
from .importer import apply_finetune_preset
from .validation import run_validation_ladder


def estimate_vram_mb(
    graph: dict[str, Any],
    task_card: dict[str, Any] | None,
    batch_size: int = 16,
    amp: bool = True,
) -> dict[str, Any]:
    """Estimate training VRAM footprint and safe suggested batch size (PRD FR-M11-02)."""
    ev = IncrementalShapeEngine().evaluate(graph, task_card)
    params = int(ev.get("total_params", 0))
    # 4 bytes weights + 4 bytes grads + 8 bytes AdamW moments = 16 bytes/param
    param_mb = (params * 16) / (1024 * 1024)
    bytes_per_elem = 2.0 if amp else 4.0
    act_elems = 0
    for node_ev in ev.get("nodes", {}).values():
        for spec in node_ev.get("outputs", {}).values():
            prod = 1
            for d in spec.get("dims", []):
                if isinstance(d, dict) and d.get("kind") == "const":
                    prod *= max(int(d["value"]), 1)
                elif isinstance(d, int) and d > 0:
                    prod *= d
            act_elems += prod
    act_mb = (act_elems * batch_size * bytes_per_elem * 2.0) / (1024 * 1024)
    total_mb = round(param_mb + act_mb + 128.0, 2)  # +128 MiB framework workspace
    diag = collect_diagnostics()
    free_vram_mb = 0.0
    if diag.get("gpus"):
        free_vram_mb = max(g.get("vram_total_mb", 0.0) for g in diag["gpus"])
    budget_mb = free_vram_mb * 0.85 if free_vram_mb > 0 else 4096.0
    suggested_bs = batch_size
    if total_mb > budget_mb and act_mb > 0:
        ratio = max((budget_mb - param_mb - 128.0) / max(act_mb / max(batch_size, 1), 0.1), 1.0)
        suggested_bs = max(1, 2 ** math.floor(math.log2(ratio)))
    return {
        "estimated_vram_mb": total_mb,
        "param_memory_mb": round(param_mb, 2),
        "activation_memory_mb": round(act_mb, 2),
        "device_budget_mb": round(budget_mb, 1),
        "suggested_batch_size": min(batch_size, suggested_bs),
        "over_budget": total_mb > budget_mb,
    }


def _assign_windows_job(pid: int) -> int | None:
    """Attach worker subprocess to a Windows Job Object with KILL_ON_JOB_CLOSE (FR-M11-03)."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        proc_handle = kernel32.OpenProcess(0x1F0FFF, False, pid)
        if proc_handle:
            kernel32.AssignProcessToJobObject(job, proc_handle)
            kernel32.CloseHandle(proc_handle)
        return int(job)
    except OSError:
        return None


def _kill_process_tree(pid: int | None, job_handle: int | None = None) -> None:
    if os.name == "nt":
        if job_handle:
            try:
                import ctypes
                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(job_handle))
            except OSError:
                return
        if pid:
            try:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, check=False)
            except OSError:
                return
    elif pid:
        import signal
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except OSError:
            return


_TRAIN_WORKER_SCRIPT = r'''
import base64, io, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

artifact_dir = Path(sys.argv[1])
sys.path.insert(0, str(artifact_dir))

from model import LayerLabModel
from preprocess import PreprocessConfig, collate_manifest_batch

cfg = json.loads((artifact_dir / "run_config.json").read_text(encoding="utf-8"))
manifest = json.loads((artifact_dir / "manifest_snapshot.json").read_text(encoding="utf-8"))
ir_meta = json.loads((artifact_dir / "ir_nodes.json").read_text(encoding="utf-8")) if (artifact_dir / "ir_nodes.json").exists() else {"nodes": [], "topo_order": []}

seed = int(cfg.get("seed", 42))
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
if cfg.get("determinism", True):
    torch.use_deterministic_algorithms(True, warn_only=True)

req_device = cfg.get("device", "auto")
if req_device == "auto":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
else:
    device = torch.device(req_device if (req_device == "cpu" or torch.cuda.is_available()) else "cpu")

prep_cfg = PreprocessConfig()
is_reg = "regression" in prep_cfg.task
is_seg = prep_cfg.task == "semantic_segmentation"
is_det = prep_cfg.task == "object_detection"
train_items = list(manifest["splits"]["train"])
val_items = list(manifest["splits"]["val"]) or list(manifest["splits"]["train"][:max(1, len(train_items) // 4)])

def emit(ev):
    print(json.dumps(ev), flush=True)

def build_criterion():
    if is_reg:
        return nn.HuberLoss() if cfg.get("loss") == "huber" else nn.MSELoss()
    if is_seg:
        def seg_loss(logits, targets):
            tgt = targets
            if logits.ndim == 4 and targets.shape[1:] != logits.shape[2:]:
                tgt = F.interpolate(targets.unsqueeze(1).float(), size=logits.shape[2:], mode="nearest").squeeze(1).long()
            tgt = tgt.clamp(0, max(logits.shape[1] - 1, 0))
            ce = F.cross_entropy(logits, tgt)
            probs = torch.softmax(logits, dim=1)
            onehot = F.one_hot(tgt, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
            inter = (probs * onehot).sum(dim=(0, 2, 3))
            denom = (probs + onehot).sum(dim=(0, 2, 3)) + 1e-6
            dice = 1.0 - ((2.0 * inter + 1e-6) / denom).mean()
            return ce + 0.5 * dice
        return seg_loss
    if is_det:
        def _ciou_loss(pred_cx, pred_cy, pred_bw, pred_bh, tgt_cx, tgt_cy, tgt_bw, tgt_bh):
            px1, py1 = pred_cx - 0.5 * pred_bw, pred_cy - 0.5 * pred_bh
            px2, py2 = pred_cx + 0.5 * pred_bw, pred_cy + 0.5 * pred_bh
            gx1, gy1 = tgt_cx - 0.5 * tgt_bw, tgt_cy - 0.5 * tgt_bh
            gx2, gy2 = tgt_cx + 0.5 * tgt_bw, tgt_cy + 0.5 * tgt_bh

            ix1, iy1 = torch.maximum(px1, gx1), torch.maximum(py1, gy1)
            ix2, iy2 = torch.minimum(px2, gx2), torch.minimum(py2, gy2)
            inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
            area_p = pred_bw.clamp(min=1e-6) * pred_bh.clamp(min=1e-6)
            area_g = tgt_bw.clamp(min=1e-6) * tgt_bh.clamp(min=1e-6)
            union = area_p + area_g - inter + 1e-6
            iou = inter / union

            cx1, cy1 = torch.minimum(px1, gx1), torch.minimum(py1, gy1)
            cx2, cy2 = torch.maximum(px2, gx2), torch.maximum(py2, gy2)
            c2 = (cx2 - cx1).pow(2) + (cy2 - cy1).pow(2) + 1e-6
            rho2 = (pred_cx - tgt_cx).pow(2) + (pred_cy - tgt_cy).pow(2)
            v = (4.0 / (math.pi ** 2)) * torch.pow(torch.atan(tgt_bw / (tgt_bh + 1e-6)) - torch.atan(pred_bw / (pred_bh + 1e-6)), 2)
            with torch.no_grad():
                alpha = v / (1.0 - iou + v + 1e-6)
            return (1.0 - iou + rho2 / c2 + alpha * v).clamp(min=0.0, max=4.0)

        def det_loss(logits, targets):
            if logits.ndim != 4:
                return F.mse_loss(logits.float(), torch.zeros_like(logits.float()))
            bsz, ch, gh, gw = logits.shape
            n_cls = max(prep_cfg.num_classes, 1)
            stride_ch = min(ch, 4 + n_cls)
            total = logits.sum() * 0.0
            valid_n = 0
            for b in range(bsz):
                for box in targets[b]:
                    if box[2] <= 0 or box[3] <= 0:
                        continue
                    gx = int(min(gw - 1, max(0, float(box[0]) * gw)))
                    gy = int(min(gh - 1, max(0, float(box[1]) * gh)))
                    pred_cx = (gx + torch.sigmoid(logits[b, 0, gy, gx])) / max(gw, 1)
                    pred_cy = (gy + torch.sigmoid(logits[b, 1, gy, gx])) / max(gh, 1)
                    pred_bw = torch.sigmoid(logits[b, 2, gy, gx]).clamp(min=1e-3, max=1.0)
                    pred_bh = torch.sigmoid(logits[b, 3, gy, gx]).clamp(min=1e-3, max=1.0)
                    tgt_cx = box[0].clamp(0.0, 1.0)
                    tgt_cy = box[1].clamp(0.0, 1.0)
                    tgt_bw = box[2].clamp(min=1e-3, max=1.0)
                    tgt_bh = box[3].clamp(min=1e-3, max=1.0)
                    total = total + _ciou_loss(pred_cx, pred_cy, pred_bw, pred_bh, tgt_cx, tgt_cy, tgt_bw, tgt_bh)
                    if stride_ch > 4:
                        cls_tgt = int(box[4].item()) % (stride_ch - 4)
                        total = total + F.cross_entropy(logits[b, 4:stride_ch, gy, gx].unsqueeze(0), torch.tensor([cls_tgt], device=logits.device))
                    valid_n += 1
            return total / max(valid_n, 1)
        return det_loss
    imb = cfg.get("imbalance_mode", "none")
    weight_tensor = None
    if imb == "class_weights" and train_items:
        counts = [0] * max(prep_cfg.num_classes, 1)
        for it in train_items:
            idx = int(it["label_idx"])
            if 0 <= idx < len(counts):
                counts[idx] += 1
        total = sum(counts)
        weights = [total / max(len(counts) * c, 1) for c in counts]
        weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    smoothing = 0.1 if imb == "label_smoothing" else 0.0
    ce = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=smoothing)
    if imb == "focal":
        def focal_loss(logits, targets):
            ce_loss = F.cross_entropy(logits, targets, weight=weight_tensor, reduction="none")
            pt = torch.exp(-ce_loss)
            return ((1.0 - pt) ** 2.0 * ce_loss).mean()
        return focal_loss
    return ce

epochs = max(1, int(cfg.get("epochs", 4)))
batch_size = max(1, int(cfg.get("batch_size", 16)))
grad_accum = max(1, int(cfg.get("grad_accum", 1)))
lr = float(cfg.get("lr", 1e-3))
weight_decay = float(cfg.get("weight_decay", 0.01))
simulate_oom_left = 1 if cfg.get("simulate_oom", False) else 0
patience = int(cfg.get("early_stop_patience", 5))

emit({"type": "status", "status": "running", "device": str(device), "train_count": len(train_items), "val_count": len(val_items)})

def build_model_and_opt(eff_bs):
    torch.manual_seed(seed)
    m = LayerLabModel().to(device)
    pre_spec_path = artifact_dir / "pretrained_spec.json"
    if pre_spec_path.exists():
        from safetensors.torch import load_file as st_load
        pspec = json.loads(pre_spec_path.read_text(encoding="utf-8"))
        ckpt = Path(pspec.get("checkpoint_path", ""))
        kmap = pspec.get("weight_key_map") or {}
        if ckpt.exists() and kmap:
            raw_sd = st_load(str(ckpt), device="cpu")
            cur_sd = m.state_dict()
            loaded_sd = {}
            for src_k, dst_k in kmap.items():
                if src_k not in raw_sd:
                    continue
                t = raw_sd[src_k]
                if dst_k in cur_sd and cur_sd[dst_k].shape == t.shape:
                    loaded_sd[dst_k] = t.clone()
                else:
                    # Remap standard Linear / MHA keys into LoRA-wrapped targets
                    parts = dst_k.split(".")
                    attr = parts[0]
                    sub = ".".join(parts[1:])
                    alt_k = f"{attr}.base.{sub}"
                    if alt_k in cur_sd and cur_sd[alt_k].shape == t.shape:
                        loaded_sd[alt_k] = t.clone()
                    elif sub == "mha.in_proj_weight" and f"{attr}.q_proj.base.weight" in cur_sd:
                        d3 = t.shape[0] // 3
                        loaded_sd[f"{attr}.q_proj.base.weight"] = t[:d3].clone()
                        loaded_sd[f"{attr}.k_proj.weight"] = t[d3 : 2 * d3].clone()
                        loaded_sd[f"{attr}.v_proj.base.weight"] = t[2 * d3 :].clone()
                    elif sub == "mha.in_proj_bias" and f"{attr}.q_proj.base.bias" in cur_sd:
                        d3 = t.shape[0] // 3
                        loaded_sd[f"{attr}.q_proj.base.bias"] = t[:d3].clone()
                        loaded_sd[f"{attr}.k_proj.bias"] = t[d3 : 2 * d3].clone()
                        loaded_sd[f"{attr}.v_proj.base.bias"] = t[2 * d3 :].clone()
                    elif sub == "mha.out_proj.weight" and f"{attr}.out_proj.base.weight" in cur_sd:
                        loaded_sd[f"{attr}.out_proj.base.weight"] = t.clone()
                    elif sub == "mha.out_proj.bias" and f"{attr}.out_proj.base.bias" in cur_sd:
                        loaded_sd[f"{attr}.out_proj.base.bias"] = t.clone()
            if loaded_sd:
                m.load_state_dict(loaded_sd, strict=False)
                m.to(device)
                emit({"type": "log", "message": f"Loaded {len(loaded_sd)} pretrained tensors from {ckpt.name}."})

    head_attrs = set(cfg.get("head_attrs") or [])
    bb_lr = cfg.get("backbone_lr")
    hd_lr = cfg.get("head_lr")
    opt_name = cfg.get("optimizer", "adamw").lower()

    if bb_lr is not None or hd_lr is not None:
        bb_params, hd_params = [], []
        for pname, ptensor in m.named_parameters():
            if not ptensor.requires_grad:
                continue
            top_attr = pname.split(".")[0]
            if top_attr in head_attrs:
                hd_params.append(ptensor)
            else:
                bb_params.append(ptensor)
        param_groups = []
        if bb_params:
            param_groups.append({"params": bb_params, "lr": float(bb_lr or lr)})
        if hd_params:
            param_groups.append({"params": hd_params, "lr": float(hd_lr or lr)})
        opt_target = param_groups
    else:
        trainable = [p for p in m.parameters() if p.requires_grad]
        opt_target = trainable if trainable else []

    if not opt_target:
        opt = None
    elif opt_name == "sgd":
        opt = torch.optim.SGD(opt_target, lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif opt_name == "adam":
        opt = torch.optim.Adam(opt_target, lr=lr, weight_decay=weight_decay)
    else:
        opt = torch.optim.AdamW(opt_target, lr=lr, weight_decay=weight_decay)
    sched_name = cfg.get("scheduler", "cosine").lower()
    steps_per_ep = max(1, math.ceil(len(train_items) / eff_bs))
    total_steps = max(1, epochs * steps_per_ep)
    if opt is None or sched_name == "constant":
        sched = None
    elif sched_name == "linear":
        sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.1, total_iters=total_steps)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    return m, opt, sched

criterion = build_criterion()

def _snap_img_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

def _snap_feature_grid_b64(act: torch.Tensor, max_ch: int = 8) -> str | None:
    if act.ndim != 4 or act.shape[0] < 1 or act.shape[1] < 1 or act.shape[2] < 1 or act.shape[3] < 1:
        return None
    sample = act[0].detach().cpu().float()
    c_take = min(int(sample.shape[0]), max_ch)
    tile, gap = 36, 3
    canvas = Image.new("RGB", (c_take * tile + max(0, c_take - 1) * gap, tile), (15, 20, 30))
    for i in range(c_take):
        ch = sample[i].numpy()
        c_min, c_max = float(ch.min()), float(ch.max())
        norm = ((ch - c_min) / max(c_max - c_min, 1e-6) * 255.0).clip(0, 255).astype(np.uint8)
        rgb = np.stack([np.clip(norm * 0.9, 0, 255), np.clip(norm * 0.72 + 24, 0, 255), np.clip(255 - norm * 0.35, 40, 255)], axis=-1).astype(np.uint8)
        canvas.paste(Image.fromarray(rgb).resize((tile, tile), Image.Resampling.NEAREST), (i * (tile + gap), 0))
    return _snap_img_b64(canvas)

def _snap_heatmap_b64(inp: torch.Tensor, heat_2d: np.ndarray, mean: tuple[float, ...], std: tuple[float, ...], out_size: int = 160) -> str | None:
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
    hm_norm = (hm - float(hm.min())) / max(float(hm.max()) - float(hm.min()), 1e-6)
    hm_arr = np.asarray(Image.fromarray((hm_norm * 255.0).clip(0, 255).astype(np.uint8)).resize((w_img, h_img), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    heat_rgb = np.stack([np.clip(hm_arr * 255.0, 0, 255), np.clip((1.0 - np.abs(hm_arr - 0.5) * 2.0) * 220.0, 0, 255), np.clip((1.0 - hm_arr) * 180.0, 0, 255)], axis=-1)
    alpha = (0.18 + 0.55 * hm_arr)[..., None]
    blended = np.clip(rgb_np * (1.0 - alpha) + heat_rgb * alpha, 0, 255).astype(np.uint8)
    return _snap_img_b64(Image.fromarray(blended).resize((out_size, out_size), Image.Resampling.BILINEAR))

def _weight_l2_by_nid(m: nn.Module, nid_by_attr: dict[str, str]) -> dict[str, float]:
    acc: dict[str, float] = {}
    with torch.no_grad():
        for pname, pt in m.named_parameters():
            nid = nid_by_attr.get(pname.split(".")[0])
            if nid:
                d = pt.detach().float()
                acc[nid] = acc.get(nid, 0.0) + float((d * d).sum().item())
    return {k: round(math.sqrt(v), 6) for k, v in acc.items()}

def _snap_health(finite: bool, grad_finite: bool, frozen: bool, zero_frac: float, gnorm: float | None) -> str:
    if not finite or not grad_finite:
        return "non_finite"
    if frozen:
        return "frozen"
    if gnorm is not None:
        if not math.isfinite(gnorm):
            return "non_finite"
        if gnorm > 1e3:
            return "exploding"
        if gnorm < 1e-7:
            return "vanishing"
    if zero_frac > 0.92:
        return "dead"
    return "healthy"

global_step = 0
best_val_loss = float("inf")
bad_epochs = 0
oom_recoveries = []
final_val_logits = []
final_val_targets = []
best_state_dict = None

while True:
    try:
        model, optimizer, scheduler = build_model_and_opt(batch_size)
        rng_np = np.random.default_rng(seed)
        best_val_loss = float("inf")
        bad_epochs = 0
        global_step = 0

        for ep in range(1, epochs + 1):
            model.train()
            order = np.arange(len(train_items))
            rng_np.shuffle(order)
            t_ep = time.perf_counter()
            ep_loss = 0.0
            ep_batches = 0
            if optimizer:
                optimizer.zero_grad()

            ir_node_list = ir_meta.get("nodes") or []
            topo_order = ir_meta.get("topo_order") or [n["id"] for n in ir_node_list]
            attr_by_nid = {n["id"]: n["attr_name"] for n in ir_node_list}
            nid_by_attr = {n["attr_name"]: n["id"] for n in ir_node_list}
            frozen_by_nid = {n["id"]: bool(n.get("frozen", False)) for n in ir_node_list}
            prev_w_norms = _weight_l2_by_nid(model, nid_by_attr) if ir_node_list else {}
            snap_fwd: dict[str, dict] = {}
            snap_bwd: dict[str, dict] = {}
            snap_param_grads: dict[str, float] = {}
            total_batches = max(1, math.ceil(len(order) / batch_size))
            if topo_order:
                emit({"type": "train_phase", "phase": "forward", "epoch": ep, "step": global_step, "topo_order": topo_order})

            for b_idx, start in enumerate(range(0, len(order), batch_size)):
                if simulate_oom_left > 0:
                    simulate_oom_left -= 1
                    raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB (simulated OOM test)")

                is_snap_batch = bool(ir_node_list) and (b_idx == total_batches - 1)
                snap_hooks = []
                if is_snap_batch:
                    for n_meta in ir_node_list:
                        nid = n_meta["id"]
                        sub = getattr(model, n_meta["attr_name"], None)
                        if sub is None:
                            continue
                        def _mk_f(_nid: str):
                            def _fh(_m, _i, out):
                                t = out[0] if isinstance(out, (tuple, list)) else out
                                if not isinstance(t, torch.Tensor):
                                    return
                                det = t.detach().float()
                                fin = bool(torch.isfinite(det).all().item())
                                zf = float((det.abs() < 1e-6).float().mean().item()) if det.numel() else 0.0
                                snap_fwd[_nid] = {
                                    "out_shape": list(t.shape),
                                    "mean": round(float(det.mean().item()), 6) if fin and det.numel() else 0.0,
                                    "std": round(float(det.std().item()), 6) if fin and det.numel() > 1 else 0.0,
                                    "min": round(float(det.min().item()), 6) if fin and det.numel() else 0.0,
                                    "max": round(float(det.max().item()), 6) if fin and det.numel() else 0.0,
                                    "l2_norm": round(float(torch.linalg.vector_norm(det).item()), 6) if fin and det.numel() else 0.0,
                                    "zero_fraction": round(zf, 4),
                                    "finite": fin,
                                }
                            return _fh
                        def _mk_b(_nid: str):
                            def _bh(_m, _gi, gout):
                                g = gout[0] if isinstance(gout, (tuple, list)) and gout else gout
                                if not isinstance(g, torch.Tensor):
                                    return
                                det = g.detach().float()
                                fin = bool(torch.isfinite(det).all().item())
                                snap_bwd[_nid] = {
                                    "grad_shape": list(det.shape),
                                    "grad_l2_norm": round(float(torch.linalg.vector_norm(det).item()), 6) if fin and det.numel() else 0.0,
                                    "grad_mean": round(float(det.abs().mean().item()), 6) if fin and det.numel() else 0.0,
                                    "grad_max": round(float(det.abs().max().item()), 6) if fin and det.numel() else 0.0,
                                    "finite": fin,
                                }
                            return _bh
                        snap_hooks.append(sub.register_forward_hook(_mk_f(nid)))
                        snap_hooks.append(sub.register_full_backward_hook(_mk_b(nid)))

                batch_ids = order[start : start + batch_size]
                batch_recs = [train_items[int(i)] for i in batch_ids]
                in_dict, targets = collate_manifest_batch(batch_recs, prep_cfg)
                in_dict = {k: v.to(device) for k, v in in_dict.items()}
                targets = targets.to(device)

                try:
                    out = model(**in_dict)
                    logits = out[0] if isinstance(out, (tuple, list)) else out
                    loss = criterion(logits, targets)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss detected at epoch {ep} step {global_step}")

                    scaled = loss / grad_accum
                    if optimizer:
                        if is_snap_batch and topo_order:
                            emit({"type": "train_phase", "phase": "backward", "epoch": ep, "step": global_step, "topo_order": topo_order})
                        scaled.backward()
                        if is_snap_batch:
                            pg_acc: dict[str, float] = {}
                            for pname, pt in model.named_parameters():
                                if pt.grad is None:
                                    continue
                                nid = nid_by_attr.get(pname.split(".")[0])
                                if nid:
                                    gdet = pt.grad.detach().float()
                                    if torch.isfinite(gdet).all():
                                        pg_acc[nid] = pg_acc.get(nid, 0.0) + float((gdet * gdet).sum().item())
                            snap_param_grads = {k: round(math.sqrt(v), 6) for k, v in pg_acc.items()}
                        if ((b_idx + 1) % grad_accum == 0) or (start + batch_size >= len(order)):
                            optimizer.step()
                            optimizer.zero_grad()
                            if scheduler:
                                scheduler.step()
                finally:
                    for _h in snap_hooks:
                        _h.remove()

                ep_loss += float(loss.detach().cpu().item())
                ep_batches += 1
                global_step += 1

            ep_sec = max(time.perf_counter() - t_ep, 1e-4)
            train_loss = ep_loss / max(ep_batches, 1)
            throughput = len(train_items) / ep_sec
            cur_lr = float(optimizer.param_groups[0]["lr"]) if optimizer else lr

            # Validation pass
            if topo_order:
                emit({"type": "train_phase", "phase": "val_forward", "epoch": ep, "step": global_step, "topo_order": topo_order})
            model.eval()
            val_loss_sum = 0.0
            val_batches = 0
            ep_logits = []
            ep_targets = []
            with torch.no_grad():
                for start in range(0, len(val_items), batch_size):
                    recs = val_items[start : start + batch_size]
                    in_dict, targets = collate_manifest_batch(recs, prep_cfg)
                    in_dict = {k: v.to(device) for k, v in in_dict.items()}
                    targets = targets.to(device)
                    out = model(**in_dict)
                    logits = out[0] if isinstance(out, (tuple, list)) else out
                    vloss = criterion(logits, targets)
                    val_loss_sum += float(vloss.detach().cpu().item())
                    val_batches += 1
                    if len(ep_logits) < (64 if (is_seg or is_det) else 50000):
                        ep_logits.extend(logits.detach().cpu().tolist())
                        ep_targets.extend(targets.detach().cpu().tolist())

            val_loss = val_loss_sum / max(val_batches, 1)
            if is_reg:
                p_arr = np.asarray(ep_logits, dtype=np.float64).reshape(-1)
                t_arr = np.asarray(ep_targets, dtype=np.float64).reshape(-1)
                val_primary = math.sqrt(float(np.mean((p_arr - t_arr) ** 2))) if len(t_arr) else 0.0
                metric_name = "rmse"
            elif is_seg:
                l_arr = np.asarray(ep_logits, dtype=np.float32)
                t_arr = np.asarray(ep_targets, dtype=np.int64)
                p_mask = np.argmax(l_arr, axis=1)
                if p_mask.shape != t_arr.shape:
                    ys_i = np.linspace(0, max(t_arr.shape[1] - 1, 0), p_mask.shape[1]).astype(np.int64)
                    xs_i = np.linspace(0, max(t_arr.shape[2] - 1, 0), p_mask.shape[2]).astype(np.int64)
                    t_arr = t_arr[:, ys_i][:, :, xs_i]
                t_arr = np.clip(t_arr, 0, max(l_arr.shape[1] - 1, 0))
                val_primary = float(np.mean(p_mask == t_arr)) if t_arr.size else 0.0
                metric_name = "pixel_acc"
            elif is_det:
                val_primary = float(max(0.0, 1.0 - min(val_loss, 1.0)))
                metric_name = "det_score"
            else:
                p_idx = np.argmax(np.asarray(ep_logits, dtype=np.float64), axis=1)
                t_idx = np.asarray(ep_targets, dtype=np.int64)
                val_primary = float(np.mean(p_idx == t_idx)) if len(t_idx) else 0.0
                metric_name = "accuracy"

            eta_sec = round((epochs - ep) * ep_sec, 2)
            emit({
                "type": "metric",
                "epoch": ep,
                "step": global_step,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_metric_name": metric_name,
                "val_metric": round(val_primary, 6),
                "lr": round(cur_lr, 8),
                "throughput": round(throughput, 2),
                "eta_sec": eta_sec,
            })

            # Emit per-epoch live propagation snapshot (feature maps, Grad-CAM, weight deltas & grad norms)
            if ir_node_list:
                cur_w_norms = _weight_l2_by_nid(model, nid_by_attr)
                ref_pool = val_items if val_items else train_items
                snap_grids = {}
                snap_gradcam = None
                snap_gradcam_nid = None
                snap_saliency = None
                ref_rec = ref_pool[0] if ref_pool else None
                snap_logits = None
                if ref_rec is not None:
                    vis_hooks = []
                    vis_conv = []
                    try:
                        model.train()
                        model.zero_grad(set_to_none=True)
                        v_in, v_tgt = collate_manifest_batch([ref_rec], prep_cfg)
                        v_in = {k: (v.to(device).detach().clone().requires_grad_(True) if v.is_floating_point() else v.to(device)) for k, v in v_in.items()}
                        v_tgt = v_tgt.to(device)
                        for n_meta in ir_node_list:
                            nid, cid_val = n_meta["id"], n_meta["catalog_id"]
                            sub = getattr(model, n_meta["attr_name"], None)
                            if sub is None or cid_val.startswith("input_"):
                                continue
                            def _mk_vf(_nid: str):
                                def _vfh(_m, _i, out):
                                    t = out[0] if isinstance(out, (tuple, list)) else out
                                    if isinstance(t, torch.Tensor) and t.ndim == 4:
                                        if len(snap_grids) < 10:
                                            g64 = _snap_feature_grid_b64(t)
                                            if g64:
                                                snap_grids[_nid] = g64
                                        if t.requires_grad:
                                            det = t.detach().float()
                                            t.retain_grad()
                                            def _sg(g, __nid=_nid, __act=det):
                                                vis_conv.append((__nid, __act, g.detach().float()))
                                            t.register_hook(_sg)
                                return _vfh
                            vis_hooks.append(sub.register_forward_hook(_mk_vf(nid)))
                        v_out = model(**v_in)
                        v_logits = v_out[0] if isinstance(v_out, (tuple, list)) else v_out
                        snap_logits = v_logits.detach().cpu()
                        v_loss = criterion(v_logits, v_tgt)
                        v_loss.backward()
                        first_in = next(iter(v_in.values()), None)
                        if first_in is not None and first_in.ndim == 4:
                            mean_t = getattr(prep_cfg, "mean", (0.485, 0.456, 0.406))
                            std_t = getattr(prep_cfg, "std", (0.229, 0.224, 0.225))
                            if first_in.grad is not None:
                                snap_saliency = _snap_heatmap_b64(first_in.cpu(), first_in.grad[0].detach().abs().sum(dim=0).cpu().numpy(), mean_t, std_t)
                            if vis_conv:
                                gnid, gact, ggrad = vis_conv[-1]
                                w = ggrad[0].mean(dim=(1, 2), keepdim=True)
                                cam = torch.relu((w * gact[0].cpu()).sum(dim=0)).numpy()
                                snap_gradcam = _snap_heatmap_b64(first_in.cpu(), cam, mean_t, std_t)
                                snap_gradcam_nid = gnid
                        model.zero_grad(set_to_none=True)
                    except Exception:
                        pass
                    finally:
                        for _vh in vis_hooks:
                            _vh.remove()
                        model.eval()

                snap_layers = []
                counts_h = {"healthy": 0, "vanishing": 0, "exploding": 0, "dead": 0, "non_finite": 0, "frozen": 0}
                for order_i, n_meta in enumerate(ir_node_list):
                    nid = n_meta["id"]
                    f = snap_fwd.get(nid, {"out_shape": [], "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "l2_norm": 0.0, "zero_fraction": 0.0, "finite": True})
                    b = snap_bwd.get(nid, {"grad_shape": [], "grad_l2_norm": None, "grad_mean": None, "grad_max": None, "finite": True})
                    frozen = frozen_by_nid.get(nid, False)
                    p_gnorm = snap_param_grads.get(nid)
                    eff_gnorm = b.get("grad_l2_norm") if b.get("grad_l2_norm") is not None else p_gnorm
                    health = _snap_health(bool(f.get("finite", True)), bool(b.get("finite", True)), frozen, float(f.get("zero_fraction", 0.0)), eff_gnorm)
                    counts_h[health] = counts_h.get(health, 0) + 1
                    w_now = cur_w_norms.get(nid)
                    w_prev = prev_w_norms.get(nid)
                    w_delta = round(abs(w_now - w_prev), 6) if (w_now is not None and w_prev is not None) else None
                    snap_layers.append({
                        "node_id": nid,
                        "label": n_meta["label"],
                        "catalog_id": n_meta["catalog_id"],
                        "attr_name": n_meta["attr_name"],
                        "forward": {
                            "out_shape": f.get("out_shape") or [],
                            "mean": f.get("mean", 0.0),
                            "std": f.get("std", 0.0),
                            "min": f.get("min", 0.0),
                            "max": f.get("max", 0.0),
                            "l2_norm": f.get("l2_norm", 0.0),
                            "zero_fraction": f.get("zero_fraction", 0.0),
                            "finite": bool(f.get("finite", True)),
                        },
                        "backward": {
                            "grad_shape": b.get("grad_shape") or [],
                            "grad_l2_norm": b.get("grad_l2_norm"),
                            "grad_mean": b.get("grad_mean"),
                            "grad_max": b.get("grad_max"),
                            "param_grad_norm": p_gnorm,
                            "finite": bool(b.get("finite", True)),
                        },
                        "weight_l2": w_now,
                        "weight_delta": w_delta,
                        "health": health,
                        "feature_grid_b64": snap_grids.get(nid),
                    })
                pred_summary = {"task": prep_cfg.task}
                if snap_logits is not None:
                    if "regression" in prep_cfg.task:
                        pred_summary["predicted_value"] = round(float(snap_logits.reshape(-1)[0].item()), 5)
                    elif snap_logits.ndim == 2:
                        probs = torch.softmax(snap_logits[0].float(), dim=0).tolist()
                        best_i = int(max(range(len(probs)), key=lambda i: probs[i]))
                        cnames = getattr(prep_cfg, "class_names", ())
                        pred_summary["predicted_class"] = cnames[best_i] if best_i < len(cnames) else f"class_{best_i}"
                        pred_summary["confidence"] = round(float(probs[best_i]), 4)
                    else:
                        pred_summary["output_shape"] = list(snap_logits.shape)
                prop_payload = {
                    "task": prep_cfg.task,
                    "live_training": True,
                    "epoch": ep,
                    "step": global_step,
                    "loss_value": round(train_loss, 6),
                    "used_real_sample": bool(ref_rec),
                    "sample_label": ref_rec.get("label") if ref_rec else None,
                    "sample_rel_path": ref_rec.get("rel_path") if ref_rec else None,
                    "loaded_pretrained_tensors": len(cur_w_norms),
                    "topo_order": topo_order,
                    "health_summary": counts_h,
                    "prediction": pred_summary,
                    "saliency_overlay_b64": snap_saliency,
                    "gradcam_overlay_b64": snap_gradcam,
                    "gradcam_node_id": snap_gradcam_nid,
                    "nodes": snap_layers,
                }
                (artifact_dir / "latest_propagation.json").write_text(json.dumps(prop_payload), encoding="utf-8")
                emit({"type": "prop_snapshot", "epoch": ep, "step": global_step, "report": prop_payload})

            if val_loss <= best_val_loss:
                best_val_loss = val_loss
                bad_epochs = 0
                best_state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
                save_file(best_state_dict, str(artifact_dir / "model_best.safetensors"))
                final_val_logits = ep_logits
                final_val_targets = ep_targets
            else:
                bad_epochs += 1
                if patience > 0 and bad_epochs >= patience:
                    emit({"type": "log", "message": f"Early stopping triggered at epoch {ep} (patience={patience})."})
                    break

        last_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(last_state, str(artifact_dir / "model_last.safetensors"))
        if not (artifact_dir / "model_best.safetensors").exists():
            save_file(last_state, str(artifact_dir / "model_best.safetensors"))
            final_val_logits = ep_logits
            final_val_targets = ep_targets

        if hasattr(model, "get_lora_state_dict"):
            from safetensors.torch import load_file as st_load_best
            best_m = LayerLabModel()
            best_m.load_state_dict(st_load_best(str(artifact_dir / "model_best.safetensors")), strict=True)
            lora_sd = best_m.get_lora_state_dict()
            if lora_sd:
                save_file(lora_sd, str(artifact_dir / "adapter_model.safetensors"))
                (artifact_dir / "adapter_config.json").write_text(json.dumps(cfg.get("lora") or {}, indent=2), encoding="utf-8")
            if (cfg.get("lora") or {}).get("merge_on_export", True) and hasattr(best_m, "merge_lora"):
                best_m.merge_lora()
                merged_sd = {k: v.detach().cpu().contiguous() for k, v in best_m.state_dict().items()}
                save_file(merged_sd, str(artifact_dir / "model_merged.safetensors"))
        break

    except RuntimeError as exc:
        msg = str(exc)
        if "out of memory" in msg.lower():
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if batch_size > 1:
                old_bs = batch_size
                batch_size = max(1, batch_size // 2)
                grad_accum *= 2
                note = f"OOM recovery step: halved batch_size {old_bs} -> {batch_size}, grad_accum -> {grad_accum}"
                oom_recoveries.append(note)
                emit({"type": "oom_recovery", "message": note, "batch_size": batch_size, "grad_accum": grad_accum})
                continue
            emit({
                "type": "failed",
                "error": f"OOM persisted at batch_size=1. Enable gradient checkpointing, AMP, or reduce model channels. ({msg})",
                "oom_recoveries": oom_recoveries,
            })
            sys.exit(2)
        emit({"type": "failed", "error": msg, "oom_recoveries": oom_recoveries})
        sys.exit(1)

(artifact_dir / "val_predictions.json").write_text(
    json.dumps({"logits": final_val_logits, "targets": final_val_targets}),
    encoding="utf-8",
)
emit({
    "type": "finished",
    "best_val_loss": round(best_val_loss, 6),
    "final_batch_size": batch_size,
    "final_grad_accum": grad_accum,
    "oom_recoveries": oom_recoveries,
})
'''


_EVAL_SUBPROCESS_SCRIPT = r'''
import json, sys
from pathlib import Path
import torch
from safetensors.torch import load_file

artifact_dir = Path(sys.argv[1])
split_name = sys.argv[2]
sys.path.insert(0, str(artifact_dir))

from model import LayerLabModel
from preprocess import PreprocessConfig, collate_manifest_batch

manifest = json.loads((artifact_dir / "manifest_snapshot.json").read_text(encoding="utf-8"))
items = manifest["splits"].get(split_name, [])
prep_cfg = PreprocessConfig()
model = LayerLabModel()
state = load_file(str(artifact_dir / "model_best.safetensors"))
model.load_state_dict(state, strict=True)
model.eval()

all_logits = []
all_targets = []
with torch.no_grad():
    for start in range(0, len(items), 32):
        recs = items[start : start + 32]
        in_dict, targets = collate_manifest_batch(recs, prep_cfg)
        out = model(**in_dict)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        all_logits.extend(logits.detach().cpu().tolist())
        all_targets.extend(targets.detach().cpu().tolist())

print(json.dumps({"logits": all_logits, "targets": all_targets}))
'''


class RunManager:
    """Manages isolated training worker processes, Win32 job termination, metrics streaming, and test evals."""

    def __init__(self, db: ProjectDatabase) -> None:
        self.db = db
        self._lock = threading.Lock()
        self._active_procs: dict[str, tuple[subprocess.Popen[str], int | None]] = {}
        self._pending_payloads: dict[str, tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any]]] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}
        self._latest_prop: dict[str, dict[str, Any]] = {}

    def subscribe(self, run_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.setdefault(run_id, []).append((loop, q))
        return q

    def unsubscribe(self, run_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            lst = self._subscribers.get(run_id, [])
            self._subscribers[run_id] = [(lp, qq) for lp, qq in lst if qq is not q]

    def _publish(self, run_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(run_id, []))
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(lambda qq=q, ev=event: qq.put_nowait(ev) if not qq.full() else None)
            except RuntimeError:
                continue

    def start_run(
        self,
        project_id: str,
        config: dict[str, Any],
        *,
        owner_id: str = "user_local",
        priority: int = 0,
    ) -> dict[str, Any]:
        proj = self.db.get_project(project_id)
        if proj is None:
            raise ValueError("Project not found")
        ds_id = proj.get("dataset_id")
        if not ds_id:
            raise ValueError("Training blocked: project has only a Dataset Draft. Bind a profiled dataset in Dataset Studio first.")
        ds = self.db.get_dataset(ds_id)
        if ds is None or not ds.get("manifest"):
            raise ValueError("Bound dataset manifest not found.")
        if ds["profile"]["status"] == "blocked_leakage":
            raise ValueError("Training blocked: dataset contains cross-split leakage duplicates. Click Dedupe Leakage first.")

        preset = str(config.get("finetune_preset", "full"))
        freeze_depth = int(config.get("freeze_depth", 0))
        lora_cfg = dict(config.get("lora") or {})
        if preset == "lora" and not lora_cfg.get("enabled"):
            lora_cfg = {
                "enabled": True,
                "rank": int(lora_cfg.get("rank", 8)),
                "alpha": float(lora_cfg.get("alpha", 16.0)),
                "dropout": float(lora_cfg.get("dropout", 0.05)),
                "target_modules": list(lora_cfg.get("target_modules") or ["linear", "attention"]),
                "bias": str(lora_cfg.get("bias", "none")),
                "merge_on_export": bool(lora_cfg.get("merge_on_export", True)),
            }
            config["lora"] = lora_cfg

        working_graph = apply_finetune_preset(proj["graph"], preset, freeze_depth=freeze_depth)["graph"]

        # Enforce PRD §12 L1-L4 gate (adapter-aware when LoRA active) before training starts
        ladder = run_validation_ladder(
            working_graph,
            proj.get("task_card"),
            dataset_draft=proj.get("dataset_draft"),
            max_tier="L4",
            preprocess_contract=ds["preprocess"],
            lora_config=lora_cfg if lora_cfg.get("enabled") else None,
        )
        if not ladder["passed"]:
            raise ValueError(
                f"Training blocked by Validation Ladder (highest passed: {ladder['highest_passed_tier']}). Fix L1-L4 errors first."
            )

        run_id = f"run_{uuid.uuid4().hex[:10]}"
        artifact_dir = (self.db.data_dir / "runs" / run_id).resolve()
        artifact_dir.mkdir(parents=True, exist_ok=True)

        emitted = emit_pytorch_module(
            working_graph,
            task_card=proj.get("task_card"),
            class_name="LayerLabModel",
            project_name=proj["name"],
            eval_res=ladder["l1"]["eval"],
            lora_config=lora_cfg if lora_cfg.get("enabled") else None,
        )
        preprocess_code = emit_preprocess_module(
            proj.get("dataset_draft"),
            proj.get("task_card"),
            emitted["ir"],
            preprocess_contract=ds["preprocess"],
        )

        head_attrs = [n["attr_name"] for n in emitted["ir"]["nodes"] if str(n["catalog_id"]).startswith("head_")]
        run_cfg_payload = {**config, "head_attrs": head_attrs}

        (artifact_dir / "model.py").write_text(emitted["code"], encoding="utf-8")
        (artifact_dir / "preprocess.py").write_text(preprocess_code, encoding="utf-8")
        (artifact_dir / "run_config.json").write_text(json.dumps(run_cfg_payload, indent=2), encoding="utf-8")
        (artifact_dir / "manifest_snapshot.json").write_text(json.dumps(ds["manifest"]), encoding="utf-8")
        (artifact_dir / "ir_nodes.json").write_text(
            json.dumps({
                "nodes": [
                    {
                        "id": n["id"],
                        "attr_name": n["attr_name"],
                        "catalog_id": n["catalog_id"],
                        "label": n.get("label") or n["catalog_id"],
                        "frozen": bool(n.get("frozen", False)),
                    }
                    for n in emitted["ir"]["nodes"]
                ],
                "topo_order": [n["id"] for n in emitted["ir"]["nodes"]],
            }),
            encoding="utf-8",
        )

        imp = proj.get("import_provenance") or {}
        ckpt_path = config.get("checkpoint_path") or imp.get("checkpoint_path")
        kmap = imp.get("weight_key_map") or {}
        if ckpt_path and kmap:
            (artifact_dir / "pretrained_spec.json").write_text(
                json.dumps({"checkpoint_path": ckpt_path, "weight_key_map": kmap}),
                encoding="utf-8",
            )

        diag = collect_diagnostics()
        req_dev = str(config.get("device", "auto"))
        eff_dev = "cuda:0" if (req_dev != "cpu" and diag.get("cuda_available")) else "cpu"
        vram_est = estimate_vram_mb(
            working_graph,
            proj.get("task_card"),
            batch_size=int(config.get("batch_size", 16)),
            amp=bool(config.get("amp", False)),
        )
        vram_req = int(vram_est.get("estimated_vram_mb", 256))

        run_rec = self.db.create_run(
            run_id=run_id,
            project_id=project_id,
            version_id=proj["current_version_id"],
            dataset_id=ds_id,
            snapshot_id=ds.get("latest_snapshot_id"),
            config=config,
            device=eff_dev,
            artifact_dir=str(artifact_dir),
            status="queued",
            owner_id=owner_id,
        )
        self.db.upsert_queue_job(
            f"job_{uuid.uuid4().hex[:10]}",
            run_id,
            owner_id,
            state="queued",
            priority=priority,
            vram_req_mb=vram_req,
            device=eff_dev,
        )
        with self._lock:
            self._pending_payloads[run_id] = (artifact_dir, ds, proj, ladder)
        self._dispatch_queue()
        return self.db.get_run(run_id) or run_rec

    def _dispatch_queue(self) -> None:
        """Schedule queued jobs subject to per-user concurrency, fair ordering, priority, and VRAM reservation (§16.6)."""
        to_launch: list[tuple[str, Path, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        diag = collect_diagnostics()
        gpu_budget_mb = float(diag["gpus"][0]["vram_total_mb"]) if diag.get("gpus") else 16384.0
        max_host_slots = 1 if diag.get("gpus") else 2

        with self._lock:
            jobs = self.db.list_queue_jobs()
            running = [j for j in jobs if j["state"] == "running"]
            queued = [j for j in jobs if j["state"] == "queued" and j["run_id"] in self._pending_payloads]
            running_by_user: dict[str, int] = {}
            reserved_vram = 0
            for j in running:
                uid = j["user_id"]
                running_by_user[uid] = running_by_user.get(uid, 0) + 1
                reserved_vram += int(j.get("vram_req_mb") or 256)

            # Sort queued jobs by priority DESC, then fair per-user active load ASC, then FIFO enqueued_at ASC
            queued.sort(key=lambda j: (-int(j.get("priority", 0)), running_by_user.get(j["user_id"], 0), j["enqueued_at"]))

            slots_used = len(running)
            for j in queued:
                if slots_used >= max_host_slots:
                    break
                uid = j["user_id"]
                user_limit = int(j.get("concurrency_limit") or 1)
                if running_by_user.get(uid, 0) >= user_limit:
                    continue
                vram_need = int(j.get("vram_req_mb") or 256)
                if j["device"].startswith("cuda") and slots_used > 0 and reserved_vram + vram_need > gpu_budget_mb:
                    continue
                payload = self._pending_payloads.pop(j["run_id"], None)
                if payload is None:
                    continue
                self.db.update_queue_job_state(j["run_id"], "running", started=True)
                running_by_user[uid] = running_by_user.get(uid, 0) + 1
                reserved_vram += vram_need
                slots_used += 1
                artifact_dir, ds, proj, ladder = payload
                to_launch.append((j["run_id"], artifact_dir, ds, proj, ladder))

        for rid, artifact_dir, ds, proj, ladder in to_launch:
            t = threading.Thread(
                target=self._run_worker_thread,
                args=(rid, artifact_dir, ds, proj, ladder),
                daemon=True,
            )
            t.start()

    def set_job_priority(self, job_id: str, priority: int) -> dict[str, Any] | None:
        res = self.db.set_queue_job_priority(job_id, priority)
        if res:
            self._dispatch_queue()
        return res

    def _run_worker_thread(
        self,
        run_id: str,
        artifact_dir: Path,
        ds: dict[str, Any],
        proj: dict[str, Any],
        ladder: dict[str, Any],
    ) -> None:
        worker_path = artifact_dir / "_worker.py"
        worker_path.write_text(_TRAIN_WORKER_SCRIPT, encoding="utf-8")

        env = {k: v for k, v in os.environ.items() if k.upper() not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")}
        env["LAYERLAB_SANDBOX"] = "1"
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        start_new_session = os.name != "nt"

        proc = subprocess.Popen(
            [sys.executable, str(worker_path), str(artifact_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            creationflags=creationflags,
            start_new_session=start_new_session,
        )
        job_handle = _assign_windows_job(proc.pid)
        with self._lock:
            self._active_procs[run_id] = (proc, job_handle)

        self.db.update_run(run_id, status="running", pid=proc.pid, started_at=datetime.now(UTC).isoformat())
        self._publish(run_id, {"type": "status", "status": "running", "run_id": run_id})

        logs: list[str] = []
        oom_recoveries: list[str] = []
        final_summary: dict[str, Any] = {}
        failed_msg: str | None = None

        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                logs.append(line)
                continue

            ev_type = ev.get("type")
            if ev_type == "metric":
                self.db.add_run_metric(
                    run_id,
                    step=int(ev["step"]),
                    epoch=int(ev["epoch"]),
                    split="train_val",
                    loss=float(ev["train_loss"]),
                    lr=float(ev["lr"]),
                    throughput=float(ev["throughput"]),
                    metrics={"val_loss": ev["val_loss"], "val_metric": ev["val_metric"], "val_metric_name": ev["val_metric_name"], "eta_sec": ev["eta_sec"]},
                )
            elif ev_type == "oom_recovery":
                oom_recoveries.append(ev["message"])
                logs.append(ev["message"])
            elif ev_type == "log":
                logs.append(ev["message"])
            elif ev_type == "prop_snapshot":
                with self._lock:
                    self._latest_prop[run_id] = ev.get("report", {})
            elif ev_type == "failed":
                failed_msg = ev.get("error", "Training worker failed")
            elif ev_type == "finished":
                final_summary = ev
            self._publish(run_id, ev)

        ret = proc.wait()
        stderr_txt = proc.stderr.read().strip() if proc.stderr else ""
        with self._lock:
            self._active_procs.pop(run_id, None)
        if os.name == "nt" and job_handle:
            try:
                import ctypes
                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(job_handle))
            except OSError:
                job_handle = None

        cur = self.db.get_run(run_id)
        if cur and cur["status"] == "cancelled":
            self.db.update_queue_job_state(run_id, "cancelled", finished=True)
            self._publish(run_id, {"type": "status", "status": "cancelled"})
            self._dispatch_queue()
            return

        if ret != 0 or failed_msg:
            err = failed_msg or stderr_txt or f"Worker exited with code {ret}"
            self.db.update_run(
                run_id,
                status="failed",
                finished_at=datetime.now(UTC).isoformat(),
                summary={"error": err, "logs": logs, "oom_recoveries": oom_recoveries},
            )
            self.db.update_queue_job_state(run_id, "failed", finished=True)
            self._publish(run_id, {"type": "status", "status": "failed", "error": err})
            self._dispatch_queue()
            return

        # Compute rich validation Evaluation Report (confusion matrix, ECE, bootstrap CI, error gallery)
        val_pred_path = artifact_dir / "val_predictions.json"
        eval_report: dict[str, Any] | None = None
        if val_pred_path.exists():
            vp = json.loads(val_pred_path.read_text(encoding="utf-8"))
            val_items = ds["manifest"]["splits"]["val"] or ds["manifest"]["splits"]["train"][:max(1, len(ds["manifest"]["splits"]["train"]) // 4)]
            if "regression" in ds["task"]:
                eval_report = evaluate_regression(vp["logits"], vp["targets"], val_items)
            elif ds["task"] == "semantic_segmentation":
                eval_report = evaluate_segmentation(vp["logits"], vp["targets"], ds["profile"]["classes"]["names"], val_items)
            elif ds["task"] == "object_detection":
                eval_report = evaluate_detection(vp["logits"], vp["targets"], ds["profile"]["classes"]["names"], val_items)
            else:
                eval_report = evaluate_classification(vp["logits"], vp["targets"], ds["profile"]["classes"]["names"], val_items)

        diag = collect_diagnostics()
        run_manifest = {
            "run_id": run_id,
            "project_id": proj["id"],
            "version_id": proj["current_version_id"],
            "graph_hash": ladder["graph_hash"],
            "dataset_id": ds["id"],
            "dataset_snapshot_hash": ds["snapshot_hash"],
            "catalog_version": "1.0.0",
            "environment": {"python": diag["python"], "os": diag["os"], "packages": diag["packages"]},
            "config": json.loads((artifact_dir / "run_config.json").read_text(encoding="utf-8")),
            "oom_recoveries": oom_recoveries,
            "test_eval_count": 0,
        }
        (artifact_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
        if eval_report:
            (artifact_dir / "evaluation_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

        h_metric = None
        h_name = "accuracy"
        if eval_report:
            tt = eval_report.get("task_type")
            if tt == "semantic_segmentation":
                h_metric, h_name = eval_report.get("miou"), "miou"
            elif tt == "object_detection":
                h_metric, h_name = eval_report.get("map_50"), "map_50"
            elif tt == "regression":
                h_metric, h_name = eval_report.get("rmse"), "rmse"
            else:
                h_metric, h_name = eval_report.get("accuracy"), "accuracy"

        summary = {
            **final_summary,
            "logs": logs,
            "oom_recoveries": oom_recoveries,
            "headline_metric": h_metric,
            "headline_name": h_name,
        }
        self.db.update_run(
            run_id,
            status="completed",
            finished_at=datetime.now(UTC).isoformat(),
            summary=summary,
            eval_report=eval_report,
        )
        self.db.update_queue_job_state(run_id, "completed", finished=True)
        self._publish(run_id, {"type": "status", "status": "completed", "run_id": run_id, "eval_report": eval_report})
        self._dispatch_queue()

    def get_run_propagation(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            cached = self._latest_prop.get(run_id)
        if cached:
            return cached
        run = self.db.get_run(run_id)
        if not run:
            return None
        p = Path(run["artifact_dir"]) / "latest_propagation.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        run = self.db.get_run(run_id)
        if run is None:
            raise ValueError("Run not found")
        self.db.update_run(run_id, status="cancelled", finished_at=datetime.now(UTC).isoformat())
        self.db.update_queue_job_state(run_id, "cancelled", finished=True)
        with self._lock:
            self._pending_payloads.pop(run_id, None)
            entry = self._active_procs.pop(run_id, None)
        if entry:
            proc, job = entry
            _kill_process_tree(proc.pid, job)
        else:
            _kill_process_tree(run.get("pid"), None)
        self._dispatch_queue()
        return self.db.get_run(run_id)  # type: ignore[return-value]

    def evaluate_test_split(self, run_id: str) -> dict[str, Any]:
        """Run held-out test split evaluation and enforce PRD §16.8 reuse tracking (T13)."""
        run = self.db.get_run(run_id)
        if run is None:
            raise ValueError("Run not found")
        artifact_dir = Path(run["artifact_dir"])
        if not (artifact_dir / "model_best.safetensors").exists():
            raise ValueError("No saved safetensors checkpoint found for this run.")
        ds = self.db.get_dataset(run["dataset_id"]) if run.get("dataset_id") else None
        if ds is None:
            raise ValueError("Dataset associated with run not found.")

        eval_script = artifact_dir / "_eval_split.py"
        eval_script.write_text(_EVAL_SUBPROCESS_SCRIPT, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(eval_script), str(artifact_dir), "test"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "Test evaluation failed")
        res = json.loads(proc.stdout)
        test_items = ds["manifest"]["splits"]["test"]
        if "regression" in ds["task"]:
            test_eval = evaluate_regression(res["logits"], res["targets"], test_items)
        elif ds["task"] == "semantic_segmentation":
            test_eval = evaluate_segmentation(res["logits"], res["targets"], ds["profile"]["classes"]["names"], test_items)
        elif ds["task"] == "object_detection":
            test_eval = evaluate_detection(res["logits"], res["targets"], ds["profile"]["classes"]["names"], test_items)
        else:
            test_eval = evaluate_classification(res["logits"], res["targets"], ds["profile"]["classes"]["names"], test_items)

        updated = self.db.update_run(run_id, increment_test_eval=True)
        count = updated["test_eval_count"] if updated else 1
        warning = (
            f"Holdout policy warning: test set evaluated {count} times (>3 threshold). Risk of overfitting to test split."
            if count > 3
            else None
        )

        manifest_path = artifact_dir / "run_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["test_eval_count"] = count
            manifest["test_holdout_warning"] = bool(count > 3)
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return {
            "run_id": run_id,
            "split": "test",
            "test_eval_count": count,
            "holdout_locked": count >= 1,
            "holdout_warning": warning,
            "report": test_eval,
        }


def compare_runs(db: ProjectDatabase, run_ids: list[str]) -> dict[str, Any]:
    """Compare up to 50 training runs: overlaid curves, config diffs, metric deltas, and bootstrap CIs (§16.9)."""
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rid in run_ids[:50]:
        if rid in seen:
            continue
        r = db.get_run(rid)
        if r is not None:
            selected.append(r)
            seen.add(rid)
    if not selected:
        raise ValueError("Select at least one valid run to compare.")

    base = selected[0]
    base_summary = base.get("summary") or {}
    base_headline = base_summary.get("headline_metric")

    all_cfg_keys: set[str] = set()
    for r in selected:
        all_cfg_keys.update((r.get("config") or {}).keys())

    config_diffs: list[dict[str, Any]] = []
    for k in sorted(all_cfg_keys):
        vals = {r["id"]: (r.get("config") or {}).get(k) for r in selected}
        serialized = {json.dumps(v, sort_keys=True) for v in vals.values()}
        if len(serialized) > 1:
            config_diffs.append({"key": k, "values": vals})

    curves: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(selected):
        hist = r.get("metrics_history") or []
        curves.append({
            "run_id": r["id"],
            "status": r["status"],
            "points": [
                {
                    "epoch": pt["epoch"],
                    "step": pt["step"],
                    "train_loss": pt["loss"],
                    "val_loss": (pt.get("metrics") or {}).get("val_loss", pt["loss"]),
                    "val_metric": (pt.get("metrics") or {}).get("val_metric", 0.0),
                    "lr": pt["lr"],
                }
                for pt in hist
            ],
        })
        sm = r.get("summary") or {}
        ev = r.get("eval_report") or {}
        hval = sm.get("headline_metric")
        delta = round(float(hval) - float(base_headline), 6) if (idx > 0 and hval is not None and base_headline is not None) else 0.0
        ci = ev.get("confidence_interval") or ev.get("headline_ci_95")
        metric_rows.append({
            "run_id": r["id"],
            "project_id": r["project_id"],
            "status": r["status"],
            "device": r["device"],
            "epochs_logged": len(hist),
            "best_val_loss": sm.get("best_val_loss"),
            "headline_name": sm.get("headline_name") or ("rmse" if ev.get("task_type") == "regression" else "accuracy"),
            "headline_metric": hval,
            "delta_vs_baseline": delta,
            "ci_95": ci,
            "created_at": r["created_at"],
            "artifact_dir": r["artifact_dir"],
        })

    return {
        "baseline_run_id": base["id"],
        "run_count": len(selected),
        "config_diffs": config_diffs,
        "metric_rows": metric_rows,
        "curves": curves,
    }


def comparison_to_markdown(comp: dict[str, Any]) -> str:
    """Export multi-run comparison report as clean Markdown (FR-M11-13 / §16.9)."""
    lines = [
        "# LayerLab Multi-Run Comparison Report",
        "",
        f"- **Baseline Run:** `{comp['baseline_run_id']}`",
        f"- **Compared Runs:** {comp['run_count']}",
        "",
        "## Metrics Summary",
        "",
        "| Run ID | Status | Device | Epochs | Best Val Loss | Headline Metric | Delta vs Baseline | 95% CI |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for m in comp["metric_rows"]:
        ci = m.get("ci_95")
        ci_str = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if isinstance(ci, (list, tuple)) and len(ci) >= 2 else "—"
        hm = f"{m['headline_name']}={m['headline_metric']:.4f}" if m.get("headline_metric") is not None else "—"
        bvl = f"{m['best_val_loss']:.4f}" if m.get("best_val_loss") is not None else "—"
        lines.append(
            f"| `{m['run_id']}` | {m['status']} | {m['device']} | {m['epochs_logged']} | {bvl} | {hm} | {m['delta_vs_baseline']:+.4f} | {ci_str} |"
        )
    lines.extend(["", "## Hyperparameter & Config Diffs", ""])
    if not comp["config_diffs"]:
        lines.append("_All selected runs share identical training configuration._")
    else:
        hdr = "| Parameter | " + " | ".join(f"`{m['run_id']}`" for m in comp["metric_rows"]) + " |"
        sep = "|---|" + "|".join("---" for _ in comp["metric_rows"]) + "|"
        lines.extend([hdr, sep])
        for diff in comp["config_diffs"]:
            row = f"| `{diff['key']}` | " + " | ".join(f"`{diff['values'].get(m['run_id'])}`" for m in comp["metric_rows"]) + " |"
            lines.append(row)
    return "\n".join(lines) + "\n"
