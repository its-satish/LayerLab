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
from .evaluation import evaluate_classification, evaluate_regression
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
import json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

artifact_dir = Path(sys.argv[1])
sys.path.insert(0, str(artifact_dir))

from model import LayerLabModel
from preprocess import PreprocessConfig, collate_manifest_batch

cfg = json.loads((artifact_dir / "run_config.json").read_text(encoding="utf-8"))
manifest = json.loads((artifact_dir / "manifest_snapshot.json").read_text(encoding="utf-8"))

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
train_items = list(manifest["splits"]["train"])
val_items = list(manifest["splits"]["val"]) or list(manifest["splits"]["train"][:max(1, len(train_items) // 4)])

def emit(ev):
    print(json.dumps(ev), flush=True)

def build_criterion():
    if is_reg:
        return nn.HuberLoss() if cfg.get("loss") == "huber" else nn.MSELoss()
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

            for b_idx, start in enumerate(range(0, len(order), batch_size)):
                if simulate_oom_left > 0:
                    simulate_oom_left -= 1
                    raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB (simulated OOM test)")

                batch_ids = order[start : start + batch_size]
                batch_recs = [train_items[int(i)] for i in batch_ids]
                in_dict, targets = collate_manifest_batch(batch_recs, prep_cfg)
                in_dict = {k: v.to(device) for k, v in in_dict.items()}
                targets = targets.to(device)

                out = model(**in_dict)
                logits = out[0] if isinstance(out, (tuple, list)) else out
                loss = criterion(logits, targets)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss detected at epoch {ep} step {global_step}")

                scaled = loss / grad_accum
                if optimizer:
                    scaled.backward()
                    if ((b_idx + 1) % grad_accum == 0) or (start + batch_size >= len(order)):
                        optimizer.step()
                        optimizer.zero_grad()
                        if scheduler:
                            scheduler.step()

                ep_loss += float(loss.detach().cpu().item())
                ep_batches += 1
                global_step += 1

            ep_sec = max(time.perf_counter() - t_ep, 1e-4)
            train_loss = ep_loss / max(ep_batches, 1)
            throughput = len(train_items) / ep_sec
            cur_lr = float(optimizer.param_groups[0]["lr"]) if optimizer else lr

            # Validation pass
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
                    ep_logits.extend(logits.detach().cpu().tolist())
                    ep_targets.extend(targets.detach().cpu().tolist())

            val_loss = val_loss_sum / max(val_batches, 1)
            if is_reg:
                p_arr = np.asarray(ep_logits, dtype=np.float64).reshape(-1)
                t_arr = np.asarray(ep_targets, dtype=np.float64).reshape(-1)
                val_primary = math.sqrt(float(np.mean((p_arr - t_arr) ** 2))) if len(t_arr) else 0.0
                metric_name = "rmse"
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
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}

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
        )

        thread = threading.Thread(
            target=self._run_worker_thread,
            args=(run_id, artifact_dir, ds, proj, ladder),
            daemon=True,
        )
        thread.start()
        return run_rec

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
            self._publish(run_id, {"type": "status", "status": "cancelled"})
            return

        if ret != 0 or failed_msg:
            err = failed_msg or stderr_txt or f"Worker exited with code {ret}"
            self.db.update_run(
                run_id,
                status="failed",
                finished_at=datetime.now(UTC).isoformat(),
                summary={"error": err, "logs": logs, "oom_recoveries": oom_recoveries},
            )
            self._publish(run_id, {"type": "status", "status": "failed", "error": err})
            return

        # Compute rich validation Evaluation Report (confusion matrix, ECE, bootstrap CI, error gallery)
        val_pred_path = artifact_dir / "val_predictions.json"
        eval_report: dict[str, Any] | None = None
        if val_pred_path.exists():
            vp = json.loads(val_pred_path.read_text(encoding="utf-8"))
            val_items = ds["manifest"]["splits"]["val"] or ds["manifest"]["splits"]["train"][:max(1, len(ds["manifest"]["splits"]["train"]) // 4)]
            if "regression" in ds["task"]:
                eval_report = evaluate_regression(vp["logits"], vp["targets"], val_items)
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

        summary = {
            **final_summary,
            "logs": logs,
            "oom_recoveries": oom_recoveries,
            "headline_metric": (
                eval_report.get("accuracy")
                if eval_report and eval_report["task_type"] == "classification"
                else (eval_report.get("rmse") if eval_report else None)
            ),
            "headline_name": "accuracy" if eval_report and eval_report["task_type"] == "classification" else "rmse",
        }
        self.db.update_run(
            run_id,
            status="completed",
            finished_at=datetime.now(UTC).isoformat(),
            summary=summary,
            eval_report=eval_report,
        )
        self._publish(run_id, {"type": "status", "status": "completed", "run_id": run_id, "eval_report": eval_report})

    def cancel_run(self, run_id: str) -> dict[str, Any]:
        run = self.db.get_run(run_id)
        if run is None:
            raise ValueError("Run not found")
        self.db.update_run(run_id, status="cancelled", finished_at=datetime.now(UTC).isoformat())
        with self._lock:
            entry = self._active_procs.pop(run_id, None)
        if entry:
            proc, job = entry
            _kill_process_tree(proc.pid, job)
        else:
            _kill_process_tree(run.get("pid"), None)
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
