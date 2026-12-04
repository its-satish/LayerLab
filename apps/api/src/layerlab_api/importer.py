from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pickletools
import re
import shutil
import struct
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load as safetensors_load_bytes
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch import nn

from .codegen import emit_pytorch_module
from .engine import IncrementalShapeEngine
from .engine.dim import format_shape
from .model_zoo import MODEL_ZOO_CATALOG
from .templates import TEMPLATES, build_task_card

MAX_IMPORT_BYTES = 512 * 1024 * 1024  # 512 MiB default file cap (FR-M08-11)
MAX_REMOTE_DOWNLOAD_BYTES = 1536 * 1024 * 1024  # 1.5 GiB cap for large pretrained checkpoints
MAX_ZIP_ENTRIES = 128
MAX_ZIP_RATIO = 20.0
MAX_ZIP_UNCOMPRESSED = 256 * 1024 * 1024
MAX_JSON_DEPTH = 64
ROUNDTRIP_TOLERANCE = 1e-4

_UNSAFE_PICKLE_MARKERS = (
    b"cposix\n",
    b"cos\n",
    b"__reduce__",
    b"subprocess",
    b"cbuiltins\n",
    b"eval",
    b"exec",
)


class ImportSecurityError(ValueError):
    """Raised when an uploaded checkpoint or archive fails security validation (FR-M08-11)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _check_json_depth(obj: Any, depth: int = 0, max_depth: int = MAX_JSON_DEPTH) -> None:
    if depth > max_depth:
        raise ImportSecurityError("SEC-DEPTH", f"JSON nesting exceeds limit ({max_depth})")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_json_depth(v, depth + 1, max_depth)
    elif isinstance(obj, list):
        for v in obj:
            _check_json_depth(v, depth + 1, max_depth)


def validate_safe_relpath(name: str) -> str:
    """Reject directory traversal and absolute paths inside archives or shard indexes."""
    if not name or "\x00" in name or name.startswith(("/", "\\")) or ":" in name:
        raise ImportSecurityError("SEC-TRAVERSAL", f"Unsafe path in archive or index: {name!r}")
    parts = re.split(r"[/\\]+", name)
    if any(p in ("", "..") for p in parts):
        raise ImportSecurityError("SEC-TRAVERSAL", f"Path traversal detected: {name!r}")
    return "/".join(parts)


def validate_safetensors_bytes(raw: bytes, max_bytes: int = MAX_IMPORT_BYTES) -> dict[str, Any]:
    """Validate safetensors framing and bounds without executing or allocating unbounded memory."""
    if len(raw) > max_bytes:
        raise ImportSecurityError("SEC-SIZE", f"Safetensors payload ({len(raw)} bytes) exceeds cap ({max_bytes})")
    if len(raw) < 8:
        raise ImportSecurityError("SEC-CORRUPT", "Truncated safetensors file (< 8 bytes)")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if header_len == 0 or header_len > min(16 * 1024 * 1024, len(raw) - 8):
        raise ImportSecurityError("SEC-CORRUPT", f"Invalid safetensors header length: {header_len}")
    try:
        header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    except Exception as exc:
        raise ImportSecurityError("SEC-CORRUPT", f"Invalid safetensors JSON header: {exc}") from exc
    _check_json_depth(header)
    if not isinstance(header, dict):
        raise ImportSecurityError("SEC-CORRUPT", "Safetensors header must be a JSON object")
    payload_len = len(raw) - 8 - header_len
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        if not isinstance(meta, dict) or "data_offsets" not in meta:
            raise ImportSecurityError("SEC-CORRUPT", f"Malformed tensor metadata for key {k!r}")
        offsets = meta["data_offsets"]
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ImportSecurityError("SEC-CORRUPT", f"Malformed offsets for key {k!r}")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or end > payload_len:
            raise ImportSecurityError("SEC-CORRUPT", f"Out-of-bounds tensor offsets [{start}, {end}] for key {k!r}")
    return header


def validate_zip_bytes(raw: bytes, max_bytes: int = MAX_IMPORT_BYTES) -> dict[str, bytes]:
    """Safely extract bounded ZIP archive enforcing size, entry count, traversal, and ratio caps."""
    if len(raw) > max_bytes:
        raise ImportSecurityError("SEC-SIZE", f"Archive ({len(raw)} bytes) exceeds cap ({max_bytes})")
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw), "r")
    except zipfile.BadZipFile as exc:
        raise ImportSecurityError("SEC-CORRUPT", f"Invalid ZIP archive: {exc}") from exc
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_ENTRIES:
            raise ImportSecurityError("SEC-SIZE", f"Too many ZIP entries ({len(infos)} > {MAX_ZIP_ENTRIES})")
        total_uncompressed = 0
        out: dict[str, bytes] = {}
        for info in infos:
            if info.is_dir():
                continue
            safe_name = validate_safe_relpath(info.filename)
            if safe_name.lower().endswith((".pkl", ".pickle", ".py", ".pyc", ".sh")):
                raise ImportSecurityError("SEC-PICKLE", f"Forbidden executable/pickle entry in archive: {safe_name}")
            if info.compress_size > 0:
                ratio = info.file_size / info.compress_size
                if ratio > MAX_ZIP_RATIO and info.file_size > 65536:
                    raise ImportSecurityError("SEC-RATIO", f"Suspicious compression ratio ({ratio:.1f}x) on {safe_name}")
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_ZIP_UNCOMPRESSED:
                raise ImportSecurityError("SEC-SIZE", "Total uncompressed size exceeds archive limit")
            data = zf.read(info.filename)
            if len(data) != info.file_size:
                raise ImportSecurityError("SEC-CORRUPT", f"Declared vs actual size mismatch for {safe_name}")
            out[safe_name] = data
        return out


_SAFE_PICKLE_MODULES = frozenset({"torch._utils", "torch", "collections", "_codecs"})


def _scan_legacy_pickle_safe(raw: bytes) -> None:
    """Static opcode scan (no execution) rejecting any unsafe GLOBAL/REDUCE in non-zip pickle streams."""
    if any(m in raw[:8192] for m in _UNSAFE_PICKLE_MARKERS):
        raise ImportSecurityError("SEC-PICKLE", "Unsafe pickle marker rejected without deserialization")
    try:
        for opcode, arg, _pos in pickletools.genops(raw):
            if opcode.name in ("GLOBAL", "INST"):
                mod_name = str(arg).split()[0]
                if not any(mod_name == sm or mod_name.startswith(f"{sm}.") for sm in _SAFE_PICKLE_MODULES):
                    raise ImportSecurityError("SEC-PICKLE", f"Forbidden pickle global '{arg}' rejected without deserialization")
    except ImportSecurityError:
        raise
    except Exception as exc:
        raise ImportSecurityError("SEC-PICKLE", f"Malformed pickle stream rejected without deserialization: {exc}") from exc


def inspect_checkpoint_security(filename: str, raw: bytes, max_bytes: int = MAX_IMPORT_BYTES) -> None:
    """Enforce FR-M08-11 secure parsing rules before any deserialization or inspection."""
    lower = filename.lower()
    if len(raw) > max_bytes:
        raise ImportSecurityError("SEC-SIZE", f"File {filename!r} ({len(raw)} bytes) exceeds cap ({max_bytes})")
    if raw.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise ImportSecurityError(
            "SEC-CORRUPT",
            f"File {filename!r} is a Git LFS pointer text file, not binary weights. Pull LFS objects before importing.",
        )
    if lower.endswith((".pkl", ".pickle", ".dill", ".joblib", ".exe", ".dll")):
        raise ImportSecurityError("SEC-PICKLE", f"Raw pickle/executable checkpoints are forbidden ({filename})")
    if lower.endswith(".safetensors"):
        validate_safetensors_bytes(raw, max_bytes=max_bytes)
        return
    if lower.endswith((".pt", ".pth")):
        if len(raw) < 16:
            raise ImportSecurityError("SEC-CORRUPT", f"File {filename!r} is empty or too small ({len(raw)} bytes).")
        is_zip = raw[:4] == b"PK\x03\x04"
        is_pickle = raw[0] == 0x80 and raw[1] in (2, 3, 4, 5)
        if not is_zip:
            # Check if someone saved safetensors with a .pt extension
            try:
                validate_safetensors_bytes(raw, max_bytes=max_bytes)
                return
            except ImportSecurityError:
                pass
            if not is_pickle:
                if any(m in raw[:4096] for m in _UNSAFE_PICKLE_MARKERS):
                    raise ImportSecurityError("SEC-PICKLE", "Legacy non-zip pickle stream rejected without deserialization")
                raise ImportSecurityError(
                    "SEC-CORRUPT",
                    f"{filename!r} is not a valid PyTorch ZIP or tensor checkpoint (missing PK/pickle header). Export via torch.save(model.state_dict(), ...).",
                )
            _scan_legacy_pickle_safe(raw)
        try:
            torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        except Exception as exc:
            msg = str(exc)
            if "failed finding central directory" in msg:
                raise ImportSecurityError(
                    "SEC-CORRUPT",
                    f"{filename!r} appears corrupted/truncated (missing ZIP central directory). Re-save with torch.save(model.state_dict(), ...).",
                ) from exc
            raise ImportSecurityError("SEC-PICKLE", f"weights_only=True rejected unsafe or invalid checkpoint: {exc}") from exc
        return
    if lower.endswith(".keras"):
        validate_zip_bytes(raw, max_bytes=max_bytes)
        return


def _mk_node(
    nid: str,
    cid: str,
    x: float,
    y: float,
    params: dict[str, Any],
    label: str,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": nid,
        "label": label,
        "catalog_id": cid,
        "catalog_version": "1.0.0",
        "arch_params": params,
        "train_attrs": {},
        "derived_params": [],
        "locked_by": None,
        "frozen": False,
        "pinned_shape": None,
        "provenance": provenance,
        "position": {"x": x, "y": y},
        "notes": "",
    }


def _mk_edge(eid: str, fn: str, fp: str, tn: str, tp: str) -> dict[str, Any]:
    return {"id": eid, "from_node": fn, "from_port": fp, "to_node": tn, "to_port": tp}


_STAGE_PALETTE = ["#38BDF8", "#A78BFA", "#2DD4BF", "#F472B6", "#60A5FA", "#F59E0B"]


def _infer_node_stage_key(node: dict[str, Any]) -> str | None:
    """Infer a coarse architectural stage label from module provenance or layer role."""
    cid = str(node.get("catalog_id") or "")
    if cid.startswith("input_"):
        return "Stem / Input"
    if cid.startswith("head_"):
        return "Classifier / Head"

    prov = node.get("provenance") or {}
    mod_path = str(prov.get("module_path") or node.get("label") or node.get("id") or "").strip()
    if mod_path:
        # 1. Explicit outer stage markers first (supports both dot and underscore, e.g. stages_0, layer2, s1_b0)
        m_stage = re.search(
            r"(?:^|[._])((?:stages|stage|downsample_layers|encoder\.layer|decoder\.layer|layers|layer|features)[._]\d+|layer\d+)(?:[._]|$)",
            mod_path,
            re.IGNORECASE,
        )
        if m_stage:
            raw = m_stage.group(1)
            norm = re.sub(r"[._]+", ".", raw)
            norm = re.sub(r"^(layer)(\d+)$", r"\1.\2", norm, flags=re.IGNORECASE)
            parts = norm.split(".")
            if len(parts) >= 2 and parts[-1].isdigit():
                prefix = (
                    parts[0]
                    .lower()
                    .replace("downsample_layers", "stage")
                    .replace("stages", "stage")
                    .replace("layers", "layer")
                )
                return f"{prefix.title()} {parts[-1]}"
            return raw.replace(".", " ").replace("_", " ").title()

        # 2. Compact stage+block IDs such as s1_b0_c1 -> Stage 1
        m_compact = re.search(r"(?:^|[._])s(\d+)_b\d+(?:[._]|$)", mod_path, re.IGNORECASE)
        if m_compact:
            return f"Stage {m_compact.group(1)}"

        # 3. Generic transformer/residual blocks (blocks.0, block_3, h.2)
        m_block = re.search(r"(?:^|[._])((?:blocks|block|h)[._]\d+)(?:[._]|$)", mod_path, re.IGNORECASE)
        if m_block:
            raw = m_block.group(1)
            parts = re.sub(r"[._]+", ".", raw).split(".")
            if len(parts) >= 2 and parts[-1].isdigit():
                idx = int(parts[-1])
                return f"Stage {1 + idx // 3}"

        # 4. Stem / embeddings / classifier heads anywhere cleanly tokenized
        low = mod_path.lower()
        if re.search(r"(?:^|[._])(stem|patch_embed|embeddings?|conv1)(?:[._\d]|$)", low) and "layer" not in low:
            return "Stem / Input"
        if re.search(r"(?:^|[._])(head|fc|classifier|avgpool)(?:[._\d]|$)", low):
            return "Classifier / Head"
    return None


def structure_and_layout_graph(
    graph: dict[str, Any],
    *,
    max_cols: int = 6,
    collapse_large: bool = True,
) -> dict[str, Any]:
    """Organize flat or wide graphs into stage-aware wrapped rows and collapsible frames."""
    nodes = [dict(n) for n in graph.get("nodes", [])]
    edges = [dict(e) for e in graph.get("edges", [])]
    if len(nodes) == 0:
        return {"nodes": nodes, "edges": edges, "frames": list(graph.get("frames", []))}

    # Topologically order while preserving original appearance order as tie-breaker
    order_idx = {n["id"]: i for i, n in enumerate(nodes)}
    node_map = {n["id"]: n for n in nodes}
    indeg = {n["id"]: 0 for n in nodes}
    adj: dict[str, list[str]] = {n["id"]: [] for n in nodes}
    for e in edges:
        fn, tn = e.get("from_node"), e.get("to_node")
        if fn in adj and tn in indeg:
            adj[fn].append(tn)
            indeg[tn] += 1

    ready = sorted([nid for nid, deg in indeg.items() if deg == 0], key=lambda nid: order_idx[nid])
    topo: list[dict[str, Any]] = []
    while ready:
        cur = ready.pop(0)
        topo.append(node_map[cur])
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda nid: order_idx[nid])
    if len(topo) < len(nodes):
        seen_ids = {n["id"] for n in topo}
        topo.extend(n for n in nodes if n["id"] not in seen_ids)

    # Group nodes into stage buckets
    buckets: list[tuple[str, list[dict[str, Any]]]] = []
    cur_label: str | None = None
    cur_group: list[dict[str, Any]] = []

    for idx, n in enumerate(topo):
        cid = str(n.get("catalog_id") or "")
        inferred = _infer_node_stage_key(n)
        # Keep downsample transitions / view perms attached cleanly without letting Stem swallow the whole trunk
        if inferred is None:
            if cur_label == "Classifier / Head" or (
                cid in ("flatten", "global_avg_pool2d", "adaptive_avg_pool2d") and idx >= len(topo) - 4
            ):
                inferred = "Classifier / Head"
            elif cur_label == "Stem / Input" and len(cur_group) < 6 and idx < 6:
                inferred = "Stem / Input"
            elif cur_label is not None and cur_label != "Stem / Input":
                inferred = cur_label
            else:
                inferred = f"Stage {1 + (idx // 8)}"

        if inferred == cur_label and cur_group:
            cur_group.append(n)
        else:
            if cur_group and cur_label is not None:
                buckets.append((cur_label, cur_group))
            cur_label = inferred
            cur_group = [n]
    if cur_group and cur_label is not None:
        buckets.append((cur_label, cur_group))

    # Merge any tiny intermediate 1-2 node transitional buckets (e.g., reshape/transpose between stages)
    merged: list[tuple[str, list[dict[str, Any]]]] = []
    for title, items in buckets:
        if (
            merged
            and len(items) <= 2
            and title not in ("Stem / Input", "Classifier / Head")
            and merged[-1][0] not in ("Stem / Input", "Classifier / Head")
        ):
            merged[-1][1].extend(items)
        else:
            merged.append((title, list(items)))

    # Split overly large homogeneous buckets (> 18 nodes) into Stage Partitions so cards stay legible & foldable
    final_stages: list[tuple[str, list[dict[str, Any]]]] = []
    chunk_limit = max(max_cols * 3, 18)
    for title, items in merged:
        is_edge_stage = title in ("Stem / Input", "Classifier / Head") and len(items) <= 8
        if len(items) <= chunk_limit or is_edge_stage:
            final_stages.append((title, items))
        else:
            base_title = "Stage" if title == "Stem / Input" else title
            part_count = math.ceil(len(items) / chunk_limit)
            for p_i in range(part_count):
                sub = items[p_i * chunk_limit : (p_i + 1) * chunk_limit]
                final_stages.append((f"{base_title} ({p_i + 1}/{part_count})", sub))

    # Assign clean multi-row coordinates & build collapsible frames
    x_start = 80.0
    col_step = 260.0
    row_step = 175.0
    stage_gap = 45.0
    y_cursor = 95.0

    pos_by_id: dict[str, dict[str, float]] = {}
    frames: list[dict[str, Any]] = []
    should_collapse_trunk = collapse_large and len(topo) > 24

    for s_idx, (title, items) in enumerate(final_stages):
        n_rows = max(1, math.ceil(len(items) / max_cols))
        for local_i, node in enumerate(items):
            r = local_i // max_cols
            c = local_i % max_cols
            pos_by_id[node["id"]] = {
                "x": round(x_start + c * col_step, 1),
                "y": round(y_cursor + r * row_step, 1),
            }
        is_trunk = title not in ("Stem / Input", "Classifier / Head") and len(items) >= 2
        if len(items) >= 2:
            frames.append(
                {
                    "id": f"frame_stage_{s_idx + 1}",
                    "title": title,
                    "node_ids": [item["id"] for item in items],
                    "collapsed": bool(should_collapse_trunk and is_trunk),
                    "color": _STAGE_PALETTE[s_idx % len(_STAGE_PALETTE)],
                }
            )
        y_cursor += n_rows * row_step + stage_gap

    updated_nodes = [{**n, "position": pos_by_id.get(n["id"], n.get("position", {"x": 80.0, "y": 95.0}))} for n in nodes]
    return {"nodes": updated_nodes, "edges": edges, "frames": frames}


def _build_resnet_cig(
    variant: str = "resnet50",
    num_classes: int = 1000,
    input_size: int = 224,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Construct canonical ResNet-18 or ResNet-50 CIG + weight map matching torchvision layout."""
    is_50 = variant == "resnet50"
    stage_blocks = [3, 4, 6, 3] if is_50 else [2, 2, 2, 2]
    stage_widths = [64, 128, 256, 512]
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    weight_map: list[dict[str, Any]] = []

    def add_n(nid: str, cid: str, x: float, y: float, params: dict[str, Any], label: str, src_keys: list[str] | None = None) -> None:
        prov = {"module_path": nid, "weight_keys": src_keys or []}
        nodes.append(_mk_node(nid, cid, x, y, params, label, provenance=prov))
        if src_keys:
            weight_map.append({
                "node_id": nid,
                "target_attr": nid,
                "source_keys": src_keys,
                "target_keys": [],
                "params_count": 0,
                "status": "reused",
            })

    def add_e(fn: str, tn: str, fp: str = "out", tp: str = "in") -> None:
        edges.append(_mk_edge(f"e_{len(edges) + 1}", fn, fp, tn, tp))

    add_n("in_1", "input_image", 40, 200, {"channels": 3, "height": input_size, "width": input_size}, "RGB Input")
    add_n("stem_conv", "conv2d", 260, 200, {"out_channels": 64, "kernel_size": [7, 7], "stride": [2, 2], "padding": [3, 3], "bias": False}, "Stem Conv 7x7", ["conv1.weight"])
    add_n("stem_bn", "batch_norm2d", 470, 200, {}, "Stem BN", ["bn1.weight", "bn1.bias", "bn1.running_mean", "bn1.running_var"])
    add_n("stem_relu", "relu", 670, 200, {}, "Stem ReLU")
    add_n("stem_pool", "max_pool2d", 870, 200, {"kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "MaxPool 3x3")
    add_e("in_1", "stem_conv")
    add_e("stem_conv", "stem_bn")
    add_e("stem_bn", "stem_relu")
    add_e("stem_relu", "stem_pool")

    prev_node = "stem_pool"
    cur_c = 64
    x_cursor = 1100.0
    stage_colors = ["#38BDF8", "#A78BFA", "#2DD4BF", "#F472B6"]

    for s_idx, (num_b, base_w) in enumerate(zip(stage_blocks, stage_widths), start=1):
        stage_node_ids: list[str] = []
        expansion = 4 if is_50 else 1
        out_c = base_w * expansion
        for b_idx in range(num_b):
            stride = 2 if (s_idx > 1 and b_idx == 0) else 1
            prefix = f"s{s_idx}_b{b_idx}"
            hf_prefix = f"layer{s_idx}.{b_idx}"
            skip_source = prev_node

            if is_50:
                add_n(f"{prefix}_c1", "conv2d", x_cursor, 120, {"out_channels": base_w, "kernel_size": [1, 1], "stride": [1, 1], "padding": [0, 0], "bias": False}, f"L{s_idx}.{b_idx} Conv1x1", [f"{hf_prefix}.conv1.weight"])
                add_n(f"{prefix}_bn1", "batch_norm2d", x_cursor + 180, 120, {}, "BN1", [f"{hf_prefix}.bn1.weight", f"{hf_prefix}.bn1.bias", f"{hf_prefix}.bn1.running_mean", f"{hf_prefix}.bn1.running_var"])
                add_n(f"{prefix}_r1", "relu", x_cursor + 340, 120, {}, "ReLU1")
                add_n(f"{prefix}_c2", "conv2d", x_cursor + 500, 120, {"out_channels": base_w, "kernel_size": [3, 3], "stride": [stride, stride], "padding": [1, 1], "bias": False}, f"L{s_idx}.{b_idx} Conv3x3", [f"{hf_prefix}.conv2.weight"])
                add_n(f"{prefix}_bn2", "batch_norm2d", x_cursor + 680, 120, {}, "BN2", [f"{hf_prefix}.bn2.weight", f"{hf_prefix}.bn2.bias", f"{hf_prefix}.bn2.running_mean", f"{hf_prefix}.bn2.running_var"])
                add_n(f"{prefix}_r2", "relu", x_cursor + 840, 120, {}, "ReLU2")
                add_n(f"{prefix}_c3", "conv2d", x_cursor + 1000, 120, {"out_channels": out_c, "kernel_size": [1, 1], "stride": [1, 1], "padding": [0, 0], "bias": False}, f"L{s_idx}.{b_idx} Proj1x1", [f"{hf_prefix}.conv3.weight"])
                add_n(f"{prefix}_bn3", "batch_norm2d", x_cursor + 1180, 120, {}, "BN3", [f"{hf_prefix}.bn3.weight", f"{hf_prefix}.bn3.bias", f"{hf_prefix}.bn3.running_mean", f"{hf_prefix}.bn3.running_var"])
                add_e(prev_node, f"{prefix}_c1")
                add_e(f"{prefix}_c1", f"{prefix}_bn1")
                add_e(f"{prefix}_bn1", f"{prefix}_r1")
                add_e(f"{prefix}_r1", f"{prefix}_c2")
                add_e(f"{prefix}_c2", f"{prefix}_bn2")
                add_e(f"{prefix}_bn2", f"{prefix}_r2")
                add_e(f"{prefix}_r2", f"{prefix}_c3")
                add_e(f"{prefix}_c3", f"{prefix}_bn3")
                main_tail = f"{prefix}_bn3"
                block_ids = [f"{prefix}_c1", f"{prefix}_bn1", f"{prefix}_r1", f"{prefix}_c2", f"{prefix}_bn2", f"{prefix}_r2", f"{prefix}_c3", f"{prefix}_bn3"]
                block_w = 1360.0
            else:
                add_n(f"{prefix}_c1", "conv2d", x_cursor, 120, {"out_channels": base_w, "kernel_size": [3, 3], "stride": [stride, stride], "padding": [1, 1], "bias": False}, f"L{s_idx}.{b_idx} Conv1", [f"{hf_prefix}.conv1.weight"])
                add_n(f"{prefix}_bn1", "batch_norm2d", x_cursor + 190, 120, {}, "BN1", [f"{hf_prefix}.bn1.weight", f"{hf_prefix}.bn1.bias", f"{hf_prefix}.bn1.running_mean", f"{hf_prefix}.bn1.running_var"])
                add_n(f"{prefix}_r1", "relu", x_cursor + 370, 120, {}, "ReLU1")
                add_n(f"{prefix}_c2", "conv2d", x_cursor + 550, 120, {"out_channels": out_c, "kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1], "bias": False}, f"L{s_idx}.{b_idx} Conv2", [f"{hf_prefix}.conv2.weight"])
                add_n(f"{prefix}_bn2", "batch_norm2d", x_cursor + 740, 120, {}, "BN2", [f"{hf_prefix}.bn2.weight", f"{hf_prefix}.bn2.bias", f"{hf_prefix}.bn2.running_mean", f"{hf_prefix}.bn2.running_var"])
                add_e(prev_node, f"{prefix}_c1")
                add_e(f"{prefix}_c1", f"{prefix}_bn1")
                add_e(f"{prefix}_bn1", f"{prefix}_r1")
                add_e(f"{prefix}_r1", f"{prefix}_c2")
                add_e(f"{prefix}_c2", f"{prefix}_bn2")
                main_tail = f"{prefix}_bn2"
                block_ids = [f"{prefix}_c1", f"{prefix}_bn1", f"{prefix}_r1", f"{prefix}_c2", f"{prefix}_bn2"]
                block_w = 920.0

            if stride != 1 or cur_c != out_c:
                add_n(f"{prefix}_ds_conv", "conv2d", x_cursor + 360, 320, {"out_channels": out_c, "kernel_size": [1, 1], "stride": [stride, stride], "padding": [0, 0], "bias": False}, "Downsample", [f"{hf_prefix}.downsample.0.weight"])
                add_n(f"{prefix}_ds_bn", "batch_norm2d", x_cursor + 560, 320, {}, "DS BN", [f"{hf_prefix}.downsample.1.weight", f"{hf_prefix}.downsample.1.bias", f"{hf_prefix}.downsample.1.running_mean", f"{hf_prefix}.downsample.1.running_var"])
                add_e(prev_node, f"{prefix}_ds_conv")
                add_e(f"{prefix}_ds_conv", f"{prefix}_ds_bn")
                skip_source = f"{prefix}_ds_bn"
                block_ids.extend([f"{prefix}_ds_conv", f"{prefix}_ds_bn"])

            add_n(f"{prefix}_add", "residual_add", x_cursor + block_w, 200, {}, "Skip Add")
            add_n(f"{prefix}_out_relu", "relu", x_cursor + block_w + 170, 200, {}, "Out ReLU")
            add_e(main_tail, f"{prefix}_add", tp="main")
            add_e(skip_source, f"{prefix}_add", tp="skip")
            add_e(f"{prefix}_add", f"{prefix}_out_relu")
            block_ids.extend([f"{prefix}_add", f"{prefix}_out_relu"])
            stage_node_ids.extend(block_ids)

            prev_node = f"{prefix}_out_relu"
            cur_c = out_c
            x_cursor += block_w + 360.0

        frames.append({
            "id": f"frame_stage_{s_idx}",
            "title": f"ResNet Stage {s_idx} ({num_b} blocks)",
            "node_ids": stage_node_ids,
            "collapsed": True,
            "color": stage_colors[s_idx - 1],
        })

    add_n("avgpool", "global_avg_pool2d", x_cursor, 200, {"flatten_out": True}, "Global Avg Pool")
    add_n("fc", "head_image_classification", x_cursor + 230, 200, {"num_classes": num_classes}, f"{num_classes}-Class Head", ["fc.weight", "fc.bias"])
    add_e(prev_node, "avgpool")
    add_e("avgpool", "fc")

    draft = {
        "dataset_id": f"ds_imported_{variant}",
        "name": f"Imported {variant.upper()}",
        "modality": "image",
        "task": "image_classification",
        "input_layout": "NCHW",
        "input_shape": ["B", 3, input_size, input_size],
        "num_classes": num_classes,
        "class_names": [f"class_{i}" for i in range(num_classes)],
        "split_strategy": "stratified",
        "split_ratios": [0.7, 0.15, 0.15],
        "is_provisional": True,
    }
    return {"nodes": nodes, "edges": edges, "frames": frames}, draft, weight_map


def _build_vit_cig(
    num_layers: int = 4,
    embed_dim: int = 192,
    num_heads: int = 3,
    mlp_ratio: int = 4,
    patch_size: int = 16,
    input_size: int = 224,
    num_classes: int = 1000,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Construct canonical ViT CIG + weight map matching standard transformer encoder layout."""
    num_tokens = (input_size // patch_size) ** 2 + 1
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    weight_map: list[dict[str, Any]] = []

    def add_n(nid: str, cid: str, x: float, y: float, params: dict[str, Any], label: str, src_keys: list[str] | None = None) -> None:
        nodes.append(_mk_node(nid, cid, x, y, params, label, provenance={"module_path": nid, "weight_keys": src_keys or []}))
        if src_keys:
            weight_map.append({"node_id": nid, "target_attr": nid, "source_keys": src_keys, "target_keys": [], "params_count": 0, "status": "reused"})

    def add_e(fn: str, tn: str, tp: str = "in") -> None:
        edges.append(_mk_edge(f"e_{len(edges) + 1}", fn, "out", tn, tp))

    add_n("in_1", "input_image", 40, 200, {"channels": 3, "height": input_size, "width": input_size}, "RGB Input")
    add_n("patch", "patch_embed", 260, 200, {"patch_size": patch_size, "embed_dim": embed_dim}, "PatchEmbed", ["embeddings.patch_embeddings.projection.weight", "embeddings.patch_embeddings.projection.bias"])
    add_n("cls_tok", "cls_token_prepend", 480, 200, {}, "[CLS] Prepend", ["embeddings.cls_token"])
    add_n("pos_emb", "pos_encoding_learned", 700, 200, {"max_len": num_tokens}, "Learned PosEmbed", ["embeddings.position_embeddings"])
    add_e("in_1", "patch")
    add_e("patch", "cls_tok")
    add_e("cls_tok", "pos_emb")

    prev = "pos_emb"
    x_cur = 930.0
    for idx in range(num_layers):
        p = f"enc_{idx}"
        hf = f"encoder.layer.{idx}"
        add_n(f"{p}_ln1", "layer_norm", x_cur, 110, {}, f"Block {idx} LN1", [f"{hf}.layernorm_before.weight", f"{hf}.layernorm_before.bias"])
        add_n(f"{p}_attn", "multihead_attention", x_cur + 200, 110, {"num_heads": num_heads, "dropout": 0.0}, f"Block {idx} Attn", [f"{hf}.attention.in_proj_weight", f"{hf}.attention.in_proj_bias", f"{hf}.attention.out_proj.weight", f"{hf}.attention.out_proj.bias"])
        add_n(f"{p}_add1", "residual_add", x_cur + 410, 200, {}, "Attn Residual")
        add_n(f"{p}_ln2", "layer_norm", x_cur + 600, 110, {}, f"Block {idx} LN2", [f"{hf}.layernorm_after.weight", f"{hf}.layernorm_after.bias"])
        add_n(f"{p}_fc1", "linear", x_cur + 790, 110, {"out_features": embed_dim * mlp_ratio}, "MLP Up", [f"{hf}.intermediate.dense.weight", f"{hf}.intermediate.dense.bias"])
        add_n(f"{p}_gelu", "gelu", x_cur + 970, 110, {}, "GELU")
        add_n(f"{p}_fc2", "linear", x_cur + 1140, 110, {"out_features": embed_dim}, "MLP Down", [f"{hf}.output.dense.weight", f"{hf}.output.dense.bias"])
        add_n(f"{p}_add2", "residual_add", x_cur + 1340, 200, {}, "FFN Residual")
        add_e(prev, f"{p}_ln1")
        add_e(f"{p}_ln1", f"{p}_attn", tp="query")
        add_e(f"{p}_attn", f"{p}_add1", tp="main")
        add_e(prev, f"{p}_add1", tp="skip")
        add_e(f"{p}_add1", f"{p}_ln2")
        add_e(f"{p}_ln2", f"{p}_fc1")
        add_e(f"{p}_fc1", f"{p}_gelu")
        add_e(f"{p}_gelu", f"{p}_fc2")
        add_e(f"{p}_fc2", f"{p}_add2", tp="main")
        add_e(f"{p}_add1", f"{p}_add2", tp="skip")
        frames.append({
            "id": f"frame_vit_{idx}",
            "title": f"ViT Encoder {idx}",
            "node_ids": [f"{p}_ln1", f"{p}_attn", f"{p}_add1", f"{p}_ln2", f"{p}_fc1", f"{p}_gelu", f"{p}_fc2", f"{p}_add2"],
            "collapsed": idx > 0,
            "color": "#F472B6",
        })
        prev = f"{p}_add2"
        x_cur += 1560.0

    add_n("norm_post", "layer_norm", x_cur, 200, {}, "Final LayerNorm", ["layernorm.weight", "layernorm.bias"])
    add_n("tr_bdt", "transpose", x_cur + 200, 200, {"dim0": 1, "dim1": 2}, "Transpose BDT")
    add_n("unsq", "unsqueeze", x_cur + 390, 200, {"dim": 3}, "Expand 4D")
    add_n("pool_tok", "global_avg_pool2d", x_cur + 580, 200, {"flatten_out": True}, "Pool Tokens")
    add_n("classifier", "head_image_classification", x_cur + 790, 200, {"num_classes": num_classes}, f"{num_classes}-Class Head", ["classifier.weight", "classifier.bias"])
    add_e(prev, "norm_post")
    add_e("norm_post", "tr_bdt")
    add_e("tr_bdt", "unsq")
    add_e("unsq", "pool_tok")
    add_e("pool_tok", "classifier")

    draft = {
        "dataset_id": "ds_imported_vit_tiny",
        "name": "Imported ViT-Tiny",
        "modality": "image",
        "task": "image_classification",
        "input_layout": "NCHW",
        "input_shape": ["B", 3, input_size, input_size],
        "num_classes": num_classes,
        "class_names": [f"class_{i}" for i in range(num_classes)],
        "split_strategy": "stratified",
        "split_ratios": [0.7, 0.15, 0.15],
        "is_provisional": True,
    }
    return {"nodes": nodes, "edges": edges, "frames": frames}, draft, weight_map


def _build_bert_cig(
    num_layers: int = 2,
    hidden_size: int = 128,
    num_heads: int = 4,
    vocab_size: int = 30522,
    seq_len: int = 128,
    num_classes: int = 4,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Construct canonical BERT-Tiny sequence encoder CIG + weight map."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    weight_map: list[dict[str, Any]] = []

    def add_n(nid: str, cid: str, x: float, y: float, params: dict[str, Any], label: str, src_keys: list[str] | None = None) -> None:
        nodes.append(_mk_node(nid, cid, x, y, params, label, provenance={"module_path": nid, "weight_keys": src_keys or []}))
        if src_keys:
            weight_map.append({"node_id": nid, "target_attr": nid, "source_keys": src_keys, "target_keys": [], "params_count": 0, "status": "reused"})

    def add_e(fn: str, tn: str, tp: str = "in") -> None:
        edges.append(_mk_edge(f"e_{len(edges) + 1}", fn, "out", tn, tp))

    add_n("tok_in", "input_sequence", 40, 200, {"seq_len": seq_len, "is_token_ids": True}, "Token IDs")
    add_n("emb", "embedding", 260, 200, {"num_embeddings": vocab_size, "embedding_dim": hidden_size}, "Token Emb", ["embeddings.word_embeddings.weight"])
    add_n("pos", "pos_encoding_learned", 480, 200, {"max_len": 512}, "Pos Embed", ["embeddings.position_embeddings.weight"])
    add_e("tok_in", "emb")
    add_e("emb", "pos")

    prev = "pos"
    x_cur = 710.0
    for idx in range(num_layers):
        p = f"bert_{idx}"
        hf = f"encoder.layer.{idx}"
        add_n(f"{p}_ln1", "layer_norm", x_cur, 110, {}, f"Enc {idx} LN1", [f"{hf}.ln1.weight", f"{hf}.ln1.bias"])
        add_n(f"{p}_attn", "multihead_attention", x_cur + 190, 110, {"num_heads": num_heads, "dropout": 0.0}, f"Enc {idx} Attn", [f"{hf}.attn.in_proj_weight", f"{hf}.attn.in_proj_bias", f"{hf}.attn.out_proj.weight", f"{hf}.attn.out_proj.bias"])
        add_n(f"{p}_add1", "residual_add", x_cur + 390, 200, {}, "Attn Residual")
        add_n(f"{p}_ln2", "layer_norm", x_cur + 580, 110, {}, f"Enc {idx} LN2", [f"{hf}.ln2.weight", f"{hf}.ln2.bias"])
        add_n(f"{p}_fc1", "linear", x_cur + 770, 110, {"out_features": hidden_size * 4}, "FFN Up", [f"{hf}.ffn1.weight", f"{hf}.ffn1.bias"])
        add_n(f"{p}_gelu", "gelu", x_cur + 950, 110, {}, "GELU")
        add_n(f"{p}_fc2", "linear", x_cur + 1120, 110, {"out_features": hidden_size}, "FFN Down", [f"{hf}.ffn2.weight", f"{hf}.ffn2.bias"])
        add_n(f"{p}_add2", "residual_add", x_cur + 1320, 200, {}, "FFN Residual")
        add_e(prev, f"{p}_ln1")
        add_e(f"{p}_ln1", f"{p}_attn", tp="query")
        add_e(f"{p}_attn", f"{p}_add1", tp="main")
        add_e(prev, f"{p}_add1", tp="skip")
        add_e(f"{p}_add1", f"{p}_ln2")
        add_e(f"{p}_ln2", f"{p}_fc1")
        add_e(f"{p}_fc1", f"{p}_gelu")
        add_e(f"{p}_gelu", f"{p}_fc2")
        add_e(f"{p}_fc2", f"{p}_add2", tp="main")
        add_e(f"{p}_add1", f"{p}_add2", tp="skip")
        frames.append({
            "id": f"frame_bert_{idx}",
            "title": f"Encoder Block {idx}",
            "node_ids": [f"{p}_ln1", f"{p}_attn", f"{p}_add1", f"{p}_ln2", f"{p}_fc1", f"{p}_gelu", f"{p}_fc2", f"{p}_add2"],
            "collapsed": idx > 0,
            "color": "#818CF8",
        })
        prev = f"{p}_add2"
        x_cur += 1520.0

    add_n("classifier", "head_text_classification", x_cur, 200, {"num_classes": num_classes, "pooling": "cls"}, f"{num_classes}-Class Head", ["classifier.weight", "classifier.bias"])
    add_e(prev, "classifier")

    draft = {
        "dataset_id": "ds_imported_bert_tiny",
        "name": "Imported BERT-Tiny",
        "modality": "text",
        "task": "text_classification",
        "input_layout": "BTD",
        "input_shape": ["B", seq_len],
        "num_classes": num_classes,
        "class_names": [f"class_{i}" for i in range(num_classes)],
        "split_strategy": "stratified",
        "split_ratios": [0.7, 0.15, 0.15],
        "is_provisional": True,
    }
    return {"nodes": nodes, "edges": edges, "frames": frames}, draft, weight_map


def _build_mlp_cig(
    in_features: int = 32,
    hidden_dims: list[int] | None = None,
    num_classes: int = 4,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    dims = hidden_dims or [128, 64]
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    weight_map: list[dict[str, Any]] = []

    def add_n(nid: str, cid: str, x: float, params: dict[str, Any], label: str, src_keys: list[str] | None = None) -> None:
        nodes.append(_mk_node(nid, cid, x, 180, params, label, provenance={"module_path": nid, "weight_keys": src_keys or []}))
        if src_keys:
            weight_map.append({"node_id": nid, "target_attr": nid, "source_keys": src_keys, "target_keys": [], "params_count": 0, "status": "reused"})

    def add_e(fn: str, tn: str) -> None:
        edges.append(_mk_edge(f"e_{len(edges) + 1}", fn, "out", tn, "in"))

    add_n("tab_in", "input_tabular", 40, {"num_features": in_features}, f"{in_features} Features")
    prev = "tab_in"
    x_cur = 260.0
    for idx, hd in enumerate(dims):
        add_n(f"fc_{idx}", "linear", x_cur, {"out_features": hd}, f"Linear {hd}", [f"net.{idx}.linear.weight", f"net.{idx}.linear.bias"])
        add_n(f"ln_{idx}", "layer_norm", x_cur + 210, {}, f"LayerNorm {hd}", [f"net.{idx}.norm.weight", f"net.{idx}.norm.bias"])
        add_n(f"gelu_{idx}", "gelu", x_cur + 410, {}, "GELU")
        add_e(prev, f"fc_{idx}")
        add_e(f"fc_{idx}", f"ln_{idx}")
        add_e(f"ln_{idx}", f"gelu_{idx}")
        prev = f"gelu_{idx}"
        x_cur += 620.0
    add_n("head", "head_tabular_classification", x_cur, {"num_classes": num_classes}, f"{num_classes}-Class Head", ["head.weight", "head.bias"])
    add_e(prev, "head")

    draft = {
        "dataset_id": "ds_imported_mlp",
        "name": "Imported Tabular MLP",
        "modality": "tabular",
        "task": "tabular_classification",
        "input_layout": "BD",
        "input_shape": ["B", in_features],
        "num_classes": num_classes,
        "class_names": [f"class_{i}" for i in range(num_classes)],
        "split_strategy": "random",
        "split_ratios": [0.7, 0.15, 0.15],
        "is_provisional": True,
    }
    return {"nodes": nodes, "edges": edges, "frames": []}, draft, weight_map


class _ReferenceTorchResNet(nn.Module):
    """Independent canonical PyTorch ResNet implementation used to prove L1-L5 & weight round-trip equivalence."""

    def __init__(self, variant: str = "resnet50", num_classes: int = 1000) -> None:
        super().__init__()
        self.is_50 = variant == "resnet50"
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=False)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        blocks = [3, 4, 6, 3] if self.is_50 else [2, 2, 2, 2]
        widths = [64, 128, 256, 512]
        self.in_ch = 64
        self.layer1 = self._make_stage(widths[0], blocks[0], stride=1)
        self.layer2 = self._make_stage(widths[1], blocks[1], stride=2)
        self.layer3 = self._make_stage(widths[2], blocks[2], stride=2)
        self.layer4 = self._make_stage(widths[3], blocks[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * (4 if self.is_50 else 1), num_classes)

    def _make_stage(self, base_w: int, count: int, stride: int) -> nn.Sequential:
        layers = []
        expansion = 4 if self.is_50 else 1
        out_c = base_w * expansion
        for i in range(count):
            st = stride if i == 0 else 1
            ds = None
            if st != 1 or self.in_ch != out_c:
                ds = nn.Sequential(
                    nn.Conv2d(self.in_ch, out_c, kernel_size=1, stride=st, bias=False),
                    nn.BatchNorm2d(out_c),
                )
            layers.append(_ResBlock(self.in_ch, base_w, st, ds, bottleneck=self.is_50))
            self.in_ch = out_c
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


class _ResBlock(nn.Module):
    def __init__(self, in_c: int, base_w: int, stride: int, downsample: nn.Module | None, bottleneck: bool) -> None:
        super().__init__()
        self.bottleneck = bottleneck
        self.relu = nn.ReLU(inplace=False)
        self.downsample = downsample
        if bottleneck:
            self.conv1 = nn.Conv2d(in_c, base_w, kernel_size=1, bias=False)
            self.bn1 = nn.BatchNorm2d(base_w)
            self.conv2 = nn.Conv2d(base_w, base_w, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(base_w)
            self.conv3 = nn.Conv2d(base_w, base_w * 4, kernel_size=1, bias=False)
            self.bn3 = nn.BatchNorm2d(base_w * 4)
        else:
            self.conv1 = nn.Conv2d(in_c, base_w, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(base_w)
            self.conv2 = nn.Conv2d(base_w, base_w, kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(base_w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.downsample is None else self.downsample(x)
        if self.bottleneck:
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.relu(self.bn2(self.conv2(out)))
            out = self.bn3(self.conv3(out))
        else:
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class _ReferenceViTBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.layernorm_before = nn.LayerNorm(embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=0.0, bias=True, batch_first=True)
        self.layernorm_after = nn.LayerNorm(embed_dim)
        self.dense1 = nn.Linear(embed_dim, embed_dim * mlp_ratio)
        self.act = nn.GELU()
        self.dense2 = nn.Linear(embed_dim * mlp_ratio, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layernorm_before(x)
        attn_out, _ = self.attention(h, h, h, need_weights=False)
        x = x + attn_out
        h2 = self.dense2(self.act(self.dense1(self.layernorm_after(x))))
        return x + h2


class _ReferenceTorchViT(nn.Module):
    def __init__(self, num_layers: int = 4, embed_dim: int = 192, num_heads: int = 3, patch_size: int = 16, input_size: int = 224, num_classes: int = 1000) -> None:
        super().__init__()
        num_tokens = (input_size // patch_size) ** 2 + 1
        self.patch_proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        self.blocks = nn.ModuleList([_ReferenceViTBlock(embed_dim, num_heads) for _ in range(num_layers)])
        self.layernorm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.patch_proj(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tok.size(0), -1, -1)
        h = torch.cat((cls, tok), dim=1) + self.pos_embed[:, : tok.size(1) + 1, :]
        for blk in self.blocks:
            h = blk(h)
        h = self.layernorm(h)
        pooled = h.transpose(1, 2).unsqueeze(3).mean(dim=(2, 3))
        return self.classifier(pooled)


class _ReferenceTorchBert(nn.Module):
    def __init__(self, num_layers: int = 2, hidden_size: int = 128, num_heads: int = 4, vocab_size: int = 30522, num_classes: int = 4) -> None:
        super().__init__()
        self.word_emb = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Parameter(torch.zeros(1, 512, hidden_size))
        self.blocks = nn.ModuleList([_ReferenceViTBlock(hidden_size, num_heads) for _ in range(num_layers)])
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.word_emb(x) + self.pos_emb[:, : x.size(1), :]
        for blk in self.blocks:
            h = blk(h)
        return self.classifier(h[:, 0, :])


class _ReferenceTorchMLP(nn.Module):
    def __init__(self, in_features: int = 32, hidden_dims: list[int] | None = None, num_classes: int = 4) -> None:
        super().__init__()
        dims = hidden_dims or [128, 64]
        layers: list[nn.Module] = []
        cur = in_features
        for hd in dims:
            layers.append(nn.Sequential(nn.Linear(cur, hd), nn.LayerNorm(hd), nn.GELU()))
            cur = hd
        self.blocks = nn.ModuleList(layers)
        self.head = nn.Linear(cur, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def _reference_to_emitted_mapping(family: str, ref_state: dict[str, torch.Tensor], emitted_ir: dict[str, Any]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Build exact 1:1 tensor key mapping from reference state_dict -> emitted LayerLabModel state_dict."""
    attr_by_node = {n["id"]: n["attr_name"] for n in emitted_ir["nodes"]}
    src_to_dst: dict[str, str] = {}
    weight_map: list[dict[str, Any]] = []

    if family == "resnet":
        # Direct map per ResNet node id -> emitted attribute prefix
        for nid, attr in attr_by_node.items():
            pairs: list[tuple[str, str]] = []
            if nid == "stem_conv":
                pairs.append(("conv1.weight", f"{attr}.weight"))
            elif nid == "stem_bn":
                for p in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                    pairs.append((f"bn1.{p}", f"{attr}.{p}"))
            elif nid == "fc":
                pairs.extend([("fc.weight", f"{attr}.weight"), ("fc.bias", f"{attr}.bias")])
            else:
                m = re.match(r"^s(\d+)_b(\d+)_(.+)$", nid)
                if m:
                    s_idx, b_idx, role = m.groups()
                    pref = f"layer{s_idx}.{b_idx}"
                    if role in ("c1", "c2", "c3"):
                        pairs.append((f"{pref}.conv{role[1]}.weight", f"{attr}.weight"))
                    elif role in ("bn1", "bn2", "bn3"):
                        for p in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                            pairs.append((f"{pref}.bn{role[2]}.{p}", f"{attr}.{p}"))
                    elif role == "ds_conv":
                        pairs.append((f"{pref}.downsample.0.weight", f"{attr}.weight"))
                    elif role == "ds_bn":
                        for p in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                            pairs.append((f"{pref}.downsample.1.{p}", f"{attr}.{p}"))
            valid_pairs = [(sk, dk) for sk, dk in pairs if sk in ref_state]
            if valid_pairs:
                for sk, dk in valid_pairs:
                    src_to_dst[sk] = dk
                weight_map.append({
                    "node_id": nid,
                    "target_attr": attr,
                    "source_keys": [sk for sk, _ in valid_pairs],
                    "target_keys": [dk for _, dk in valid_pairs],
                    "params_count": sum(int(ref_state[sk].numel()) for sk, _ in valid_pairs if not sk.endswith(("running_mean", "running_var", "num_batches_tracked"))),
                    "status": "reused",
                })
    elif family == "vit":
        for nid, attr in attr_by_node.items():
            pairs = []
            if nid == "patch":
                pairs.extend([("patch_proj.weight", f"{attr}.proj.weight"), ("patch_proj.bias", f"{attr}.proj.bias")])
            elif nid == "cls_tok":
                pairs.append(("cls_token", f"{attr}.cls_token"))
            elif nid == "pos_emb":
                pairs.append(("pos_embed", f"{attr}.pos"))
            elif nid == "norm_post":
                pairs.extend([("layernorm.weight", f"{attr}.weight"), ("layernorm.bias", f"{attr}.bias")])
            elif nid == "classifier":
                pairs.extend([("classifier.weight", f"{attr}.weight"), ("classifier.bias", f"{attr}.bias")])
            else:
                m = re.match(r"^enc_(\d+)_(.+)$", nid)
                if m:
                    idx, role = m.groups()
                    pref = f"blocks.{idx}"
                    if role == "ln1":
                        pairs.extend([(f"{pref}.layernorm_before.weight", f"{attr}.weight"), (f"{pref}.layernorm_before.bias", f"{attr}.bias")])
                    elif role == "attn":
                        pairs.extend([
                            (f"{pref}.attention.in_proj_weight", f"{attr}.mha.in_proj_weight"),
                            (f"{pref}.attention.in_proj_bias", f"{attr}.mha.in_proj_bias"),
                            (f"{pref}.attention.out_proj.weight", f"{attr}.mha.out_proj.weight"),
                            (f"{pref}.attention.out_proj.bias", f"{attr}.mha.out_proj.bias"),
                        ])
                    elif role == "ln2":
                        pairs.extend([(f"{pref}.layernorm_after.weight", f"{attr}.weight"), (f"{pref}.layernorm_after.bias", f"{attr}.bias")])
                    elif role == "fc1":
                        pairs.extend([(f"{pref}.dense1.weight", f"{attr}.weight"), (f"{pref}.dense1.bias", f"{attr}.bias")])
                    elif role == "fc2":
                        pairs.extend([(f"{pref}.dense2.weight", f"{attr}.weight"), (f"{pref}.dense2.bias", f"{attr}.bias")])
            valid_pairs = [(sk, dk) for sk, dk in pairs if sk in ref_state]
            if valid_pairs:
                for sk, dk in valid_pairs:
                    src_to_dst[sk] = dk
                weight_map.append({
                    "node_id": nid,
                    "target_attr": attr,
                    "source_keys": [sk for sk, _ in valid_pairs],
                    "target_keys": [dk for _, dk in valid_pairs],
                    "params_count": sum(int(ref_state[sk].numel()) for sk, _ in valid_pairs),
                    "status": "reused",
                })
    elif family == "bert":
        for nid, attr in attr_by_node.items():
            pairs = []
            if nid == "emb":
                pairs.append(("word_emb.weight", f"{attr}.weight"))
            elif nid == "pos":
                pairs.append(("pos_emb", f"{attr}.pos"))
            elif nid == "classifier":
                pairs.extend([("classifier.weight", f"{attr}.fc.weight"), ("classifier.bias", f"{attr}.fc.bias")])
            else:
                m = re.match(r"^bert_(\d+)_(.+)$", nid)
                if m:
                    idx, role = m.groups()
                    pref = f"blocks.{idx}"
                    if role == "ln1":
                        pairs.extend([(f"{pref}.layernorm_before.weight", f"{attr}.weight"), (f"{pref}.layernorm_before.bias", f"{attr}.bias")])
                    elif role == "attn":
                        pairs.extend([
                            (f"{pref}.attention.in_proj_weight", f"{attr}.mha.in_proj_weight"),
                            (f"{pref}.attention.in_proj_bias", f"{attr}.mha.in_proj_bias"),
                            (f"{pref}.attention.out_proj.weight", f"{attr}.mha.out_proj.weight"),
                            (f"{pref}.attention.out_proj.bias", f"{attr}.mha.out_proj.bias"),
                        ])
                    elif role == "ln2":
                        pairs.extend([(f"{pref}.layernorm_after.weight", f"{attr}.weight"), (f"{pref}.layernorm_after.bias", f"{attr}.bias")])
                    elif role == "fc1":
                        pairs.extend([(f"{pref}.dense1.weight", f"{attr}.weight"), (f"{pref}.dense1.bias", f"{attr}.bias")])
                    elif role == "fc2":
                        pairs.extend([(f"{pref}.dense2.weight", f"{attr}.weight"), (f"{pref}.dense2.bias", f"{attr}.bias")])
            valid_pairs = [(sk, dk) for sk, dk in pairs if sk in ref_state]
            if valid_pairs:
                for sk, dk in valid_pairs:
                    src_to_dst[sk] = dk
                weight_map.append({
                    "node_id": nid,
                    "target_attr": attr,
                    "source_keys": [sk for sk, _ in valid_pairs],
                    "target_keys": [dk for _, dk in valid_pairs],
                    "params_count": sum(int(ref_state[sk].numel()) for sk, _ in valid_pairs),
                    "status": "reused",
                })
    elif family == "mlp":
        for nid, attr in attr_by_node.items():
            pairs = []
            if nid == "head":
                pairs.extend([("head.weight", f"{attr}.weight"), ("head.bias", f"{attr}.bias")])
            else:
                m = re.match(r"^(fc|ln)_(\d+)$", nid)
                if m:
                    role, idx = m.groups()
                    sub = "0" if role == "fc" else "1"
                    pairs.extend([(f"blocks.{idx}.{sub}.weight", f"{attr}.weight"), (f"blocks.{idx}.{sub}.bias", f"{attr}.bias")])
            valid_pairs = [(sk, dk) for sk, dk in pairs if sk in ref_state]
            if valid_pairs:
                for sk, dk in valid_pairs:
                    src_to_dst[sk] = dk
                weight_map.append({
                    "node_id": nid,
                    "target_attr": attr,
                    "source_keys": [sk for sk, _ in valid_pairs],
                    "target_keys": [dk for _, dk in valid_pairs],
                    "params_count": sum(int(ref_state[sk].numel()) for sk, _ in valid_pairs),
                    "status": "reused",
                })
    return src_to_dst, weight_map


def build_reference_module(family: str, config: dict[str, Any] | None = None) -> nn.Module:
    cfg = config or {}
    if family == "resnet":
        return _ReferenceTorchResNet(
            variant=str(cfg.get("variant", "resnet50")),
            num_classes=int(cfg.get("num_classes", 1000)),
        )
    if family == "vit":
        return _ReferenceTorchViT(
            num_layers=int(cfg.get("num_hidden_layers", 4)),
            embed_dim=int(cfg.get("hidden_size", 192)),
            num_heads=int(cfg.get("num_attention_heads", 3)),
            patch_size=int(cfg.get("patch_size", 16)),
            input_size=int(cfg.get("image_size", 224)),
            num_classes=int(cfg.get("num_classes", 1000)),
        )
    if family == "bert":
        return _ReferenceTorchBert(
            num_layers=int(cfg.get("num_hidden_layers", 2)),
            hidden_size=int(cfg.get("hidden_size", 128)),
            num_heads=int(cfg.get("num_attention_heads", 4)),
            vocab_size=int(cfg.get("vocab_size", 30522)),
            num_classes=int(cfg.get("num_classes", 4)),
        )
    if family == "mlp":
        return _ReferenceTorchMLP(
            in_features=int(cfg.get("in_features", 32)),
            hidden_dims=list(cfg.get("hidden_dims", [128, 64])),
            num_classes=int(cfg.get("num_classes", 4)),
        )
    raise ValueError(f"Unsupported reference family: {family}")


def _build_structural_zoo_graph(
    zoo_spec: dict[str, Any],
    *,
    num_classes: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a valid structural LayerLab CIG + dataset draft for any Zoo family."""
    family = str(zoo_spec["family"])
    variant = str(zoo_spec.get("variant", family))
    in_shape = list(zoo_spec.get("input_shape", ["B", 3, 224, 224]))
    in_layout = str(zoo_spec.get("input_layout", "NCHW"))
    task = str(zoo_spec.get("task", "image_classification"))
    target_c = int(num_classes or (1 if "regression" in task else 10))
    if family == "cnn_cls":
        img_sz = int(in_shape[2]) if len(in_shape) >= 4 else 224
        res_variant = "resnet50" if any(k in variant for k in ("50", "101", "152", "resnext", "nfnet")) else "resnet18"
        graph, draft, _ = _build_resnet_cig(variant=res_variant, num_classes=target_c, input_size=img_sz)
        draft["name"] = zoo_spec["name"]
        return graph, draft

    if family == "vit_struct":
        img_sz = int(in_shape[2]) if len(in_shape) >= 4 else 224
        layers = 6 if any(k in variant for k in ("base", "large", "uni", "virchow", "gigapath", "conch")) else 4
        graph, draft, _ = _build_vit_cig(
            num_layers=layers,
            embed_dim=192,
            num_heads=3,
            patch_size=16,
            input_size=img_sz,
            num_classes=target_c,
        )
        draft["name"] = zoo_spec["name"]
        return graph, draft

    tpl_key = {
        "cnn_seg": "seg_conv_transpose",
        "detector": "detection_head_cnn",
        "timeseries": "bilstm_text" if "classification" in task else "tabular_regressor",
        "autoencoder": "seg_conv_transpose",
    }.get(family, "resnet_block")

    if family == "timeseries" and in_layout == "BTD":
        seq_len = int(in_shape[1]) if len(in_shape) >= 2 else 64
        feat_d = int(in_shape[2]) if len(in_shape) >= 3 else 8
        out_cid = "head_text_classification" if "classification" in task else "head_tabular_regression"
        out_params = {"num_classes": target_c, "pooling": "mean"} if "classification" in task else {"out_features": 1}
        nodes = [
            _mk_node("in_1", "input_sequence", 40, 180, {"seq_len": seq_len, "is_token_ids": False, "embed_dim": feat_d}, "Series Input"),
            _mk_node("proj", "linear", 280, 180, {"out_features": 64}, "Patch / Feature Proj"),
            _mk_node("ln1", "layer_norm", 510, 180, {}, "LayerNorm 1"),
            _mk_node("attn", "self_attention", 740, 180, {"num_heads": 4, "dropout": 0.1}, "Temporal Attn"),
            _mk_node("ln2", "layer_norm", 970, 180, {}, "LayerNorm 2"),
            _mk_node("head", out_cid, 1210, 180, out_params, "Forecast Head" if "regression" in task else "Classifier Head"),
        ]
        if "regression" in task:
            nodes.insert(5, _mk_node("pool_tr", "transpose", 1090, 180, {"dim0": 1, "dim1": 2}, "Transpose BDT"))
            nodes.insert(6, _mk_node("flat_t", "flatten", 1210, 180, {"start_dim": 1, "end_dim": -1}, "Flatten"))
            nodes[7]["position"] = {"x": 1440.0, "y": 180.0}
        edges = [_mk_edge(f"e_{i+1}", nodes[i]["id"], "out", nodes[i + 1]["id"], "in") for i in range(len(nodes) - 1)]
        draft = {
            "dataset_id": f"ds_zoo_{variant}",
            "name": zoo_spec["name"],
            "modality": "tabular",
            "task": task,
            "input_layout": "BTD",
            "input_shape": ["B", seq_len, feat_d],
            "num_classes": target_c,
            "class_names": [f"class_{i}" for i in range(max(1, target_c))],
            "split_strategy": "chronological",
            "split_ratios": [0.7, 0.15, 0.15],
            "is_provisional": True,
        }
        return {"nodes": nodes, "edges": edges, "frames": []}, draft

    tpl = TEMPLATES[tpl_key]
    graph = json.loads(json.dumps(tpl["graph"]))
    draft = json.loads(json.dumps(tpl["dataset_draft"]))
    img_sz = int(in_shape[2]) if len(in_shape) >= 4 else 128
    for n in graph["nodes"]:
        if n["catalog_id"] == "input_image":
            n["arch_params"]["channels"] = 3
            n["arch_params"]["height"] = img_sz
            n["arch_params"]["width"] = img_sz
        elif n["catalog_id"].startswith("head_") and "num_classes" in n["arch_params"]:
            n["arch_params"]["num_classes"] = target_c
    draft["name"] = zoo_spec["name"]
    draft["task"] = task
    draft["modality"] = "image" if in_layout == "NCHW" else draft.get("modality", "image")
    draft["input_layout"] = in_layout
    draft["input_shape"] = ["B", 3, img_sz, img_sz] if in_layout == "NCHW" else in_shape
    draft["num_classes"] = target_c
    draft["is_provisional"] = True
    return graph, draft


class ModelCacheManager:
    """Manages local pretrained checkpoint cache, offline mode, and integrity checks (FR-M08-09)."""

    def __init__(self, data_dir: Path | None = None) -> None:
        base = data_dir or Path(os.environ.get("LAYERLAB_DATA_DIR", Path.cwd() / "data"))
        self.cache_dir = (base / "model_cache").resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.cache_dir / "cache_index.json"
        if not self.index_path.exists():
            self._write_index({"offline_mode": True, "entries": {}})

    def _read_index(self) -> dict[str, Any]:
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"offline_mode": True, "entries": {}}

    def _write_index(self, idx: dict[str, Any]) -> None:
        self.index_path.write_text(json.dumps(idx, indent=2), encoding="utf-8")

    def get_settings(self) -> dict[str, Any]:
        idx = self._read_index()
        return {"offline_mode": bool(idx.get("offline_mode", True)), "cache_dir": str(self.cache_dir)}

    def update_settings(self, offline_mode: bool | None = None) -> dict[str, Any]:
        idx = self._read_index()
        if offline_mode is not None:
            idx["offline_mode"] = bool(offline_mode)
            self._write_index(idx)
        return self.get_settings()

    def list_entries(self) -> list[dict[str, Any]]:
        idx = self._read_index()
        return list(idx.get("entries", {}).values())

    def get_entry(self, model_id: str) -> dict[str, Any] | None:
        return self._read_index().get("entries", {}).get(model_id)

    def ensure_zoo_cached(self, model_id: str, offline_mode: bool | None = None) -> dict[str, Any]:
        """Return cached model files or materialize deterministic local reference checkpoint if allowed."""
        idx = self._read_index()
        eff_offline = bool(idx.get("offline_mode", True)) if offline_mode is None else offline_mode
        existing = idx.get("entries", {}).get(model_id)
        if existing and existing.get("weights_path") and Path(existing["weights_path"]).exists():
            return existing

        zoo_spec = next((m for m in MODEL_ZOO_CATALOG if m["model_id"] == model_id), None)
        if zoo_spec is None:
            if eff_offline:
                raise ValueError(f"Offline mode active: remote model '{model_id}' is not present in local cache.")
            raise ValueError(f"Unknown model '{model_id}'; supply local config.json + .safetensors or enable local Zoo.")

        if zoo_spec.get("fidelity_tier") != "exact":
            if eff_offline and zoo_spec.get("availability") != "architecture_template":
                raise ValueError(
                    f"Weights for '{zoo_spec['name']}' are not cached locally yet. Click 'Download Weights' first."
                )
            safe_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", model_id)
            mdir = self.cache_dir / safe_slug
            mdir.mkdir(parents=True, exist_ok=True)
            cfg_path = mdir / "config.json"
            cfg_bytes = json.dumps(zoo_spec["config"], indent=2).encode("utf-8")
            cfg_path.write_bytes(cfg_bytes)
            return {
                "model_id": model_id,
                "source_format": zoo_spec["source_format"],
                "family": zoo_spec["family"],
                "license": zoo_spec["license"],
                "fidelity_tier": zoo_spec["fidelity_tier"],
                "config_path": str(cfg_path),
                "weights_path": None,
                "sha256": "",
                "size_bytes": len(cfg_bytes),
                "params_count": int(zoo_spec.get("params_estimate", 0)),
                "cached_at": _now_iso(),
            }

        # Local canonical exact-roundtrip zoo models materialize deterministically without network access
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", model_id)
        mdir = self.cache_dir / safe_slug
        mdir.mkdir(parents=True, exist_ok=True)
        cfg_path = mdir / "config.json"
        w_path = mdir / "model.safetensors"

        torch.manual_seed(2026)
        ref_mod = build_reference_module(zoo_spec["family"], zoo_spec["config"])
        with torch.no_grad():
            for name, p in ref_mod.named_parameters():
                if p.is_floating_point() and "bias" not in name and "pos" not in name and "cls" not in name:
                    nn.init.normal_(p, mean=0.0, std=0.02)
            ref_mod.train()
            if zoo_spec["input_layout"] == "BTD":
                _ = ref_mod(torch.randint(0, 100, (2, 16)))
            elif zoo_spec["input_layout"] == "BD":
                _ = ref_mod(torch.randn(2, int(zoo_spec["input_shape"][1])))
            else:
                _ = ref_mod(torch.randn(2, 3, int(zoo_spec["input_shape"][2]), int(zoo_spec["input_shape"][3])))
            ref_mod.eval()

        state = {k: v.detach().cpu().contiguous() for k, v in ref_mod.state_dict().items()}
        safetensors_save_file(state, str(w_path))
        cfg_bytes = json.dumps(zoo_spec["config"], indent=2).encode("utf-8")
        cfg_path.write_bytes(cfg_bytes)
        w_bytes = w_path.read_bytes()
        sha = hashlib.sha256(w_bytes).hexdigest()

        entry = {
            "model_id": model_id,
            "source_format": zoo_spec["source_format"],
            "family": zoo_spec["family"],
            "license": zoo_spec["license"],
            "fidelity_tier": zoo_spec["fidelity_tier"],
            "config_path": str(cfg_path),
            "weights_path": str(w_path),
            "sha256": sha,
            "size_bytes": len(w_bytes) + len(cfg_bytes),
            "params_count": sum(int(t.numel()) for t in ref_state_params(state)),
            "cached_at": _now_iso(),
        }
        idx.setdefault("entries", {})[model_id] = entry
        self._write_index(idx)
        return entry

    def download_zoo_weights(
        self,
        model_id: str,
        *,
        hf_token: str | None = None,
        prefer_remote: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        """Download & store model weights into local cache on demand."""
        zoo_spec = next((m for m in MODEL_ZOO_CATALOG if m["model_id"] == model_id), None)
        if zoo_spec is None:
            raise ValueError(f"Model '{model_id}' is not registered in the LayerLab model catalog.")
        if zoo_spec.get("availability") == "architecture_template":
            raise ValueError(f"'{zoo_spec['name']}' is an architecture starter template; click 'Use Architecture' to load it directly.")
        if zoo_spec.get("availability") == "gated_hf" and not (hf_token and hf_token.strip()):
            raise ValueError(
                f"'{zoo_spec['name']}' ({zoo_spec.get('hf_repo')}) is a gated HuggingFace repo. Accept the model license on HuggingFace and provide an HF Token to download."
            )

        if not force:
            existing = self.get_entry(model_id)
            if existing and existing.get("weights_path") and Path(existing["weights_path"]).exists():
                return {**existing, "already_cached": True}

        if force:
            self.prune_entry(model_id)

        is_exact = zoo_spec.get("fidelity_tier") == "exact"
        if is_exact:
            entry = self.ensure_zoo_cached(model_id, offline_mode=True)
            idx = self._read_index()
            entry = dict(idx["entries"][model_id])
            entry.setdefault("weight_source", "local_reference")
            entry["already_cached"] = False
        else:
            safe_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", model_id)
            mdir = self.cache_dir / safe_slug
            mdir.mkdir(parents=True, exist_ok=True)
            cfg_path = mdir / "config.json"
            cfg_bytes = json.dumps(zoo_spec["config"], indent=2).encode("utf-8")
            cfg_path.write_bytes(cfg_bytes)
            idx = self._read_index()
            entry = {
                "model_id": model_id,
                "source_format": zoo_spec["source_format"],
                "family": zoo_spec["family"],
                "license": zoo_spec["license"],
                "fidelity_tier": zoo_spec["fidelity_tier"],
                "config_path": str(cfg_path),
                "weights_path": "",
                "sha256": "",
                "size_bytes": len(cfg_bytes),
                "params_count": int(zoo_spec.get("params_estimate", 0)),
                "cached_at": _now_iso(),
                "weight_source": "remote_hub",
                "already_cached": False,
            }

        weights_url = zoo_spec.get("weights_url")
        if prefer_remote and weights_url:
            mdir = Path(entry["config_path"]).parent
            ext = Path(weights_url.split("?")[0]).suffix or ".bin"
            target_name = f"remote_model{ext}" if is_exact else f"model_weights{ext}"
            dl_path = mdir / target_name
            headers = {"User-Agent": "LayerLab-Studio/1.0"}
            if hf_token and hf_token.strip():
                headers["Authorization"] = f"Bearer {hf_token.strip()}"
            try:
                req = urllib.request.Request(weights_url, headers=headers)
                h = hashlib.sha256()
                total_dl = 0
                first_chunk = b""
                with urllib.request.urlopen(req, timeout=45) as resp, dl_path.open("wb") as out_f:
                    while True:
                        chunk = resp.read(512 * 1024)
                        if not chunk:
                            break
                        total_dl += len(chunk)
                        if total_dl > MAX_REMOTE_DOWNLOAD_BYTES:
                            raise ImportSecurityError("SEC-SIZE", "Remote weight download exceeds 1.5 GiB safety cap")
                        if not first_chunk:
                            first_chunk = chunk[:64]
                        h.update(chunk)
                        out_f.write(chunk)
                if ext == ".safetensors":
                    validate_safetensors_bytes(dl_path.read_bytes())
                elif ext in (".bin", ".pt", ".pth", ".ckpt") and not first_chunk.startswith(b"PK") and total_dl < 64:
                    raise ImportSecurityError("SEC-CORRUPT", "Downloaded checkpoint header is invalid or HTML error page")
                dl_sha = h.hexdigest()
                if is_exact:
                    entry["remote_weights_path"] = str(dl_path)
                    entry["remote_sha256"] = dl_sha
                    entry["size_bytes"] = int(entry.get("size_bytes", 0)) + total_dl
                else:
                    entry["weights_path"] = str(dl_path)
                    entry["sha256"] = dl_sha
                    entry["size_bytes"] = int(entry.get("size_bytes", 0)) + total_dl
                entry["source_url"] = weights_url
                entry["weight_source"] = "remote_hub"
                entry.pop("remote_fallback_reason", None)
            except (urllib.error.URLError, TimeoutError, OSError, ImportSecurityError) as exc:
                if dl_path.exists():
                    dl_path.unlink(missing_ok=True)
                if not is_exact:
                    raise ValueError(f"Download failed for '{zoo_spec['name']}': {exc}") from exc
                entry["weight_source"] = "local_reference"
                entry["remote_fallback_reason"] = str(exc)

        idx.setdefault("entries", {})[model_id] = entry
        self._write_index(idx)
        return entry

    def clear_cache(self) -> dict[str, Any]:
        """Delete all cached model weights from local disk and clear index entries."""
        idx = self._read_index()
        entries = idx.get("entries", {})
        cleared_count = len(entries)
        freed_bytes = 0
        for entry in entries.values():
            freed_bytes += int(entry.get("size_bytes", 0) or 0)
            wp = Path(entry.get("weights_path", ""))
            if wp.parent.exists() and wp.parent != self.cache_dir:
                shutil.rmtree(wp.parent, ignore_errors=True)
        for child in self.cache_dir.iterdir():
            if child.name == "cache_index.json":
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
        idx["entries"] = {}
        self._write_index(idx)
        return {"cleared": True, "cleared_count": cleared_count, "freed_bytes": freed_bytes}

    def verify_integrity(self, model_id: str) -> dict[str, Any]:
        entry = self.get_entry(model_id)
        if not entry:
            raise ValueError(f"Model '{model_id}' not found in cache")
        wp = Path(entry["weights_path"])
        if not wp.exists():
            return {"model_id": model_id, "valid": False, "reason": "Missing cached weights file"}
        h = hashlib.sha256()
        with wp.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        actual_sha = h.hexdigest()
        if wp.suffix == ".safetensors":
            validate_safetensors_bytes(wp.read_bytes())
        ok = actual_sha == entry["sha256"]
        return {"model_id": model_id, "valid": ok, "expected_sha256": entry["sha256"], "actual_sha256": actual_sha}

    def prune_entry(self, model_id: str) -> bool:
        idx = self._read_index()
        entry = idx.get("entries", {}).pop(model_id, None)
        if not entry:
            return False
        cfg_p = Path(entry.get("config_path", "") or entry.get("weights_path", ""))
        if cfg_p.parent.exists() and cfg_p.parent != self.cache_dir:
            shutil.rmtree(cfg_p.parent, ignore_errors=True)
        self._write_index(idx)
        return True

    def list_zoo(self, query: str = "", offline_only: bool = False) -> list[dict[str, Any]]:
        idx = self._read_index()
        entries = idx.get("entries", {})
        q = query.strip().lower()
        out = []
        for item in MODEL_ZOO_CATALOG:
            cached = entries.get(item["model_id"])
            if offline_only and not cached:
                continue
            hay = " ".join(
                [
                    item["name"],
                    item["model_id"],
                    item.get("family_group", ""),
                    item["family"],
                    item.get("category", ""),
                    item.get("specialty_domain", ""),
                    item["task"],
                ]
            ).lower()
            if q and q not in hay:
                continue
            out.append({
                "model_id": item["model_id"],
                "name": item["name"],
                "category": item.get("category", "classification"),
                "family_group": item.get("family_group", item["family"]),
                "specialty_domain": item.get("specialty_domain", "General"),
                "source_format": item["source_format"],
                "family": item["family"],
                "task": item["task"],
                "fidelity_tier": item["fidelity_tier"],
                "license": item["license"],
                "params_estimate": item["params_estimate"],
                "input_shape": item["input_shape"],
                "input_layout": item["input_layout"],
                "availability": item.get("availability", "direct_download"),
                "download_format": item.get("download_format", "safetensors"),
                "repo_url": item.get("repo_url"),
                "hf_repo": item.get("hf_repo"),
                "weights_url": item.get("weights_url"),
                "cached": cached is not None,
                "cache_sha256": cached["sha256"] if cached else None,
                "size_bytes": int(cached.get("size_bytes", 0)) if cached else 0,
                "cached_at": cached.get("cached_at") if cached else None,
                "weight_source": cached.get("weight_source") if cached else None,
                "description": item["description"],
            })
        return out


def ref_state_params(state: dict[str, torch.Tensor]) -> list[torch.Tensor]:
    return [t for k, t in state.items() if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))]


def verify_roundtrip_equivalence(
    graph: dict[str, Any],
    task_card: dict[str, Any] | None,
    family: str,
    config: dict[str, Any],
    weights_path: Path,
    src_to_dst: dict[str, str],
) -> dict[str, Any]:
    """Run seeded forward equivalence between reference PyTorch model and emitted LayerLabModel (FR-M08-08)."""
    emitted = emit_pytorch_module(graph, task_card=task_card, class_name="LayerLabModel")
    ref_state = safetensors_load_file(str(weights_path), device="cpu")
    mapped_state = {dst: ref_state[src].clone() for src, dst in src_to_dst.items() if src in ref_state}

    runner = r'''
import json, sys, tempfile
from pathlib import Path
import torch
from safetensors.torch import load_file

payload = json.loads(sys.stdin.read())
with tempfile.TemporaryDirectory() as tmp:
    tdir = Path(tmp)
    (tdir / "model.py").write_text(payload["model_code"], encoding="utf-8")
    sys.path.insert(0, str(tdir))
    import model as m_mod
    from layerlab_api.importer import build_reference_module

    torch.manual_seed(42)
    ref_net = build_reference_module(payload["family"], payload["config"])
    ref_state = load_file(payload["weights_path"], device="cpu")
    ref_net.load_state_dict(ref_state, strict=True)
    ref_net.eval()

    emitted_net = m_mod.LayerLabModel()
    emitted_state = {dst: ref_state[src].clone() for src, dst in payload["src_to_dst"].items() if src in ref_state}
    missing, unexpected = emitted_net.load_state_dict(emitted_state, strict=False)
    emitted_net.eval()

    gen = torch.Generator().manual_seed(123)
    in_shape = payload["input_shape"]
    batch_shape = (2, *[int(d) for d in in_shape[1:]])
    if payload["input_layout"] == "BTD":
        x = torch.randint(0, int(payload["config"].get("vocab_size", 1000)), batch_shape, generator=gen, dtype=torch.int64)
    else:
        x = torch.randn(batch_shape, generator=gen, dtype=torch.float32)

    with torch.no_grad():
        y_ref = ref_net(x)
        y_emit = emitted_net(x)
    diff = (y_ref - y_emit).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    print(json.dumps({
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }))
'''
    input_shape = ["B", 3, int(config.get("image_size", 224)), int(config.get("image_size", 224))]
    input_layout = "NCHW"
    if family == "bert":
        input_shape = ["B", int(config.get("seq_len", 128))]
        input_layout = "BTD"
    elif family == "mlp":
        input_shape = ["B", int(config.get("in_features", 32))]
        input_layout = "BD"

    payload = json.dumps({
        "model_code": emitted["code"],
        "family": family,
        "config": config,
        "weights_path": str(weights_path),
        "src_to_dst": src_to_dst,
        "input_shape": input_shape,
        "input_layout": input_layout,
    })

    # Ensure PYTHONPATH includes apps/api/src so sandbox subprocess finds layerlab_api.importer
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")}
    env["LAYERLAB_SANDBOX"] = "1"
    api_src = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = f"{api_src}{os.pathsep}{env.get('PYTHONPATH', '')}"

    try:
        proc = subprocess.run([sys.executable, "-c", runner], input=payload, capture_output=True, text=True, timeout=25, env=env, check=False)
        if proc.returncode != 0:
            return {
                "attempted": True,
                "passed": False,
                "weights_preserved": False,
                "max_abs_diff": None,
                "mean_abs_diff": None,
                "tolerance": ROUNDTRIP_TOLERANCE,
                "family": family,
                "error": proc.stderr.strip() or "Round-trip subprocess failed",
            }
        res = json.loads(proc.stdout)
        max_diff = float(res["max_abs_diff"])
        passed = math.isfinite(max_diff) and max_diff <= ROUNDTRIP_TOLERANCE and len(mapped_state) > 0
        return {
            "attempted": True,
            "passed": passed,
            "weights_preserved": passed,
            "max_abs_diff": max_diff,
            "mean_abs_diff": float(res["mean_abs_diff"]),
            "tolerance": ROUNDTRIP_TOLERANCE,
            "family": family,
            "error": None if passed else f"Max abs diff {max_diff:.2e} exceeded {ROUNDTRIP_TOLERANCE:.0e}",
        }
    except (OSError, ValueError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
        return {
            "attempted": True,
            "passed": False,
            "weights_preserved": False,
            "max_abs_diff": None,
            "mean_abs_diff": None,
            "tolerance": ROUNDTRIP_TOLERANCE,
            "family": family,
            "error": str(exc),
        }


def load_hf_weights_from_dir_or_files(
    files: dict[str, bytes],
    max_bytes: int = MAX_IMPORT_BYTES,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], list[str]]:
    """Parse HF config.json + single or sharded .safetensors bundle safely (FR-M08-01)."""
    warnings: list[str] = []
    if "config.json" not in files:
        raise ValueError("Missing config.json in Hugging Face model bundle")
    cfg = json.loads(files["config.json"].decode("utf-8"))
    _check_json_depth(cfg)

    tensors: dict[str, torch.Tensor] = {}
    if "model.safetensors.index.json" in files:
        index = json.loads(files["model.safetensors.index.json"].decode("utf-8"))
        _check_json_depth(index)
        wmap = index.get("weight_map") or {}
        shard_names = sorted({validate_safe_relpath(s) for s in wmap.values()})
        for sname in shard_names:
            if sname not in files:
                raise ValueError(f"Sharded index references missing shard {sname!r}")
            validate_safetensors_bytes(files[sname], max_bytes=max_bytes)
            tensors.update({k: v.clone() for k, v in safetensors_load_bytes(files[sname]).items()})
    else:
        st_files = [k for k in files if k.lower().endswith(".safetensors")]
        if st_files:
            raw = files[st_files[0]]
            validate_safetensors_bytes(raw, max_bytes=max_bytes)
            tensors.update({k: v.clone() for k, v in safetensors_load_bytes(raw).items()})
        else:
            warnings.append("No .safetensors weight file provided; imported architecture topology with initialized weights.")
    return cfg, tensors, warnings


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        if shift > 64:
            raise ImportSecurityError("SEC-CORRUPT", "Malformed protobuf varint")
    raise ImportSecurityError("SEC-CORRUPT", "Truncated protobuf varint")


def _iter_pb_fields(buf: bytes) -> list[tuple[int, int, Any]]:
    pos = 0
    fields: list[tuple[int, int, Any]] = []
    while pos < len(buf):
        key, pos = _read_varint(buf, pos)
        field_num = key >> 3
        wire_type = key & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            fields.append((field_num, wire_type, val))
        elif wire_type == 1:
            if pos + 8 > len(buf):
                raise ImportSecurityError("SEC-CORRUPT", "Truncated fixed64 field")
            fields.append((field_num, wire_type, buf[pos : pos + 8]))
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            if length < 0 or pos + length > len(buf):
                raise ImportSecurityError("SEC-CORRUPT", "Truncated length-delimited field")
            fields.append((field_num, wire_type, buf[pos : pos + length]))
            pos += length
        elif wire_type == 5:
            if pos + 4 > len(buf):
                raise ImportSecurityError("SEC-CORRUPT", "Truncated fixed32 field")
            fields.append((field_num, wire_type, buf[pos : pos + 4]))
            pos += 4
        else:
            raise ImportSecurityError("SEC-CORRUPT", f"Unsupported protobuf wire type {wire_type}")
    return fields


def _parse_onnx_graph_proto(raw: bytes, max_bytes: int = MAX_IMPORT_BYTES) -> dict[str, Any]:
    """Size-limited wire decoder for ONNX ModelProto -> GraphProto -> NodeProto + ValueInfoProto (FR-M08-03)."""
    if len(raw) > max_bytes:
        raise ImportSecurityError("SEC-SIZE", f"ONNX payload ({len(raw)} bytes) exceeds cap ({max_bytes})")
    model_fields = _iter_pb_fields(raw)
    graph_bytes = next((val for fnum, wt, val in model_fields if fnum == 7 and wt == 2), None)
    if graph_bytes is None:
        raise ImportSecurityError("SEC-CORRUPT", "Missing ONNX GraphProto (field 7)")

    def _parse_value_info(vraw: bytes) -> tuple[str, list[int]]:
        name = ""
        dims: list[int] = []
        for fn, wt, val in _iter_pb_fields(vraw):
            if fn == 1 and wt == 2:
                name = val.decode("utf-8", errors="replace")
            elif fn == 2 and wt == 2:  # TypeProto
                for tf_n, tf_w, tf_v in _iter_pb_fields(val):
                    if tf_n == 1 and tf_w == 2:  # Tensor
                        for ts_n, ts_w, ts_v in _iter_pb_fields(tf_v):
                            if ts_n == 2 and ts_w == 2:  # TensorShapeProto
                                for d_n, d_w, d_v in _iter_pb_fields(ts_v):
                                    if d_n == 1 and d_w == 2:
                                        dim_val = next((dv for dn, dw, dv in _iter_pb_fields(d_v) if dn == 1 and dw == 0), None)
                                        if dim_val is not None:
                                            dims.append(int(dim_val))
        return name, dims

    inputs: list[tuple[str, list[int]]] = []
    nodes: list[dict[str, Any]] = []
    value_shapes: dict[str, list[int]] = {}

    for fn, wt, val in _iter_pb_fields(graph_bytes):
        if fn == 1 and wt == 2:  # NodeProto
            if len(nodes) >= 2000:
                raise ImportSecurityError("SEC-SIZE", "ONNX graph exceeds 2000 node import cap")
            n_in: list[str] = []
            n_out: list[str] = []
            n_name = ""
            op_type = "Unknown"
            for nf, nw, nv in _iter_pb_fields(val):
                if nf == 1 and nw == 2:
                    n_in.append(nv.decode("utf-8", errors="replace"))
                elif nf == 2 and nw == 2:
                    n_out.append(nv.decode("utf-8", errors="replace"))
                elif nf == 3 and nw == 2:
                    n_name = nv.decode("utf-8", errors="replace")
                elif nf == 4 and nw == 2:
                    op_type = nv.decode("utf-8", errors="replace")
            nodes.append({"name": n_name or f"onnx_{len(nodes)}", "op_type": op_type, "inputs": n_in, "outputs": n_out})
        elif fn == 11 and wt == 2:  # input ValueInfoProto
            nm, sh = _parse_value_info(val)
            if nm:
                inputs.append((nm, sh))
                if sh:
                    value_shapes[nm] = sh
        elif fn == 13 and wt == 2:  # value_info
            nm, sh = _parse_value_info(val)
            if nm and sh:
                value_shapes[nm] = sh
    return {"inputs": inputs, "nodes": nodes, "value_shapes": value_shapes}


_ONNX_OP_MAP: dict[str, str] = {
    "Conv": "conv2d",
    "ConvTranspose": "conv_transpose2d",
    "BatchNormalization": "batch_norm2d",
    "InstanceNormalization": "instance_norm2d",
    "LayerNormalization": "layer_norm",
    "Relu": "relu",
    "Clip": "relu6",
    "Gelu": "gelu",
    "Sigmoid": "sigmoid",
    "HardSigmoid": "hardsigmoid",
    "HardSwish": "hardswish",
    "Selu": "selu",
    "PRelu": "prelu",
    "Softplus": "softplus",
    "LeakyRelu": "leaky_relu",
    "Elu": "elu",
    "Tanh": "tanh",
    "Mish": "mish",
    "MaxPool": "max_pool2d",
    "AveragePool": "avg_pool2d",
    "GlobalAveragePool": "global_avg_pool2d",
    "GlobalMaxPool": "global_max_pool2d",
    "Resize": "upsample_2d",
    "Upsample": "upsample_2d",
    "DepthToSpace": "pixel_shuffle",
    "Gemm": "linear",
    "MatMul": "linear",
    "Flatten": "flatten",
    "Reshape": "reshape",
    "Transpose": "transpose",
    "Squeeze": "squeeze",
    "Unsqueeze": "unsqueeze",
    "Add": "residual_add",
    "Sub": "subtract",
    "Mul": "multiply",
    "Mean": "mean_merge",
    "Concat": "concat",
    "Dropout": "dropout",
    "Softmax": "softmax",
    "LogSoftmax": "log_softmax",
    "LSTM": "lstm",
    "GRU": "gru",
    "RNN": "rnn",
    "Identity": "identity_skip",
}


def import_onnx_bytes(raw: bytes, model_name: str = "ONNX Model", max_bytes: int = MAX_IMPORT_BYTES) -> dict[str, Any]:
    """Import ONNX binary into CIG with opaque custom modules for unknown ops (FR-M08-03)."""
    parsed = _parse_onnx_graph_proto(raw, max_bytes=max_bytes)
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    warnings: list[str] = ["ONNX import preserves topology (no weight round-trip claimed)."]

    in_name, in_dims = parsed["inputs"][0] if parsed["inputs"] else ("x", [1, 3, 224, 224])
    if len(in_dims) == 4:
        in_cid, in_layout = "input_image", "NCHW"
        in_params = {"channels": in_dims[1] if in_dims[1] > 0 else 3, "height": in_dims[2] if in_dims[2] > 0 else 224, "width": in_dims[3] if in_dims[3] > 0 else 224}
        in_shape = ["B", in_params["channels"], in_params["height"], in_params["width"]]
        task = "image_classification"
        modality = "image"
    else:
        feats = in_dims[-1] if in_dims and in_dims[-1] > 0 else 64
        in_cid, in_layout = "input_tabular", "BD"
        in_params = {"num_features": feats}
        in_shape = ["B", feats]
        task = "tabular_classification"
        modality = "tabular"

    nodes.append(_mk_node("in_1", in_cid, 40, 180, in_params, f"ONNX Input ({in_name})"))
    tensor_producer: dict[str, str] = {in_name: "in_1"}
    opaque_nodes: list[str] = []

    for idx, onode in enumerate(parsed["nodes"]):
        nid = f"onnx_{idx}_{re.sub(r'[^a-zA-Z0-9_]', '_', onode['op_type']).lower()}"
        mapped = _ONNX_OP_MAP.get(onode["op_type"])
        x = 270.0 + idx * 220.0
        if mapped:
            params: dict[str, Any] = {}
            if mapped == "conv2d":
                params = {"out_channels": 32, "kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]}
            elif mapped == "linear":
                params = {"out_features": 64}
            nodes.append(_mk_node(nid, mapped, x, 180, params, onode["name"], provenance={"op_type": onode["op_type"], "source_format": "onnx"}))
        else:
            out_t = onode["outputs"][0] if onode["outputs"] else ""
            decl = parsed["value_shapes"].get(out_t, [])
            no_batch = decl[1:] if len(decl) > 1 else []
            nodes.append(
                _mk_node(
                    nid,
                    "custom_module",
                    x,
                    180,
                    {
                        "op_name": onode["op_type"],
                        "source_format": "onnx",
                        "output_layout": "ANY",
                        "output_shape": no_batch,
                        "shape_confirmed": False,
                        "params_count_override": 0,
                    },
                    f"Opaque: {onode['op_type']}",
                    provenance={"op_type": onode["op_type"], "source_format": "onnx", "opaque": True},
                )
            )
            opaque_nodes.append(nid)
            warnings.append(f"Unknown ONNX op '{onode['op_type']}' mapped to Opaque Custom Module '{nid}' (confirm output shape in Inspector).")

        for t_idx, t_in in enumerate(onode["inputs"][:2]):
            src_nid = tensor_producer.get(t_in)
            if src_nid:
                tp = "main" if (mapped == "residual_add" and t_idx == 0) else ("skip" if (mapped == "residual_add" and t_idx == 1) else ("b" if mapped == "concat" and t_idx == 1 else "in"))
                edges.append(_mk_edge(f"e_{len(edges) + 1}", src_nid, "out", nid, tp))
        for t_out in onode["outputs"]:
            tensor_producer[t_out] = nid

    graph = {"nodes": nodes, "edges": edges, "frames": []}
    if len(nodes) >= 12:
        graph = structure_and_layout_graph(graph)
    draft = {
        "dataset_id": "ds_imported_onnx",
        "name": model_name,
        "modality": modality,
        "task": task,
        "input_layout": in_layout,
        "input_shape": in_shape,
        "num_classes": 10,
        "class_names": [f"class_{i}" for i in range(10)],
        "split_strategy": "stratified",
        "split_ratios": [0.7, 0.15, 0.15],
        "is_provisional": True,
    }
    eval_res = IncrementalShapeEngine().evaluate(graph, build_task_card(draft))
    return {
        "source_format": "onnx",
        "model_id": model_name,
        "family": "onnx_graph",
        "license": "Unknown (ONNX)",
        "fidelity_tier": "structural",
        "roundtrip_claimed": False,
        "roundtrip_report": None,
        "checkpoint_path": None,
        "warnings": warnings,
        "opaque_node_ids": opaque_nodes,
        "weight_map": [],
        "graph": graph,
        "dataset_draft": draft,
        "task_card": build_task_card(draft),
        "eval": eval_res,
    }


_KERAS_LAYER_MAP: dict[str, str] = {
    "Conv2D": "conv2d",
    "Conv2DTranspose": "conv_transpose2d",
    "DepthwiseConv2D": "depthwise_conv2d",
    "SeparableConv2D": "separable_conv2d",
    "Conv1D": "conv1d",
    "Conv1DTranspose": "conv_transpose1d",
    "BatchNormalization": "batch_norm2d",
    "LayerNormalization": "layer_norm",
    "GroupNormalization": "group_norm",
    "ReLU": "relu",
    "LeakyReLU": "leaky_relu",
    "ELU": "elu",
    "PReLU": "prelu",
    "Softmax": "softmax",
    "MaxPooling2D": "max_pool2d",
    "AveragePooling2D": "avg_pool2d",
    "GlobalAveragePooling2D": "global_avg_pool2d",
    "GlobalMaxPooling2D": "global_max_pool2d",
    "MaxPooling1D": "max_pool1d",
    "AveragePooling1D": "avg_pool1d",
    "GlobalAveragePooling1D": "global_avg_pool1d",
    "GlobalMaxPooling1D": "global_max_pool1d",
    "UpSampling2D": "upsample_2d",
    "ZeroPadding2D": "zero_pad2d",
    "Flatten": "flatten",
    "Reshape": "reshape",
    "Permute": "transpose",
    "Dense": "linear",
    "Dropout": "dropout",
    "SpatialDropout2D": "dropout2d",
    "AlphaDropout": "alpha_dropout",
    "GaussianNoise": "gaussian_noise",
    "Add": "residual_add",
    "Subtract": "subtract",
    "Multiply": "multiply",
    "Average": "mean_merge",
    "Concatenate": "concat",
    "MultiHeadAttention": "multihead_attention",
    "Embedding": "embedding",
    "LSTM": "lstm",
    "GRU": "gru",
    "SimpleRNN": "rnn",
    "Identity": "identity_skip",
}


def import_keras_archive(raw: bytes, model_name: str = "Keras Model", max_bytes: int = MAX_IMPORT_BYTES) -> dict[str, Any]:
    """Best-effort sandboxed .keras archive import mapping unsupported constructs to Opaque modules (FR-M08-04)."""
    entries = validate_zip_bytes(raw, max_bytes=max_bytes)
    if "config.json" not in entries:
        raise ImportSecurityError("SEC-CORRUPT", "Missing config.json inside .keras archive")
    cfg = json.loads(entries["config.json"].decode("utf-8"))
    _check_json_depth(cfg)

    layers = cfg.get("config", {}).get("layers", [])
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    warnings: list[str] = ["Keras .keras import uses best-effort CIG mapping; weights are not round-trip claimed."]
    opaque_nodes: list[str] = []

    batch_shape = None
    if layers and layers[0].get("class_name") == "InputLayer":
        batch_shape = layers[0].get("config", {}).get("batch_shape") or layers[0].get("config", {}).get("batch_input_shape")

    if isinstance(batch_shape, list) and len(batch_shape) == 4:
        # Handle NHWC -> NCHW explicit conversion notice
        c_dim = int(batch_shape[3]) if isinstance(batch_shape[3], int) else 3
        h_dim = int(batch_shape[1]) if isinstance(batch_shape[1], int) else 64
        w_dim = int(batch_shape[2]) if isinstance(batch_shape[2], int) else 64
        in_cid, in_layout, in_params = "input_image", "NCHW", {"channels": c_dim, "height": h_dim, "width": w_dim}
        in_shape = ["B", c_dim, h_dim, w_dim]
        task, modality = "image_classification", "image"
    else:
        feats = int(batch_shape[-1]) if isinstance(batch_shape, list) and batch_shape and isinstance(batch_shape[-1], int) else 32
        in_cid, in_layout, in_params = "input_tabular", "BD", {"num_features": feats}
        in_shape = ["B", feats]
        task, modality = "tabular_classification", "tabular"

    nodes.append(_mk_node("in_1", in_cid, 40, 180, in_params, "Keras Input"))
    prev_nid = "in_1"
    x_cur = 270.0

    for idx, layer in enumerate(layers):
        cls_name = str(layer.get("class_name", "Unknown"))
        if cls_name == "InputLayer":
            continue
        lcfg = layer.get("config") or {}
        lname = str(lcfg.get("name") or f"keras_{idx}")
        nid = f"k_{idx}_{re.sub(r'[^a-zA-Z0-9_]', '_', lname).lower()}"
        mapped = _KERAS_LAYER_MAP.get(cls_name)
        if cls_name == "Activation":
            act = str(lcfg.get("activation", "relu")).lower()
            act_map = {
                "relu": "relu",
                "relu6": "relu6",
                "gelu": "gelu",
                "silu": "silu",
                "swish": "silu",
                "hard_silu": "hardswish",
                "hard_swish": "hardswish",
                "hard_sigmoid": "hardsigmoid",
                "selu": "selu",
                "softplus": "softplus",
                "mish": "mish",
                "tanh": "tanh",
                "sigmoid": "sigmoid",
                "softmax": "softmax",
            }
            mapped = act_map.get(act)

        if mapped:
            params: dict[str, Any] = {}
            if mapped == "conv2d":
                ks = lcfg.get("kernel_size", [3, 3])
                st = lcfg.get("strides", [1, 1])
                pad_v = [1, 1] if str(lcfg.get("padding", "valid")).lower() == "same" else [0, 0]
                params = {"out_channels": int(lcfg.get("filters", 32)), "kernel_size": list(ks), "stride": list(st), "padding": pad_v}
            elif mapped == "linear":
                params = {"out_features": int(lcfg.get("units", 64))}
            elif mapped == "dropout":
                params = {"p": float(lcfg.get("rate", 0.1))}
            nodes.append(_mk_node(nid, mapped, x_cur, 180, params, lname, provenance={"keras_class": cls_name, "source_format": "keras"}))
        else:
            nodes.append(
                _mk_node(
                    nid,
                    "custom_module",
                    x_cur,
                    180,
                    {"op_name": cls_name, "source_format": "keras", "output_layout": "ANY", "output_shape": [], "shape_confirmed": False, "params_count_override": 0},
                    f"Opaque: {cls_name}",
                    provenance={"keras_class": cls_name, "source_format": "keras", "opaque": True},
                )
            )
            opaque_nodes.append(nid)
            warnings.append(f"Unsupported Keras layer '{cls_name}' converted to Opaque Custom Module '{nid}'.")

        edges.append(_mk_edge(f"e_{len(edges) + 1}", prev_nid, "out", nid, "in"))
        prev_nid = nid
        x_cur += 220.0

    graph = {"nodes": nodes, "edges": edges, "frames": []}
    if len(nodes) >= 12:
        graph = structure_and_layout_graph(graph)
    draft = {
        "dataset_id": "ds_imported_keras",
        "name": model_name,
        "modality": modality,
        "task": task,
        "input_layout": in_layout,
        "input_shape": in_shape,
        "num_classes": 10,
        "class_names": [f"class_{i}" for i in range(10)],
        "split_strategy": "stratified",
        "split_ratios": [0.7, 0.15, 0.15],
        "is_provisional": True,
    }
    eval_res = IncrementalShapeEngine().evaluate(graph, build_task_card(draft))
    return {
        "source_format": "keras",
        "model_id": model_name,
        "family": "keras_graph",
        "license": "Unknown (Keras)",
        "fidelity_tier": "best_effort",
        "roundtrip_claimed": False,
        "roundtrip_report": None,
        "checkpoint_path": None,
        "warnings": warnings,
        "opaque_node_ids": opaque_nodes,
        "weight_map": [],
        "graph": graph,
        "dataset_draft": draft,
        "task_card": build_task_card(draft),
        "eval": eval_res,
    }


def detect_and_adapt_head(
    graph: dict[str, Any],
    task_card: dict[str, Any] | None,
    target_num_classes: int | None = None,
    weight_map: list[dict[str, Any]] | None = None,
    apply: bool = True,
) -> dict[str, Any]:
    """Detect classifier head, show shape & weight impact, and optionally replace head (FR-M08-07)."""
    engine = IncrementalShapeEngine()
    ev = engine.evaluate(graph, task_card)
    nodes = [dict(n) for n in graph.get("nodes", [])]
    edges = [dict(e) for e in graph.get("edges", [])]

    outgoing = {n["id"]: 0 for n in nodes}
    for e in edges:
        if e["from_node"] in outgoing:
            outgoing[e["from_node"]] += 1

    head_idx = next((i for i, n in enumerate(nodes) if str(n["catalog_id"]).startswith("head_")), None)
    if head_idx is None:
        head_idx = next((i for i, n in enumerate(nodes) if outgoing.get(n["id"], 0) == 0 and n["catalog_id"] == "linear"), None)
    if head_idx is None:
        return {"detected": False, "error": "No terminal classification/linear head detected in graph."}

    head_node = nodes[head_idx]
    cur_eval = ev["nodes"].get(head_node["id"], {})
    cur_out = next(iter(cur_eval.get("outputs", {}).values()), None)
    before_shape = f"{cur_out['layout']} ({format_shape(cur_out['dims'])})" if cur_out else "?"
    desired_classes = int(target_num_classes or (task_card or {}).get("num_classes") or 10)
    desired_head_cid = (task_card or {}).get("required_head") or head_node["catalog_id"]
    if not str(desired_head_cid).startswith("head_"):
        desired_head_cid = "head_image_classification"

    in_spec = next(iter(cur_eval.get("inputs", {}).values()), None)
    in_feat = (cur_eval.get("derived_params") or {}).get("in_features") or (head_node.get("arch_params") or {}).get("in_features") or 512
    before_classes = (head_node.get("arch_params") or {}).get("num_classes") or (head_node.get("arch_params") or {}).get("out_features") or "?"
    after_shape = f"BD (B, {desired_classes})"

    wm = list(weight_map or [])
    discarded_keys: list[str] = []
    discarded_params = int(cur_eval.get("params_count", 0))
    reused_params = max(0, int(ev.get("total_params", 0)) - discarded_params)
    updated_wm: list[dict[str, Any]] = []
    for entry in wm:
        if entry.get("node_id") == head_node["id"]:
            discarded_keys.extend(entry.get("source_keys", []))
            updated_wm.append({**entry, "status": "discarded"})
        else:
            updated_wm.append({**entry, "status": "reused"})

    new_graph = {"nodes": nodes, "edges": edges, "frames": list(graph.get("frames", []))}
    if apply:
        new_head = dict(head_node)
        new_head["catalog_id"] = desired_head_cid
        new_head["label"] = f"{desired_classes}-Class Adapted Head"
        new_params = dict(new_head.get("arch_params") or {})
        if desired_head_cid == "head_tabular_regression":
            new_params["out_features"] = desired_classes
        else:
            new_params["num_classes"] = desired_classes
        new_head["arch_params"] = new_params
        new_head["frozen"] = False
        new_head["provenance"] = {**(new_head.get("provenance") or {}), "adapted_from_classes": before_classes, "weight_keys": []}
        new_graph["nodes"][head_idx] = new_head

    new_eval = engine.evaluate(new_graph, task_card) if apply else ev
    return {
        "detected": True,
        "proposal": {
            "detected_node_id": head_node["id"],
            "detected_label": head_node.get("label") or head_node["catalog_id"],
            "current_catalog_id": head_node["catalog_id"],
            "proposed_catalog_id": desired_head_cid,
            "before_shape": before_shape,
            "after_shape": after_shape,
            "before_classes": before_classes,
            "after_classes": desired_classes,
            "reused_params": reused_params,
            "discarded_params": discarded_params,
            "discarded_keys": discarded_keys,
            "compatible": in_spec is not None and in_feat is not None,
        },
        "graph": new_graph,
        "weight_map": updated_wm,
        "eval": new_eval,
    }


def analyze_edit_impact(
    graph: dict[str, Any],
    node_id: str,
    new_arch_params: dict[str, Any],
    action: str = "edit",
    weight_map: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute parameter reuse/reshape/discard impact before modifying an imported node (FR-M08-06)."""
    engine = IncrementalShapeEngine()
    before_ev = engine.evaluate(graph, None)
    nodes = [dict(n) for n in graph.get("nodes", [])]
    edges = [dict(e) for e in graph.get("edges", [])]

    target_idx = next((i for i, n in enumerate(nodes) if n["id"] == node_id), None)
    if target_idx is None:
        raise ValueError(f"Node '{node_id}' not found")

    if action == "delete":
        mod_graph = {
            "nodes": [n for n in nodes if n["id"] != node_id],
            "edges": [e for e in edges if e["from_node"] != node_id and e["to_node"] != node_id],
            "frames": graph.get("frames", []),
        }
    else:
        mod_nodes = list(nodes)
        mod_nodes[target_idx] = {**nodes[target_idx], "arch_params": {**(nodes[target_idx].get("arch_params") or {}), **new_arch_params}}
        mod_graph = {"nodes": mod_nodes, "edges": edges, "frames": graph.get("frames", [])}

    after_ev = engine.evaluate(mod_graph, None)
    wm_by_node = {w["node_id"]: w for w in (weight_map or [])}

    reused_params = 0
    reshaped_params = 0
    discarded_params = 0
    affected: list[dict[str, Any]] = []

    for nid, prev in before_ev["nodes"].items():
        pcount = int(prev.get("params_count", 0))
        if pcount == 0 and nid not in wm_by_node:
            continue
        keys = wm_by_node.get(nid, {}).get("source_keys", [])
        if nid not in after_ev["nodes"]:
            discarded_params += pcount
            affected.append({"node_id": nid, "status": "discarded", "params": pcount, "keys": keys})
        else:
            nxt = after_ev["nodes"][nid]
            prev_out = next(iter(prev.get("outputs", {}).values()), None)
            nxt_out = next(iter(nxt.get("outputs", {}).values()), None)
            same_params = int(nxt.get("params_count", 0)) == pcount
            same_shape = (prev_out and nxt_out and prev_out["dims"] == nxt_out["dims"])
            if (nid == node_id and (not same_params or not same_shape)) or not same_params:
                reshaped_params += pcount
                affected.append({"node_id": nid, "status": "reshaped", "params": pcount, "keys": keys})
            else:
                reused_params += pcount

    return {
        "node_id": node_id,
        "action": action,
        "reused_params": reused_params,
        "reshaped_params": reshaped_params,
        "discarded_params": discarded_params,
        "affected": affected,
        "destructive": discarded_params > 0 or reshaped_params > 0,
    }


def apply_finetune_preset(graph: dict[str, Any], preset: str, freeze_depth: int = 2) -> dict[str, Any]:
    """Apply head_only | freeze_by_depth | full | lora node freeze flags across topological order (§16.3)."""
    nodes = [dict(n) for n in graph.get("nodes", [])]
    ev = IncrementalShapeEngine().evaluate(graph, None)
    order = ev.get("topo_order") or [n["id"] for n in nodes]
    order_pos = {nid: idx for idx, nid in enumerate(order)}

    # Identify weighted backbone layers in topo order (exclude inputs & heads)
    backbone_weighted = [
        nid
        for nid in order
        if (n := next((x for x in nodes if x["id"] == nid), None)) is not None
        and not n["catalog_id"].startswith("input_")
        and not n["catalog_id"].startswith("head_")
        and (ev["nodes"].get(nid, {}).get("params_count", 0) > 0)
    ]
    frozen_backbone_ids = set(backbone_weighted[: max(0, freeze_depth)]) if preset == "freeze_by_depth" else set()

    updated_nodes: list[dict[str, Any]] = []
    frozen_count = 0
    trainable_count = 0
    for n in nodes:
        cid = n["catalog_id"]
        is_input = cid.startswith("input_")
        is_head = cid.startswith("head_")
        if is_input or preset in ("full", "lora"):
            frozen = False
        elif preset == "head_only":
            frozen = not is_head
        elif preset == "freeze_by_depth":
            if is_head:
                frozen = False
            elif n["id"] in frozen_backbone_ids:
                frozen = True
            else:
                # Also freeze parameterless ops preceding last frozen layer
                max_f_pos = max((order_pos.get(fid, -1) for fid in frozen_backbone_ids), default=-1)
                frozen = order_pos.get(n["id"], 999999) <= max_f_pos
        else:
            frozen = bool(n.get("frozen", False))

        n["frozen"] = frozen
        if not is_input:
            if frozen:
                frozen_count += 1
            else:
                trainable_count += 1
        updated_nodes.append(n)

    return {
        "preset": preset,
        "freeze_depth": freeze_depth,
        "frozen_nodes": frozen_count,
        "trainable_nodes": trainable_count,
        "graph": {**graph, "nodes": updated_nodes},
    }


def import_zoo_model(
    cache: ModelCacheManager,
    model_id: str,
    offline_mode: bool = True,
    adapt_head: bool = False,
    target_num_classes: int | None = None,
    run_roundtrip: bool = True,
) -> dict[str, Any]:
    """Import a Zoo/HF/torchvision model into normalized CIG + weight map + optional round-trip proof."""
    cache_entry = cache.ensure_zoo_cached(model_id, offline_mode=offline_mode)
    cfg = json.loads(Path(cache_entry["config_path"]).read_text(encoding="utf-8"))
    family = cache_entry["family"]
    num_classes = int(cfg.get("num_classes", 1000))

    if family == "resnet":
        graph, draft, _ = _build_resnet_cig(variant=str(cfg.get("variant", "resnet50")), num_classes=num_classes, input_size=int(cfg.get("image_size", 224)))
    elif family == "vit":
        graph, draft, _ = _build_vit_cig(
            num_layers=int(cfg.get("num_hidden_layers", 4)),
            embed_dim=int(cfg.get("hidden_size", 192)),
            num_heads=int(cfg.get("num_attention_heads", 3)),
            patch_size=int(cfg.get("patch_size", 16)),
            input_size=int(cfg.get("image_size", 224)),
            num_classes=num_classes,
        )
    elif family == "bert":
        graph, draft, _ = _build_bert_cig(
            num_layers=int(cfg.get("num_hidden_layers", 2)),
            hidden_size=int(cfg.get("hidden_size", 128)),
            num_heads=int(cfg.get("num_attention_heads", 4)),
            vocab_size=int(cfg.get("vocab_size", 30522)),
            seq_len=int(cfg.get("seq_len", 128)),
            num_classes=num_classes,
        )
    elif family == "mlp":
        graph, draft, _ = _build_mlp_cig(
            in_features=int(cfg.get("in_features", 32)),
            hidden_dims=list(cfg.get("hidden_dims", [128, 64])),
            num_classes=num_classes,
        )
    else:
        zoo_spec = next((m for m in MODEL_ZOO_CATALOG if m["model_id"] == model_id), None)
        if zoo_spec is None:
            raise ValueError(f"Unsupported model family: {family}")
        graph, draft = _build_structural_zoo_graph(
            zoo_spec,
            num_classes=int(target_num_classes or zoo_spec["config"].get("num_classes", 10)),
        )

    task_card = build_task_card(draft)
    emitted = emit_pytorch_module(graph, task_card=task_card)
    is_exact = cache_entry.get("fidelity_tier") == "exact"
    src_to_dst: dict[str, str] = {}
    weight_map: list[dict[str, Any]] = []
    roundtrip_report = None

    if is_exact and cache_entry.get("weights_path") and Path(cache_entry["weights_path"]).exists():
        ref_state = safetensors_load_file(cache_entry["weights_path"], device="cpu")
        src_to_dst, weight_map = _reference_to_emitted_mapping(family, ref_state, emitted["ir"])
        if run_roundtrip:
            roundtrip_report = verify_roundtrip_equivalence(
                graph=graph,
                task_card=task_card,
                family=family,
                config=cfg,
                weights_path=Path(cache_entry["weights_path"]),
                src_to_dst=src_to_dst,
            )

    head_proposal = None
    if adapt_head:
        new_c = int(target_num_classes or 10)
        draft["num_classes"] = new_c
        draft["class_names"] = [f"class_{i}" for i in range(new_c)]
        task_card = build_task_card(draft)
        adapted = detect_and_adapt_head(graph, task_card, target_num_classes=new_c, weight_map=weight_map, apply=True)
        if adapted.get("detected"):
            graph = adapted["graph"]
            weight_map = adapted["weight_map"]
            head_proposal = adapted["proposal"]
            head_nid = head_proposal["detected_node_id"]
            src_to_dst = {sk: dk for sk, dk in src_to_dst.items() if not any(dk.startswith(f"{w['target_attr']}.") for w in weight_map if w["node_id"] == head_nid)}

    eval_res = IncrementalShapeEngine().evaluate(graph, task_card)
    if not is_exact:
        ckpt = cache_entry.get("weights_path")
        warnings = [
            f"Structural CIG imported for {model_id}" + (f" with cached checkpoint ({Path(ckpt).name})." if ckpt else " (architecture starter)."),
        ]
    elif roundtrip_report and not roundtrip_report.get("passed", False):
        warnings = [f"Round-trip proof failed ({roundtrip_report.get('error')}); 'weights_preserved' is False."]
    elif roundtrip_report is None:
        warnings = ["Round-trip verification skipped; run verification before claiming weight preservation."]
    else:
        warnings = []

    return {
        "source_format": cache_entry["source_format"],
        "model_id": model_id,
        "family": family,
        "license": cache_entry["license"],
        "fidelity_tier": cache_entry["fidelity_tier"],
        "roundtrip_claimed": bool(roundtrip_report and roundtrip_report.get("passed")),
        "roundtrip_report": roundtrip_report,
        "checkpoint_path": cache_entry["weights_path"],
        "weight_key_map": src_to_dst,
        "weight_map": weight_map,
        "head_adaptation": head_proposal,
        "warnings": warnings,
        "opaque_node_ids": [],
        "graph": graph,
        "dataset_draft": draft,
        "task_card": task_card,
        "eval": eval_res,
    }


def import_hf_bundle_files(files: dict[str, bytes], model_name: str = "HF Safetensors Bundle") -> dict[str, Any]:
    """Import uploaded Hugging Face config.json + safetensors (or sharded index) bundle (FR-M08-01)."""
    cfg, tensors, warnings = load_hf_weights_from_dir_or_files(files)
    mtype = str(cfg.get("model_type", "mlp")).lower()
    if mtype in ("resnet", "resnet50", "resnet18"):
        family = "resnet"
        graph, draft, _ = _build_resnet_cig(variant=str(cfg.get("variant", "resnet18")), num_classes=int(cfg.get("num_classes", 10)), input_size=int(cfg.get("image_size", 224)))
    elif mtype == "vit":
        family = "vit"
        graph, draft, _ = _build_vit_cig(
            num_layers=int(cfg.get("num_hidden_layers", 2)),
            embed_dim=int(cfg.get("hidden_size", 192)),
            num_heads=int(cfg.get("num_attention_heads", 3)),
            patch_size=int(cfg.get("patch_size", 16)),
            input_size=int(cfg.get("image_size", 224)),
            num_classes=int(cfg.get("num_classes", 10)),
        )
    elif mtype in ("bert", "transformer", "roberta"):
        family = "bert"
        graph, draft, _ = _build_bert_cig(
            num_layers=int(cfg.get("num_hidden_layers", 2)),
            hidden_size=int(cfg.get("hidden_size", 128)),
            num_heads=int(cfg.get("num_attention_heads", 4)),
            vocab_size=int(cfg.get("vocab_size", 30522)),
            seq_len=int(cfg.get("seq_len", 128)),
            num_classes=int(cfg.get("num_classes", 4)),
        )
    else:
        family = "mlp"
        graph, draft, _ = _build_mlp_cig(
            in_features=int(cfg.get("in_features", 32)),
            hidden_dims=list(cfg.get("hidden_dims", [128, 64])),
            num_classes=int(cfg.get("num_classes", 4)),
        )

    task_card = build_task_card(draft)
    emitted = emit_pytorch_module(graph, task_card=task_card)
    src_to_dst, weight_map = _reference_to_emitted_mapping(family, tensors, emitted["ir"]) if tensors else ({}, [])

    checkpoint_path = None
    roundtrip_report = None
    if tensors:
        base_dir = Path(os.environ.get("LAYERLAB_DATA_DIR", Path.cwd() / "data")) / "model_cache" / "uploads"
        base_dir.mkdir(parents=True, exist_ok=True)
        ckpt = base_dir / f"{re.sub(r'[^a-zA-Z0-9_-]', '_', model_name)}.safetensors"
        safetensors_save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(ckpt))
        checkpoint_path = str(ckpt)
        if src_to_dst:
            roundtrip_report = verify_roundtrip_equivalence(graph, task_card, family, cfg, ckpt, src_to_dst)

    eval_res = IncrementalShapeEngine().evaluate(graph, task_card)
    return {
        "source_format": "hf_safetensors",
        "model_id": model_name,
        "family": family,
        "license": str(cfg.get("license", "Apache-2.0")),
        "fidelity_tier": "exact" if (tensors and roundtrip_report and roundtrip_report.get("passed")) else "structural",
        "roundtrip_claimed": bool(roundtrip_report and roundtrip_report.get("passed")),
        "roundtrip_report": roundtrip_report,
        "checkpoint_path": checkpoint_path,
        "weight_key_map": src_to_dst,
        "weight_map": weight_map,
        "warnings": warnings,
        "opaque_node_ids": [],
        "graph": graph,
        "dataset_draft": draft,
        "task_card": task_card,
        "eval": eval_res,
    }


def _extract_tensor_state_dict(obj: Any) -> dict[str, torch.Tensor]:
    """Extract clean flat Tensor state_dict from loaded checkpoint wrapper or plain dict."""
    if isinstance(obj, dict):
        for cand_key in ("state_dict", "model_state_dict", "model", "net", "params"):
            sub = obj.get(cand_key)
            if isinstance(sub, dict) and any(isinstance(v, torch.Tensor) for v in sub.values()):
                obj = sub
                break
        out: dict[str, torch.Tensor] = {}
        for k, v in obj.items():
            if isinstance(v, torch.Tensor):
                clean_k = k.removeprefix("module.")
                out[clean_k] = v.detach().cpu().contiguous()
        return out
    return {}


def import_torch_checkpoint_bytes(
    raw: bytes,
    model_name: str = "PyTorch Checkpoint",
    is_safetensors: bool = False,
) -> dict[str, Any]:
    """Import .pt/.pth (weights_only=True) or standalone .safetensors state_dict into CIG (FR-M08-02)."""
    if not is_safetensors:
        try:
            validate_safetensors_bytes(raw)
            is_safetensors = True
        except ImportSecurityError:
            is_safetensors = False

    if is_safetensors:
        tensors = {k: v.clone() for k, v in safetensors_load_bytes(raw).items()}
        source_format = "hf_safetensors"
    else:
        loaded = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        tensors = _extract_tensor_state_dict(loaded)
        source_format = "timm_torchvision"

    if not tensors:
        raise ValueError("Checkpoint contains no PyTorch tensor state_dict weights.")

    warnings: list[str] = []
    # Check if tensors match a canonical family (ResNet / ViT / BERT / MLP) for full round-trip proof
    if "conv1.weight" in tensors and "layer1.0.conv1.weight" in tensors and "fc.weight" in tensors:
        is_50 = "layer1.0.conv3.weight" in tensors
        variant = "resnet50" if is_50 else "resnet18"
        num_cls = int(tensors["fc.weight"].shape[0])
        family = "resnet"
        cfg = {"model_type": "resnet", "variant": variant, "num_classes": num_cls, "image_size": 224}
        graph, draft, _ = _build_resnet_cig(variant=variant, num_classes=num_cls, input_size=224)
        task_card = build_task_card(draft)
        emitted = emit_pytorch_module(graph, task_card=task_card)
        src_to_dst, weight_map = _reference_to_emitted_mapping(family, tensors, emitted["ir"])
    else:
        # Generic sequential state_dict reconstruction
        family = "pytorch_state_dict"
        cfg = {}
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        weight_map = []
        node_key_pairs: list[tuple[str, list[tuple[str, str]]]] = []

        # Group tensors by module prefix preserving order
        groups: dict[str, dict[str, str]] = {}
        for full_k in tensors:
            if "." in full_k:
                mod, param = full_k.rsplit(".", 1)
            else:
                mod, param = full_k, "weight"
            groups.setdefault(mod, {})[param] = full_k

        first_tensor = next((tensors[g["weight"]] for g in groups.values() if "weight" in g), None)
        is_vision = first_tensor is not None and first_tensor.ndim == 4
        if is_vision:
            in_ch = int(first_tensor.shape[1])
            nodes.append(_mk_node("in_1", "input_image", 40, 180, {"channels": in_ch, "height": 224, "width": 224}, "Input Image"))
            draft = {
                "dataset_id": "ds_imported_pt",
                "name": model_name,
                "modality": "image",
                "task": "image_classification",
                "input_layout": "NCHW",
                "input_shape": ["B", in_ch, 224, 224],
                "num_classes": 10,
                "class_names": [f"class_{i}" for i in range(10)],
                "split_strategy": "stratified",
                "split_ratios": [0.7, 0.15, 0.15],
                "is_provisional": True,
            }
        else:
            in_f = int(first_tensor.shape[-1]) if first_tensor is not None and first_tensor.ndim >= 2 else 32
            nodes.append(_mk_node("in_1", "input_tabular", 40, 180, {"num_features": in_f}, f"{in_f} Features"))
            draft = {
                "dataset_id": "ds_imported_pt",
                "name": model_name,
                "modality": "tabular",
                "task": "tabular_classification",
                "input_layout": "BD",
                "input_shape": ["B", in_f],
                "num_classes": 10,
                "class_names": [f"class_{i}" for i in range(10)],
                "split_strategy": "random",
                "split_ratios": [0.7, 0.15, 0.15],
                "is_provisional": True,
            }

        prev = "in_1"
        x_cur = 260.0
        spatial_active = is_vision
        seq_active = False
        cur_channels = int(first_tensor.shape[1]) if is_vision else (int(first_tensor.shape[-1]) if first_tensor is not None and first_tensor.ndim >= 2 else 32)
        cur_h = 224
        cur_w = 224
        last_linear_idx: int | None = None

        # Identify last 2D linear module so it becomes the classifier head
        mod_list = list(groups.items())
        for i, (_m, pmap) in enumerate(mod_list):
            wk = pmap.get("weight")
            if wk and tensors[wk].ndim == 2:
                last_linear_idx = i

        def _append_node(nid_new: str, cid: str, params_new: dict[str, Any], label_new: str, provenance: dict[str, Any] | None = None) -> None:
            nonlocal prev, x_cur
            nodes.append(_mk_node(nid_new, cid, x_cur, 180, params_new, label_new, provenance=provenance))
            edges.append(_mk_edge(f"e_{len(edges) + 1}", prev, "out", nid_new, "in"))
            prev = nid_new
            x_cur += 220.0

        def _ensure_nchw() -> None:
            nonlocal seq_active
            if spatial_active and seq_active:
                _append_node(f"perm_t_{len(nodes)}", "transpose", {"dim0": 1, "dim1": 2}, "Seq->Channels")
                _append_node(f"perm_nchw_{len(nodes)}", "reshape", {"target_shape": [cur_channels, cur_h, cur_w]}, "To NCHW")
                seq_active = False

        def _ensure_seq_btd() -> None:
            nonlocal seq_active
            if spatial_active and not seq_active:
                _append_node(f"vseq_{len(nodes)}", "view_sequence", {}, "To BTD")
                seq_active = True

        for idx, (mod_name, pmap) in enumerate(mod_list):
            wk = pmap.get("weight")
            if wk is None:
                continue
            w = tensors[wk]
            nid = f"pt_{idx}_{re.sub(r'[^a-zA-Z0-9_]', '_', mod_name).lower()}"
            pairs: list[tuple[str, str]] = []

            if w.ndim == 4:
                _ensure_nchw()
                c_out, c_in_g, kh, kw = (int(d) for d in w.shape)
                has_b = "bias" in pmap
                groups_val = 1
                if c_in_g > 0 and cur_channels % c_in_g == 0:
                    cand_groups = cur_channels // c_in_g
                    if cand_groups > 1 and c_out % cand_groups == 0:
                        groups_val = cand_groups

                lower_mod = mod_name.lower()
                if kh == kw and kh == 2 and ("downsample" in lower_mod or c_out > cur_channels):
                    stride_pair, pad_pair = [2, 2], [0, 0]
                elif kh == kw and kh == 4 and ("stem" in lower_mod or "patch" in lower_mod or (idx == 0 and c_in_g == 3)):
                    stride_pair, pad_pair = [4, 4], [0, 0]
                else:
                    stride_pair, pad_pair = [1, 1], [kh // 2, kw // 2]

                _append_node(
                    nid,
                    "conv2d",
                    {
                        "out_channels": c_out,
                        "kernel_size": [kh, kw],
                        "stride": stride_pair,
                        "padding": pad_pair,
                        "groups": groups_val,
                        "bias": has_b,
                    },
                    mod_name,
                    provenance={"module_path": mod_name, "weight_keys": list(pmap.values())},
                )
                pairs.append((wk, "weight"))
                if has_b:
                    pairs.append((pmap["bias"], "bias"))
                spatial_active = True
                cur_channels = c_out
                cur_h = max(1, (cur_h + 2 * pad_pair[0] - kh) // stride_pair[0] + 1)
                cur_w = max(1, (cur_w + 2 * pad_pair[1] - kw) // stride_pair[1] + 1)
            elif w.ndim == 1 and "running_mean" in pmap:
                _ensure_nchw()
                cid_bn = "batch_norm2d" if spatial_active else "batch_norm1d"
                _append_node(nid, cid_bn, {}, mod_name, provenance={"module_path": mod_name, "weight_keys": list(pmap.values())})
                for pname in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked"):
                    if pname in pmap:
                        pairs.append((pmap[pname], pname))
            elif w.ndim == 1:
                if spatial_active:
                    _ensure_seq_btd()
                _append_node(nid, "layer_norm", {"normalized_shape": int(w.shape[0])}, mod_name, provenance={"module_path": mod_name, "weight_keys": list(pmap.values())})
                for pname in ("weight", "bias"):
                    if pname in pmap:
                        pairs.append((pmap[pname], pname))
            elif w.ndim == 2:
                out_f, in_f = int(w.shape[0]), int(w.shape[1])
                has_later_conv = any(
                    tensors[pm["weight"]].ndim == 4
                    for _m, pm in mod_list[idx + 1 :]
                    if "weight" in pm
                )
                if spatial_active and has_later_conv:
                    # Pointwise channel-MLP inside spatial block (e.g. ConvNeXt MLP)
                    _ensure_seq_btd()
                    _append_node(
                        nid,
                        "linear",
                        {"out_features": out_f, "bias": "bias" in pmap},
                        mod_name,
                        provenance={"module_path": mod_name, "weight_keys": list(pmap.values())},
                    )
                    cur_channels = out_f
                else:
                    if spatial_active:
                        _ensure_nchw()
                        if in_f != cur_channels and cur_channels > 0 and in_f % cur_channels == 0:
                            _append_node(f"flat_{idx}", "flatten", {}, "Flatten")
                        else:
                            _append_node(f"gap_{idx}", "global_avg_pool2d", {"flatten_out": True}, "Global Avg Pool")
                        spatial_active = False
                    is_head = idx == last_linear_idx and out_f <= 2000
                    if is_head:
                        head_cid = "head_image_classification" if is_vision else "head_tabular_classification"
                        draft["num_classes"] = out_f
                        draft["class_names"] = [f"class_{i}" for i in range(out_f)]
                        _append_node(nid, head_cid, {"num_classes": out_f}, mod_name, provenance={"module_path": mod_name, "weight_keys": list(pmap.values())})
                    else:
                        _append_node(nid, "linear", {"out_features": out_f, "bias": "bias" in pmap}, mod_name, provenance={"module_path": mod_name, "weight_keys": list(pmap.values())})
                    cur_channels = out_f
                pairs.append((wk, "weight"))
                if "bias" in pmap:
                    pairs.append((pmap["bias"], "bias"))
            else:
                continue

            node_key_pairs.append((nid, pairs))

        graph = {"nodes": nodes, "edges": edges, "frames": []}
        if len(nodes) >= 12:
            graph = structure_and_layout_graph(graph)
        task_card = build_task_card(draft)
        emitted = emit_pytorch_module(graph, task_card=task_card)
        attr_by_nid = {n["id"]: n["attr_name"] for n in emitted["ir"]["nodes"]}
        src_to_dst = {}
        for nid, pairs in node_key_pairs:
            attr = attr_by_nid.get(nid)
            if not attr:
                continue
            wkeys = [sk for sk, _ in pairs]
            dkeys = [f"{attr}.{sub}" for _, sub in pairs]
            for sk, dk in zip(wkeys, dkeys):
                src_to_dst[sk] = dk
            weight_map.append({
                "node_id": nid,
                "target_attr": attr,
                "source_keys": wkeys,
                "target_keys": dkeys,
                "params_count": sum(int(tensors[sk].numel()) for sk in wkeys if not sk.endswith(("running_mean", "running_var", "num_batches_tracked"))),
                "status": "reused",
            })
        warnings.append("State_dict imported without config.json; activations (ReLU/GELU) are not recorded in state_dict and may be added on canvas.")

    base_dir = Path(os.environ.get("LAYERLAB_DATA_DIR", Path.cwd() / "data")) / "model_cache" / "uploads"
    base_dir.mkdir(parents=True, exist_ok=True)
    ckpt = base_dir / f"{re.sub(r'[^a-zA-Z0-9_-]', '_', model_name)}.safetensors"
    safetensors_save_file(tensors, str(ckpt))
    checkpoint_path = str(ckpt)

    roundtrip_report = None
    if family == "resnet" and src_to_dst:
        roundtrip_report = verify_roundtrip_equivalence(graph, task_card, family, cfg, ckpt, src_to_dst)

    eval_res = IncrementalShapeEngine().evaluate(graph, task_card)
    return {
        "source_format": source_format,
        "model_id": model_name,
        "family": family,
        "license": "Unknown (PyTorch)",
        "fidelity_tier": "exact" if (roundtrip_report and roundtrip_report.get("passed")) else "structural",
        "roundtrip_claimed": bool(roundtrip_report and roundtrip_report.get("passed")),
        "roundtrip_report": roundtrip_report,
        "checkpoint_path": checkpoint_path,
        "weight_key_map": src_to_dst,
        "weight_map": weight_map,
        "warnings": warnings,
        "opaque_node_ids": [],
        "graph": graph,
        "dataset_draft": draft,
        "task_card": task_card,
        "eval": eval_res,
    }
