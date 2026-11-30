from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import random
import re
import uuid
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, ImageDraw

from .db import ProjectDatabase
from .engine import IncrementalShapeEngine
from .templates import build_task_card

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
TABLE_EXTENSIONS = {".csv", ".tsv"}
TEXT_EXTENSIONS = {".jsonl", ".txt"}

MAX_UPLOAD_BYTES = int(os.environ.get("LAYERLAB_MAX_UPLOAD_MB", "2048")) * 1024 * 1024  # 2 GiB default cap
MAX_ARCHIVE_FILES = 100_000
MAX_DECOMPRESSION_RATIO = 50.0


def _sanitize_rel_path(raw_name: str) -> PurePosixPath:
    cleaned = raw_name.replace("\\", "/").strip()
    if not cleaned or cleaned.startswith("/") or re.match(r"^[A-Za-z]:", cleaned):
        raise ValueError(f"Unsafe path rejected (absolute or drive-qualified): {raw_name}")
    parts = [p for p in cleaned.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Unsafe path traversal rejected: {raw_name}")
    return PurePosixPath(*parts)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_zip_handle(zf: zipfile.ZipFile, dest_dir: Path) -> list[Path]:
    extracted: list[Path] = []
    total_uncompressed = 0
    dest_resolved = dest_dir.resolve()
    infos = [i for i in zf.infolist() if not i.is_dir()]
    if len(infos) > MAX_ARCHIVE_FILES:
        raise ValueError(f"Archive exceeds max file count ({MAX_ARCHIVE_FILES})")
    for info in infos:
        rel = _sanitize_rel_path(info.filename)
        if rel.parts[0] == "__MACOSX":
            continue
        total_uncompressed += max(info.file_size, 0)
        if total_uncompressed > MAX_UPLOAD_BYTES:
            raise ValueError(f"Decompressed archive exceeds cap ({MAX_UPLOAD_BYTES // (1024 * 1024)} MiB)")
        comp_size = max(info.compress_size, 1)
        if info.file_size / comp_size > MAX_DECOMPRESSION_RATIO and info.file_size > 1024 * 1024:
            raise ValueError(
                f"Archive bomb rejected: decompression ratio {info.file_size / comp_size:.1f}x > {MAX_DECOMPRESSION_RATIO}x on {info.filename}"
            )
        # Symlink check (Unix external_attr S_IFLNK = 0o120000)
        if (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError(f"Symlink entry rejected in archive: {info.filename}")

        target = (dest_dir / Path(*rel.parts)).resolve()
        if os.path.commonpath([str(dest_resolved), str(target)]) != str(dest_resolved):
            raise ValueError(f"Path jail violation during archive extraction: {info.filename}")

        target.parent.mkdir(parents=True, exist_ok=True)
        member_bytes = 0
        with zf.open(info, "r") as src_fh, target.open("wb") as out_fh:
            while chunk := src_fh.read(1024 * 1024):
                member_bytes += len(chunk)
                if member_bytes > MAX_UPLOAD_BYTES:
                    raise ValueError(f"Member {info.filename} exceeds max uncompressed size")
                out_fh.write(chunk)
        extracted.append(target)
    return extracted


def _safe_extract_zip(zip_bytes: bytes, dest_dir: Path) -> list[Path]:
    if len(zip_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Archive exceeds upload size limit ({MAX_UPLOAD_BYTES // (1024 * 1024)} MiB)")
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        return _extract_zip_handle(zf, dest_dir)


def _safe_extract_zip_file(zip_path: Path, dest_dir: Path) -> list[Path]:
    if zip_path.stat().st_size > MAX_UPLOAD_BYTES:
        raise ValueError(f"Archive exceeds upload size limit ({MAX_UPLOAD_BYTES // (1024 * 1024)} MiB)")
    with zipfile.ZipFile(zip_path, "r") as zf:
        return _extract_zip_handle(zf, dest_dir)


def _write_raw_files(files: list[tuple[str, bytes]], dest_dir: Path) -> list[Path]:
    written: list[Path] = []
    total_bytes = 0
    for raw_name, content in files:
        if raw_name.lower().endswith(".zip"):
            written.extend(_safe_extract_zip(content, dest_dir))
            continue
        total_bytes += len(content)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise ValueError(f"Uploaded batch exceeds limit ({MAX_UPLOAD_BYTES // (1024 * 1024)} MiB)")
        rel = _sanitize_rel_path(raw_name)
        target = (dest_dir / Path(*rel.parts)).resolve()
        dest_resolved = dest_dir.resolve()
        if os.path.commonpath([str(dest_resolved), str(target)]) != str(dest_resolved):
            raise ValueError(f"Path jail violation: {raw_name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        written.append(target)
    return written


def _infer_label_from_filename(rel: Path) -> str:
    # Support <root?>/<class>/<file> or class__sample.png
    parts = rel.parts
    if len(parts) >= 2:
        # Ignore common top-level wrapper folder like train/ or dataset/
        candidate = parts[-2]
        if candidate.lower() in {"images", "data", "dataset"} and len(parts) >= 3:
            candidate = parts[-3]
        return candidate
    stem = rel.stem
    if "__" in stem:
        return stem.split("__", 1)[0]
    return "default"


def _detect_modality_and_records(
    raw_dir: Path,
    override_modality: str | None = None,
    override_task: str | None = None,
    label_column: str | None = None,
    text_column: str | None = None,
) -> dict[str, Any]:
    files = sorted([p for p in raw_dir.rglob("*") if p.is_file()])
    img_files = [p for p in files if p.suffix.lower() in IMAGE_EXTENSIONS]
    tbl_files = [p for p in files if p.suffix.lower() in TABLE_EXTENSIONS]
    txt_files = [p for p in files if p.suffix.lower() in TEXT_EXTENSIONS]

    modality = override_modality
    if modality is None:
        if img_files and len(img_files) >= len(tbl_files):
            modality = "image"
        elif txt_files:
            modality = "text"
        elif tbl_files:
            # Inspect CSV columns to check if a text column dominates
            with tbl_files[0].open("r", encoding="utf-8-sig", newline="") as fh:
                delim = "\t" if tbl_files[0].suffix.lower() == ".tsv" else ","
                reader = csv.DictReader(fh, delimiter=delim)
                fieldnames = reader.fieldnames or []
                first_row = next(reader, None) or {}
            if text_column and text_column in fieldnames or any(c.lower() in {"text", "sentence", "document", "review", "prompt"} for c in fieldnames) or first_row and any(_is_text_like(v) for k, v in first_row.items() if k not in {label_column, "label", "target"}):
                modality = "text"
            else:
                modality = "tabular"
        else:
            raise ValueError("Unsupported or empty dataset upload: provide images (.png/.jpg/.webp/.bmp), CSV/TSV, JSONL, or TXT files.")

    items: list[dict[str, Any]] = []
    corrupt_files: list[str] = []
    extensions: Counter[str] = Counter()
    sizes: list[tuple[int, int]] = []

    if modality == "image":
        # Check optional CSV/TSV mapping filename or stem -> label
        label_map: dict[str, str] = {}
        label_keys = (label_column, "label", "class", "diagnosis", "level", "grade", "target", "category")
        for csv_path in tbl_files:
            delim = "\t" if csv_path.suffix.lower() == ".tsv" else ","
            with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh, delimiter=delim):
                    fn = (
                        row.get("filename")
                        or row.get("file")
                        or row.get("image")
                        or row.get("path")
                        or row.get("id_code")
                        or row.get("image_id")
                        or row.get("img_name")
                    )
                    lb = next((row.get(k) for k in label_keys if k and row.get(k) not in (None, "")), None)
                    if fn and lb is not None:
                        clean_lb = str(lb).strip()
                        p_fn = Path(str(fn).strip())
                        label_map[p_fn.name] = clean_lb
                        label_map[p_fn.stem] = clean_lb

        for fp in img_files:
            rel = fp.relative_to(raw_dir)
            ext = fp.suffix.lower()
            extensions[ext] += 1
            with fp.open("rb") as f_bin:
                digest = hashlib.file_digest(f_bin, "sha256").hexdigest()
            try:
                with Image.open(fp) as im:
                    w, h = im.size
                    im.verify()
                sizes.append((w, h))
            except (OSError, ValueError):
                corrupt_files.append(rel.as_posix())
                continue
            label = label_map.get(fp.name) or label_map.get(fp.stem) or _infer_label_from_filename(rel)
            items.append({
                "id": f"item_{len(items)}",
                "rel_path": rel.as_posix(),
                "abs_path": str(fp.resolve()),
                "ext": ext,
                "label": label,
                "sha256": digest,
                "width": w,
                "height": h,
                "group": label,
            })
        task = override_task or "image_classification"
        return {
            "modality": "image",
            "task": task,
            "items": items,
            "corrupt_files": corrupt_files,
            "extensions": dict(extensions),
            "sizes": sizes,
            "feature_names": [],
        }

    if modality == "text":
        rows: list[tuple[str, str, str]] = []
        for fp in txt_files + tbl_files:
            rel = fp.relative_to(raw_dir)
            ext = fp.suffix.lower()
            extensions[ext] += 1
            if ext == ".jsonl":
                for line in fp.read_text(encoding="utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    txt_val = str(obj.get(text_column or "text") or obj.get("sentence") or obj.get("content") or "")
                    lbl_val = str(obj.get(label_column or "label") or obj.get("class") or obj.get("category") or "default")
                    if txt_val.strip():
                        rows.append((txt_val.strip(), lbl_val.strip(), rel.as_posix()))
            elif ext in TABLE_EXTENSIONS:
                delim = "\t" if ext == ".tsv" else ","
                with fp.open("r", encoding="utf-8-sig", newline="") as fh:
                    reader = csv.DictReader(fh, delimiter=delim)
                    fnames = reader.fieldnames or []
                    tcol = text_column or next((c for c in fnames if c.lower() in {"text", "sentence", "document", "review"}), fnames[0] if fnames else "text")
                    lcol = label_column or next((c for c in fnames if c.lower() in {"label", "class", "target", "category"}), fnames[-1] if fnames else "label")
                    for r in reader:
                        txt_val = str(r.get(tcol) or "").strip()
                        lbl_val = str(r.get(lcol) or "default").strip()
                        if txt_val:
                            rows.append((txt_val, lbl_val, rel.as_posix()))
            else:  # .txt
                lbl_val = _infer_label_from_filename(rel)
                for line in fp.read_text(encoding="utf-8-sig").splitlines():
                    if line.strip():
                        rows.append((line.strip(), lbl_val, rel.as_posix()))

        for idx, (txt_val, lbl_val, rel_src) in enumerate(rows):
            digest = _sha256_bytes(f"{txt_val}::{lbl_val}".encode())
            items.append({
                "id": f"txt_{idx}",
                "rel_path": f"{rel_src}#{idx}",
                "text": txt_val,
                "label": lbl_val,
                "sha256": digest,
                "seq_tokens": len(txt_val.split()),
            })
        task = override_task or "text_classification"
        return {
            "modality": "text",
            "task": task,
            "items": items,
            "corrupt_files": corrupt_files,
            "extensions": dict(extensions),
            "sizes": [],
            "feature_names": [],
        }

    # Tabular modality
    if not tbl_files and not txt_files:
        raise ValueError("Tabular dataset requires .csv, .tsv, or .jsonl files")
    feature_names: list[str] = []
    parsed_rows: list[tuple[list[float], str, str]] = []
    for fp in tbl_files + txt_files:
        rel = fp.relative_to(raw_dir)
        ext = fp.suffix.lower()
        extensions[ext] += 1
        if ext in TABLE_EXTENSIONS:
            delim = "\t" if ext == ".tsv" else ","
            with fp.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=delim)
                fnames = list(reader.fieldnames or [])
                if not fnames:
                    continue
                lcol = label_column or next((c for c in fnames if c.lower() in {"label", "target", "y", "class"}), fnames[-1])
                feats = [c for c in fnames if c != lcol]
                if not feature_names:
                    feature_names = feats
                for r_idx, row in enumerate(reader):
                    try:
                        vec = [float(row[c]) for c in feature_names]
                        lbl = str(row[lcol]).strip()
                        parsed_rows.append((vec, lbl, f"{rel.as_posix()}#{r_idx}"))
                    except (KeyError, TypeError, ValueError):
                        corrupt_files.append(f"{rel.as_posix()}#{r_idx}")
        elif ext == ".jsonl":
            for r_idx, line in enumerate(fp.read_text(encoding="utf-8-sig").splitlines()):
                if not line.strip():
                    continue
                obj = json.loads(line)
                lcol = label_column or next((k for k in ("label", "target", "y", "class") if k in obj), list(obj.keys())[-1])
                feats = [k for k in obj if k != lcol]
                if not feature_names:
                    feature_names = feats
                try:
                    vec = [float(obj[c]) for c in feature_names]
                    parsed_rows.append((vec, str(obj[lcol]).strip(), f"{rel.as_posix()}#{r_idx}"))
                except (KeyError, TypeError, ValueError):
                    corrupt_files.append(f"{rel.as_posix()}#{r_idx}")

    # Infer regression vs classification unless overridden
    task = override_task
    if task is None:
        unique_lbls = {lbl for _, lbl, _ in parsed_rows}
        all_float = all(_is_float(lbl) for lbl in unique_lbls) if unique_lbls else False
        has_decimal = any("." in lbl for lbl in unique_lbls)
        if all_float and (has_decimal or len(unique_lbls) > 20):
            task = "tabular_regression"
        else:
            task = "tabular_classification"

    for idx, (vec, lbl, src_id) in enumerate(parsed_rows):
        digest = _sha256_bytes(json.dumps({"v": vec, "y": lbl}).encode("utf-8"))
        items.append({
            "id": f"row_{idx}",
            "rel_path": src_id,
            "features": vec,
            "label": float(lbl) if task == "tabular_regression" else lbl,
            "sha256": digest,
        })

    return {
        "modality": "tabular",
        "task": task,
        "items": items,
        "corrupt_files": corrupt_files,
        "extensions": dict(extensions),
        "sizes": [],
        "feature_names": feature_names,
    }


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _is_text_like(v: str | None) -> bool:
    if not v or _is_float(v):
        return False
    return len(v.split()) >= 3


def _assign_splits(
    items: list[dict[str, Any]],
    task: str,
    strategy: str = "stratified",
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    r_train, r_val, _r_test = ratios

    if strategy == "stratified" and "regression" not in task:
        by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_class[str(it["label"])].append(it)
        for cls_name in sorted(by_class):
            group = list(by_class[cls_name])
            rng.shuffle(group)
            n = len(group)
            if n >= 3:
                n_train = max(1, min(n - 2, round(n * r_train)))
                n_val = max(1, min(n - n_train - 1, round(n * r_val)))
            elif n == 2:
                n_train, n_val = 1, 1
            else:
                n_train, n_val = 1, 0
            splits["train"].extend(group[:n_train])
            splits["val"].extend(group[n_train : n_train + n_val])
            splits["test"].extend(group[n_train + n_val :])
    else:
        shuffled = list(items)
        if strategy != "temporal":
            rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = max(1, round(n * r_train)) if n > 0 else 0
        n_val = max(1 if n >= 3 else 0, round(n * r_val)) if n > n_train else 0
        splits["train"] = shuffled[:n_train]
        splits["val"] = shuffled[n_train : n_train + n_val]
        splits["test"] = shuffled[n_train + n_val :]

    counts = {
        "total": len(items),
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
    }
    return splits, counts


def _build_preprocess_and_profile(
    dataset_id: str,
    name: str,
    detected: dict[str, Any],
    strategy: str = "stratified",
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    target_image_size: int = 48,
    max_seq_len: int = 64,
    resize_mode: str = "resize",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    modality = detected["modality"]
    task = detected["task"]
    items = detected["items"]
    corrupt_files = detected["corrupt_files"]

    splits, counts = _assign_splits(items, task, strategy=strategy, seed=seed, ratios=ratios)

    # Duplicate & leakage analysis (PRD §15.4 & FR-M10-06)
    hash_splits: dict[str, set[str]] = defaultdict(set)
    hash_counts: Counter[str] = Counter()
    for split_name, split_items in splits.items():
        for it in split_items:
            h = it["sha256"]
            hash_counts[h] += 1
            hash_splits[h].add(split_name)

    duplicate_count = sum(c - 1 for c in hash_counts.values() if c > 1)
    leakage_hashes = [h for h, sp in hash_splits.items() if len(sp) > 1]
    leakage_count = len(leakage_hashes)

    # Class metadata & distribution
    if "regression" in task:
        class_names: list[str] = ["target"]
        num_classes = 1
        imbalance_ratio = 1.0
        missing_splits: list[str] = []
        min_train_support = counts["train"]
    else:
        class_names = sorted({str(it["label"]) for it in items})
        num_classes = max(len(class_names), 1)
        cls_counts = Counter(str(it["label"]) for it in items)
        min_c = min(cls_counts.values()) if cls_counts else 1
        max_c = max(cls_counts.values()) if cls_counts else 1
        imbalance_ratio = round(max_c / max(min_c, 1), 2)
        train_cls = Counter(str(it["label"]) for it in splits["train"])
        val_cls = {str(it["label"]) for it in splits["val"]}
        test_cls = {str(it["label"]) for it in splits["test"]}
        missing_splits = []
        for c in class_names:
            if c not in val_cls:
                missing_splits.append(f"Class '{c}' missing from val split")
            if c not in test_cls:
                missing_splits.append(f"Class '{c}' missing from test split")
        min_train_support = min((train_cls.get(c, 0) for c in class_names), default=0)

    # Preprocessing contract (strictly fit stats on TRAIN split only!)
    if modality == "image":
        layout = "NCHW"
        input_shape: list[int | str] = ["B", 3, target_image_size, target_image_size]
        preprocess = {
            "task": task,
            "modality": modality,
            "input_layout": layout,
            "num_classes": num_classes,
            "class_names": class_names,
            "target_size": [target_image_size, target_image_size],
            "channels": 3,
            "resize_mode": resize_mode,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "max_length": 64,
            "vocab_size": 2,
            "token_to_id": {"<pad>": 0, "<unk>": 1},
            "feature_names": [],
            "feature_means": [],
            "feature_stds": [],
        }
        sizes = detected["sizes"]
        aspects = [round(w / max(h, 1), 3) for w, h in sizes]
        aspects.sort()
        aspect_p50 = aspects[len(aspects) // 2] if aspects else 1.0
        stats = {
            "extensions": detected["extensions"],
            "aspect_p50": aspect_p50,
            "min_dim": min((min(w, h) for w, h in sizes), default=target_image_size),
            "max_dim": max((max(w, h) for w, h in sizes), default=target_image_size),
            "seq_len_p99": None,
        }
    elif modality == "text":
        layout = "BTD"
        input_shape = ["B", max_seq_len]
        # Deterministic vocab fit on train split
        tok_counts: Counter[str] = Counter()
        lengths: list[int] = []
        for it in splits["train"]:
            toks = re.findall(r"[a-z0-9]+", it["text"].lower())
            tok_counts.update(toks)
            lengths.append(len(toks))
        vocab = {"<pad>": 0, "<unk>": 1}
        for tok, _cnt in sorted(tok_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4998]:
            vocab[tok] = len(vocab)
        lengths.sort()
        p99 = lengths[int(0.99 * max(len(lengths) - 1, 0))] if lengths else 0
        preprocess = {
            "task": task,
            "modality": modality,
            "input_layout": layout,
            "num_classes": num_classes,
            "class_names": class_names,
            "target_size": [max_seq_len],
            "channels": 1,
            "resize_mode": "truncate",
            "mean": [0.0],
            "std": [1.0],
            "max_length": max_seq_len,
            "vocab_size": max(len(vocab), 256),
            "token_to_id": vocab,
            "feature_names": [],
            "feature_means": [],
            "feature_stds": [],
        }
        stats = {
            "extensions": detected["extensions"],
            "aspect_p50": None,
            "seq_len_p99": p99,
            "vocab_observed": len(vocab),
        }
    else:  # tabular
        layout = "BD"
        fnames = detected["feature_names"]
        n_feat = max(len(fnames), 1)
        input_shape = ["B", n_feat]
        train_vecs = [it["features"] for it in splits["train"]]
        means = [0.0] * n_feat
        stds = [1.0] * n_feat
        if train_vecs:
            for j in range(n_feat):
                col = [v[j] for v in train_vecs]
                m = sum(col) / len(col)
                var = sum((x - m) ** 2 for x in col) / max(len(col), 1)
                means[j] = round(m, 6)
                stds[j] = round(math.sqrt(var) if var > 1e-8 else 1.0, 6)
        preprocess = {
            "task": task,
            "modality": modality,
            "input_layout": layout,
            "num_classes": num_classes,
            "class_names": class_names,
            "target_size": [n_feat],
            "channels": 1,
            "resize_mode": "standardize",
            "mean": [0.0],
            "std": [1.0],
            "max_length": 64,
            "vocab_size": 2,
            "token_to_id": {"<pad>": 0, "<unk>": 1},
            "feature_names": fnames,
            "feature_means": means,
            "feature_stds": stds,
        }
        stats = {
            "extensions": detected["extensions"],
            "aspect_p50": None,
            "seq_len_p99": None,
            "num_features": n_feat,
            "feature_names": fnames,
        }

    # Feasibility rules (§15.4)
    feasibility: list[dict[str, str]] = []
    if leakage_count > 0:
        feasibility.append({
            "rule": "Duplicates across splits",
            "severity": "error",
            "message": f"{leakage_count} duplicate content hashes span train/val/test splits.",
            "recommendation": "Click 'Dedupe Leakage' before committing training.",
        })
    for msg in missing_splits:
        feasibility.append({
            "rule": "Split coverage",
            "severity": "error",
            "message": msg,
            "recommendation": "Re-split with stratified strategy or add more samples.",
        })
    if "regression" not in task and min_train_support < 20:
        feasibility.append({
            "rule": "Small class support",
            "severity": "warn",
            "message": f"Minimum train class has {min_train_support} samples (< 20).",
            "recommendation": "Enable data augmentation or transfer learning.",
        })
    if imbalance_ratio > 10.0:
        feasibility.append({
            "rule": "Imbalance",
            "severity": "warn",
            "message": f"Max/min class ratio is {imbalance_ratio} (> 10).",
            "recommendation": "Enable class weights or focal loss in training config.",
        })
    corrupt_rate = len(corrupt_files) / max(len(items) + len(corrupt_files), 1)
    if corrupt_files and corrupt_rate > 0.01:
        feasibility.append({
            "rule": "Corrupt files",
            "severity": "warn",
            "message": f"{len(corrupt_files)} corrupt files skipped ({corrupt_rate * 100:.1f}%).",
            "recommendation": "Inspect skipped files in Quality tab.",
        })
    if counts["test"] < 30:
        feasibility.append({
            "rule": "Test size",
            "severity": "warn",
            "message": f"Test split has {counts['test']} samples (< 30).",
            "recommendation": "Metrics will have wider bootstrap confidence intervals.",
        })
    if stats.get("seq_len_p99") and stats["seq_len_p99"] > max_seq_len:
        feasibility.append({
            "rule": "Sequence limit",
            "severity": "warn",
            "message": f"p99 token length ({stats['seq_len_p99']}) exceeds max_seq_len ({max_seq_len}).",
            "recommendation": "Increase max_seq_len or enable truncation.",
        })

    label_to_idx = {name: i for i, name in enumerate(class_names)}
    manifest_splits: dict[str, list[dict[str, Any]]] = {}
    for sname, s_items in splits.items():
        manifest_splits[sname] = [
            {
                **it,
                "label_idx": float(it["label"]) if "regression" in task else label_to_idx[str(it["label"])],
            }
            for it in s_items
        ]

    # Sample preview (up to 12 entries across classes)
    preview_samples = []
    for it in splits["train"][:12]:
        prev = {
            "id": it["id"],
            "rel_path": it["rel_path"],
            "label": it["label"],
        }
        if "text" in it:
            prev["snippet"] = it["text"][:140]
        if "features" in it:
            prev["snippet"] = ", ".join(f"{v:.2f}" for v in it["features"][:5])
        if "width" in it:
            prev["snippet"] = f"{it['width']}x{it['height']} ({it.get('ext', '')})"
        preview_samples.append(prev)

    manifest = {
        "dataset_id": dataset_id,
        "modality": modality,
        "task": task,
        "class_names": class_names,
        "splits": manifest_splits,
    }
    snapshot_hash = "sha256:" + _sha256_bytes(json.dumps(manifest, sort_keys=True).encode("utf-8"))[:24]

    has_error = any(f["severity"] == "error" for f in feasibility)
    profile = {
        "dataset_id": dataset_id,
        "name": name,
        "modality": modality,
        "task": task,
        "counts": counts,
        "classes": {
            "num": num_classes,
            "multilabel": False,
            "names": class_names,
            "distribution": dict(Counter(str(it["label"]) for it in items)) if "regression" not in task else {},
        },
        "input": {
            "layout": layout,
            "shape": input_shape,
            "channels": input_shape[1] if modality == "image" else 1,
        },
        "stats": stats,
        "quality": {
            "corrupt": len(corrupt_files),
            "corrupt_files": corrupt_files[:20],
            "duplicates": duplicate_count,
            "leakage": leakage_count,
            "imbalance_ratio": imbalance_ratio,
        },
        "splits": {
            "strategy": strategy,
            "seed": seed,
            "ratios": list(ratios),
        },
        "feasibility": feasibility,
        "preview": preview_samples,
        "snapshot_hash": snapshot_hash,
        "status": "blocked_leakage" if has_error else "ready",
        "is_provisional": False,
    }
    return profile, preprocess, manifest, snapshot_hash


def _finalize_ingested_dataset(
    db: ProjectDatabase,
    *,
    dataset_id: str,
    name: str,
    raw_dir: Path,
    storage_dir: Path,
    override_modality: str | None = None,
    override_task: str | None = None,
    split_strategy: str = "stratified",
    seed: int = 42,
    target_image_size: int = 48,
    max_seq_len: int = 64,
    label_column: str | None = None,
    text_column: str | None = None,
) -> dict[str, Any]:
    detected = _detect_modality_and_records(
        raw_dir,
        override_modality=override_modality,
        override_task=override_task,
        label_column=label_column,
        text_column=text_column,
    )
    if not detected["items"]:
        raise ValueError("No valid non-corrupt samples could be parsed from dataset.")

    profile, preprocess, manifest, snapshot_hash = _build_preprocess_and_profile(
        dataset_id,
        name,
        detected,
        strategy=split_strategy,
        seed=seed,
        target_image_size=target_image_size,
        max_seq_len=max_seq_len,
    )
    return db.save_dataset(
        dataset_id=dataset_id,
        name=name,
        modality=detected["modality"],
        task=detected["task"],
        status=profile["status"],
        profile=profile,
        preprocess=preprocess,
        snapshot_hash=snapshot_hash,
        storage_path=str(storage_dir),
        manifest=manifest,
    )


def ingest_uploaded_dataset(
    db: ProjectDatabase,
    name: str,
    files: list[tuple[str, bytes]],
    *,
    override_modality: str | None = None,
    override_task: str | None = None,
    split_strategy: str = "stratified",
    seed: int = 42,
    target_image_size: int = 48,
    max_seq_len: int = 64,
    label_column: str | None = None,
    text_column: str | None = None,
) -> dict[str, Any]:
    dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
    ds_dir = (db.data_dir / "datasets" / dataset_id).resolve()
    raw_dir = ds_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    _write_raw_files(files, raw_dir)
    return _finalize_ingested_dataset(
        db,
        dataset_id=dataset_id,
        name=name,
        raw_dir=raw_dir,
        storage_dir=ds_dir,
        override_modality=override_modality,
        override_task=override_task,
        split_strategy=split_strategy,
        seed=seed,
        target_image_size=target_image_size,
        max_seq_len=max_seq_len,
        label_column=label_column,
        text_column=text_column,
    )


def ingest_local_dataset(
    db: ProjectDatabase,
    local_path: str,
    name: str | None = None,
    *,
    override_modality: str | None = None,
    override_task: str | None = None,
    split_strategy: str = "stratified",
    seed: int = 42,
    target_image_size: int = 48,
    max_seq_len: int = 64,
    label_column: str | None = None,
    text_column: str | None = None,
) -> dict[str, Any]:
    """Ingest a local directory in-place (no copy) or a local .zip archive from disk."""
    cleaned = local_path.strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError("Provide a valid local folder or .zip file path.")
    src = Path(cleaned).expanduser()
    if not src.exists():
        raise ValueError(f"Local path does not exist: {src}")

    dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
    ds_name = (name or "").strip() or src.stem
    if src.is_dir():
        raw_dir = src.resolve()
        storage_dir = raw_dir
    elif src.is_file() and src.suffix.lower() == ".zip":
        ds_dir = (db.data_dir / "datasets" / dataset_id).resolve()
        raw_dir = ds_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        _safe_extract_zip_file(src, raw_dir)
        storage_dir = ds_dir
    else:
        raise ValueError("Local path must be a dataset directory or a .zip archive.")

    return _finalize_ingested_dataset(
        db,
        dataset_id=dataset_id,
        name=ds_name,
        raw_dir=raw_dir,
        storage_dir=storage_dir,
        override_modality=override_modality,
        override_task=override_task,
        split_strategy=split_strategy,
        seed=seed,
        target_image_size=target_image_size,
        max_seq_len=max_seq_len,
        label_column=label_column,
        text_column=text_column,
    )


def reprofile_dataset(
    db: ProjectDatabase,
    dataset_id: str,
    *,
    override_modality: str | None = None,
    override_task: str | None = None,
    split_strategy: str = "stratified",
    seed: int = 42,
    target_image_size: int = 48,
    max_seq_len: int = 64,
    dedupe: bool = False,
) -> dict[str, Any]:
    ds = db.get_dataset(dataset_id)
    if ds is None:
        raise ValueError("Dataset not found")
    storage = Path(ds["storage_path"])
    raw_dir = storage / "raw" if (storage / "raw").is_dir() else storage
    detected = _detect_modality_and_records(
        raw_dir,
        override_modality=override_modality or ds["modality"],
        override_task=override_task or ds["task"],
    )
    if dedupe:
        seen_hashes: set[str] = set()
        unique_items = []
        for it in detected["items"]:
            if it["sha256"] not in seen_hashes:
                seen_hashes.add(it["sha256"])
                unique_items.append(it)
        detected["items"] = unique_items

    profile, preprocess, manifest, snapshot_hash = _build_preprocess_and_profile(
        dataset_id,
        ds["name"],
        detected,
        strategy=split_strategy,
        seed=seed,
        target_image_size=target_image_size,
        max_seq_len=max_seq_len,
    )
    return db.save_dataset(
        dataset_id=dataset_id,
        name=ds["name"],
        modality=detected["modality"],
        task=detected["task"],
        status=profile["status"],
        profile=profile,
        preprocess=preprocess,
        snapshot_hash=snapshot_hash,
        storage_path=ds["storage_path"],
        manifest=manifest,
    )


def _draw_shape_sample(cls_name: str, idx: int, size: int = 48) -> Image.Image:
    rng = random.Random(1000 + idx * 31 + sum(ord(c) for c in cls_name))
    palettes = {
        "circle": ((18, 28, 48), (56, 189, 248)),
        "square": ((34, 22, 46), (244, 114, 182)),
        "triangle": ((18, 42, 30), (61, 220, 151)),
        "cross": ((44, 30, 18), (255, 197, 61)),
    }
    bg_base, fg_base = palettes[cls_name]
    bg = tuple(max(0, min(255, c + rng.randint(-12, 12))) for c in bg_base)
    fg = tuple(max(0, min(255, c + rng.randint(-18, 18))) for c in fg_base)
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)
    pad = rng.randint(8, 12)
    dx = rng.randint(-3, 3)
    dy = rng.randint(-3, 3)
    x0, y0, x1, y1 = pad + dx, pad + dy, size - pad + dx, size - pad + dy
    if cls_name == "circle":
        draw.ellipse([x0, y0, x1, y1], fill=fg)
    elif cls_name == "square":
        draw.rectangle([x0, y0, x1, y1], fill=fg)
    elif cls_name == "triangle":
        mid = (x0 + x1) // 2
        draw.polygon([(mid, y0), (x1, y1), (x0, y1)], fill=fg)
    else:
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        w = max(4, (x1 - x0) // 4)
        draw.rectangle([cx - w, y0, cx + w, y1], fill=fg)
        draw.rectangle([x0, cy - w, x1, cy + w], fill=fg)
    return img


def generate_mixed_format_image_files(count_per_class: int = 24, size: int = 48) -> list[tuple[str, bytes]]:
    """Create mixed PNG/JPEG/BMP image files for bundled Vision Shapes sample or T1 tests."""
    classes = ["circle", "square", "triangle", "cross"]
    exts = [("PNG", ".png"), ("JPEG", ".jpg"), ("BMP", ".bmp")]
    files: list[tuple[str, bytes]] = []
    idx = 0
    for cls_name in classes:
        for i in range(count_per_class):
            img = _draw_shape_sample(cls_name, idx, size=size)
            fmt, ext = exts[(idx + i) % len(exts)]
            buf = io.BytesIO()
            img.save(buf, format=fmt)
            files.append((f"{cls_name}/{cls_name}_{i:02d}{ext}", buf.getvalue()))
            idx += 1
    return files


def create_sample_dataset(db: ProjectDatabase, kind: str = "vision_shapes") -> dict[str, Any]:
    """Generate a bundled license-safe local sample dataset (PRD FR-M15-07)."""
    if kind == "vision_shapes":
        files = generate_mixed_format_image_files(count_per_class=24, size=48)
        return ingest_uploaded_dataset(
            db,
            "Sample Geometric Shapes (Mixed PNG/JPG/BMP)",
            files,
            override_modality="image",
            override_task="image_classification",
            target_image_size=48,
        )

    if kind == "text_topics":
        templates = {
            "vision": [
                "convolutional kernels extract spatial edges textures and feature maps",
                "residual skip connections stabilize deep image classifier training",
                "vision transformers divide images into patches with positional embeddings",
                "batch normalization and max pooling compress image height and width",
            ],
            "nlp": [
                "self attention computes contextual token representations across sequences",
                "byte pair tokenizers map text sentences into integer embedding indices",
                "bidirectional lstm encoders summarize sequential grammar and meaning",
                "causal decoder language models predict next tokens with masking",
            ],
            "tabular": [
                "linear layers with layer normalization predict structured spreadsheet columns",
                "standardized numeric features prevent gradient explosion in dense mlps",
                "hubers and mean squared error measure continuous tabular regression targets",
                "gated feature fusion weights numeric attributes in risk modeling",
            ],
            "systems": [
                "safetensors checkpoints avoid pickle deserialization vulnerabilities",
                "half batch gradient accumulation recovers from cuda out of memory",
                "deterministic seeds ensure reproducible cpu and gpu training runs",
                "libcst formats generated neural module source files deterministically",
            ],
        }
        lines = []
        rng = random.Random(42)
        for cls_name, sents in templates.items():
            for i in range(32):
                base = sents[i % len(sents)]
                extra = rng.choice(["pipeline", "layer", "tensor", "matrix", "gradient"])
                lines.append(json.dumps({"text": f"{base} {extra} item{i}", "label": cls_name}))
        return ingest_uploaded_dataset(
            db,
            "Sample ML Topics Corpus (JSONL)",
            [("topics.jsonl", "\n".join(lines).encode("utf-8"))],
            override_modality="text",
            override_task="text_classification",
            max_seq_len=24,
        )

    if kind in {"tabular_synth", "tabular_reg_synth"}:
        is_reg = kind == "tabular_reg_synth"
        rng = random.Random(42)
        buf = io.StringIO()
        writer = csv.writer(buf)
        cols = [f"f{i}" for i in range(16)] + ["target"]
        writer.writerow(cols)
        for idx in range(160):
            if is_reg:
                feats = [round(rng.gauss(0.0, 1.0), 4) for _ in range(16)]
                y = round(2.5 * feats[0] - 1.7 * feats[1] + 0.8 * feats[2] + rng.gauss(0, 0.1), 4)
                writer.writerow([*feats, y])
            else:
                cls_idx = idx % 3
                center = (cls_idx - 1) * 1.8
                feats = [round(rng.gauss(center if j < 4 else 0.0, 0.5), 4) for j in range(16)]
                writer.writerow([*feats, f"cluster_{cls_idx}"])
        return ingest_uploaded_dataset(
            db,
            "Sample Tabular Regression (CSV)" if is_reg else "Sample Tabular 3-Class (CSV)",
            [("tabular.csv", buf.getvalue().encode("utf-8"))],
            override_modality="tabular",
            override_task="tabular_regression" if is_reg else "tabular_classification",
        )

    raise ValueError(f"Unknown sample dataset kind: {kind}")


def dataset_profile_to_draft(profile: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_id": profile["dataset_id"],
        "name": profile["name"],
        "modality": profile["modality"],
        "task": profile["task"],
        "input_layout": profile["input"]["layout"],
        "input_shape": profile["input"]["shape"],
        "num_classes": profile["classes"]["num"],
        "class_names": profile["classes"]["names"],
        "split_strategy": profile["splits"]["strategy"],
        "split_ratios": tuple(profile["splits"]["ratios"]),
        "is_provisional": False,
    }


def _adapt_graph_to_profile(graph: dict[str, Any], profile: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    adapted = json.loads(json.dumps(graph))
    fixes: list[dict[str, Any]] = []
    in_shape = profile["input"]["shape"]
    num_classes = profile["classes"]["num"]
    modality = profile["modality"]
    task = profile["task"]

    for node in adapted.get("nodes", []):
        cid = node["catalog_id"]
        params = node.setdefault("arch_params", {})
        if cid == "input_image" and modality == "image" and len(in_shape) == 4:
            old = (params.get("channels"), params.get("height"), params.get("width"))
            new = (int(in_shape[1]), int(in_shape[2]), int(in_shape[3]))
            if old != new:
                params["channels"], params["height"], params["width"] = new
                fixes.append({"node_id": node["id"], "kind": "input_resized", "detail": f"Updated input to C={new[0]}, H={new[1]}, W={new[2]}"})
        elif cid == "input_sequence" and modality == "text" and len(in_shape) >= 2:
            new_len = int(in_shape[1])
            if params.get("seq_len") != new_len:
                params["seq_len"] = new_len
                fixes.append({"node_id": node["id"], "kind": "input_resized", "detail": f"Updated sequence length to T={new_len}"})
        elif cid == "input_tabular" and modality == "tabular" and len(in_shape) >= 2:
            new_feat = int(in_shape[1])
            if params.get("num_features") != new_feat:
                params["num_features"] = new_feat
                fixes.append({"node_id": node["id"], "kind": "input_resized", "detail": f"Updated tabular features to D={new_feat}"})
        elif cid.startswith("head_"):
            if task == "tabular_regression":
                if cid == "head_tabular_regression":
                    params["out_features"] = 1
            elif params.get("num_classes") != num_classes:
                old_c = params.get("num_classes")
                params["num_classes"] = num_classes
                fixes.append({"node_id": node["id"], "kind": "head_relocked", "detail": f"Head num_classes updated {old_c} -> {num_classes}"})
    return adapted, fixes


def bind_dataset_to_project(
    db: ProjectDatabase,
    project_id: str,
    dataset_id: str,
    *,
    allow_cross_task: bool = False,
) -> dict[str, Any]:
    """Bind or swap a profiled dataset onto a project with PRD §15.5 Swap Cascade."""
    proj = db.get_project(project_id)
    if proj is None:
        raise ValueError("Project not found")
    ds = db.get_dataset(dataset_id)
    if ds is None:
        raise ValueError("Dataset not found")
    profile = ds["profile"]
    if profile["status"] == "blocked_leakage":
        raise ValueError("Dataset has cross-split duplicate leakage; run Dedupe Leakage first.")

    old_tc = proj.get("task_card")
    draft = dataset_profile_to_draft(profile)
    new_tc = build_task_card(draft)

    if old_tc and not allow_cross_task and (old_tc.get("task") != new_tc["task"] or old_tc.get("modality") != new_tc["modality"]):
        return {
            "blocked_requires_fork": True,
            "reason": (
                f"Dataset swap changes task/modality from {old_tc.get('modality')}/{old_tc.get('task')} "
                f"to {new_tc['modality']}/{new_tc['task']}. Fork project or apply a matching baseline."
            ),
            "old_task": old_tc.get("task"),
            "new_task": new_tc["task"],
            "project": proj,
        }

    adapted_graph, fixes = _adapt_graph_to_profile(proj["graph"], profile)
    ev = IncrementalShapeEngine().evaluate(adapted_graph, new_tc)
    updated_proj = db.bind_dataset_to_project(
        project_id,
        dataset_id=dataset_id,
        profile=profile,
        dataset_draft=draft,
        task_card=new_tc,
        updated_graph=adapted_graph,
    )
    return {
        "blocked_requires_fork": False,
        "fixes_applied": fixes,
        "l1_valid": ev["valid"],
        "l1_errors": ev["issues"],
        "stale_runs_marked": True,
        "project": updated_proj,
    }
