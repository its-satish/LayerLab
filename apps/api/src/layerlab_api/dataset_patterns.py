"""Universal dataset folder/archive pattern detection, perceptual hashing, deduplication, and preview helpers."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import wave
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}
TABLE_EXTENSIONS = {".csv", ".tsv"}
TEXT_EXTENSIONS = {".jsonl", ".txt"}

_SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "tr": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
    "eval": "test",
}
_MASK_DIR_HINTS = {"mask", "masks", "seg", "segmentation", "segmentations", "gt", "ground_truth", "labels_mask"}
_WRAPPER_DIR_HINTS = {"images", "image", "img", "imgs", "data", "dataset", "raw", "jpegimages", "audio", "wav", "clips"}
_LABEL_COL_CANDIDATES = ("label", "class", "diagnosis", "level", "grade", "target", "category", "y", "species")
_FILE_COL_CANDIDATES = ("filename", "file", "image", "image_path", "path", "id_code", "image_id", "img_name", "audio", "audio_path")
_GROUP_COL_CANDIDATES = ("patient_id", "subject_id", "group_id", "group", "patient", "subject", "series_id", "user_id")
_TIME_COL_CANDIDATES = ("timestamp", "datetime", "date", "time", "step", "timestep", "frame", "t")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_float_str(val: str | None) -> bool:
    if val is None or not str(val).strip():
        return False
    try:
        float(val)
        return True
    except ValueError:
        return False


def is_text_like(val: str | None) -> bool:
    if not val or is_float_str(val):
        return False
    return len(str(val).split()) >= 3


def compute_image_dhash(img: Image.Image) -> str:
    """Compute a 64-bit difference hash (dHash) hex string for perceptual near-duplicate detection."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = (arr[:, :-1] > arr[:, 1:]).reshape(-1)
    bits = 0
    for b in diff:
        bits = (bits << 1) | int(b)
    return f"{bits:016x}"


def hamming_distance_hex(a: str, b: str) -> int:
    try:
        return (int(a, 16) ^ int(b, 16)).bit_count()
    except ValueError:
        return 64


def infer_source_split_and_label(rel: Path) -> tuple[str | None, str]:
    """Infer optional pre-split (train/val/test) and class label from arbitrary folder nesting."""
    parts = rel.parts
    src_split: str | None = None
    for part in parts[:-1]:
        mapped = _SPLIT_ALIASES.get(part.lower())
        if mapped:
            src_split = mapped
            break

    label = "default"
    dir_parts = [p for p in parts[:-1] if p.lower() not in _SPLIT_ALIASES and p.lower() not in _WRAPPER_DIR_HINTS]
    if dir_parts:
        label = dir_parts[-1]
    elif "__" in rel.stem:
        label = rel.stem.split("__", 1)[0]
    return src_split, label


def infer_group_from_stem(stem: str, fallback: str) -> str:
    m = re.match(r"^([A-Za-z0-9]+?)[_-](?:left|right|l|r|scan|slice|crop|\d+)$", stem, re.IGNORECASE)
    return m.group(1) if m else fallback


def _parse_yaml_or_txt_classes(files: list[Path]) -> list[str]:
    for fp in files:
        if fp.name.lower() in {"classes.txt", "obj.names", "labels.txt"}:
            lines = [ln.strip() for ln in fp.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
            if lines:
                return lines
    for fp in files:
        if fp.suffix.lower() in {".yaml", ".yml"}:
            txt = fp.read_text(encoding="utf-8-sig", errors="replace")
            m = re.search(r"names\s*:\s*\[([^\]]+)\]", txt)
            if m:
                return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
            names_dict = re.findall(r"^\s*\d+\s*:\s*(.+)$", txt, re.MULTILINE)
            if names_dict:
                return [s.strip().strip("'\"") for s in names_dict if s.strip()]
            block = re.search(r"names\s*:\s*\n((?:\s*-\s*.+\n?)+)", txt)
            if block:
                return [ln.strip().lstrip("-").strip().strip("'\"") for ln in block.group(1).splitlines() if ln.strip()]
    return []


def _normalize_row_lookup(row: dict[str, Any], candidates: tuple[str, ...], explicit: str | None = None) -> tuple[str | None, Any]:
    lower_map = {str(k).lower(): k for k in row}
    if explicit:
        key = explicit if explicit in row else lower_map.get(explicit.lower())
        if key is not None:
            return key, row.get(key)
    for c in candidates:
        key = lower_map.get(c)
        if key is not None and row.get(key) not in (None, ""):
            return key, row.get(key)
    return None, None


def _parse_csv_image_meta(
    tbl_files: list[Path],
    label_column: str | None,
    group_column: str | None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    meta_by_name: dict[str, dict[str, Any]] = {}
    columns_seen: list[str] = []
    for csv_path in tbl_files:
        delim = "\t" if csv_path.suffix.lower() == ".tsv" else ","
        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=delim)
                if reader.fieldnames:
                    for col in reader.fieldnames:
                        if col not in columns_seen:
                            columns_seen.append(col)
                for row in reader:
                    _fk, fn_val = _normalize_row_lookup(row, _FILE_COL_CANDIDATES)
                    if not fn_val:
                        continue
                    _lk, lb_val = _normalize_row_lookup(row, _LABEL_COL_CANDIDATES, explicit=label_column)
                    _gk, grp_val = _normalize_row_lookup(row, _GROUP_COL_CANDIDATES, explicit=group_column)
                    _sk, spl_val = _normalize_row_lookup(row, ("split", "subset", "fold"))
                    p_fn = Path(str(fn_val).strip())
                    entry = {
                        "label": str(lb_val).strip() if lb_val not in (None, "") else None,
                        "group": str(grp_val).strip() if grp_val not in (None, "") else None,
                        "source_split": _SPLIT_ALIASES.get(str(spl_val or "").strip().lower()),
                    }
                    meta_by_name[p_fn.name] = entry
                    meta_by_name[p_fn.stem] = entry
        except (OSError, csv.Error, UnicodeDecodeError):
            continue
    return meta_by_name, columns_seen


def _scan_coco_or_mask_annotations(
    raw_dir: Path,
    img_files: list[Path],
    json_files: list[Path],
    txt_files: list[Path],
    xml_files: list[Path],
    meta_files: list[Path],
) -> dict[str, Any] | None:
    """Detect COCO JSON, YOLO TXT, Pascal VOC XML, or paired Image+Mask directories."""
    img_by_name = {fp.name: fp for fp in img_files}
    img_by_stem = {fp.stem: fp for fp in img_files}

    # 1. COCO JSON detection / segmentation
    for jp in json_files:
        try:
            obj = json.loads(jp.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("images"), list) and isinstance(obj.get("annotations"), list):
            cats = {int(c["id"]): str(c.get("name", f"cls_{c['id']}")) for c in obj.get("categories", []) if "id" in c}
            imgs_map = {int(im["id"]): im for im in obj["images"] if "id" in im}
            anns_by_img: dict[int, list[dict[str, Any]]] = {}
            has_seg = False
            for ann in obj["annotations"]:
                iid = ann.get("image_id")
                if iid is None:
                    continue
                anns_by_img.setdefault(int(iid), []).append(ann)
                if ann.get("segmentation"):
                    has_seg = True
            cat_names = sorted(set(cats.values())) or ["object"]
            cat_to_idx = {name: idx + (1 if has_seg else 0) for idx, name in enumerate(cat_names)}
            items: list[dict[str, Any]] = []
            corrupt: list[str] = []
            sizes: list[tuple[int, int]] = []
            exts: Counter[str] = Counter()
            for iid, im_rec in imgs_map.items():
                fn = Path(str(im_rec.get("file_name", ""))).name
                fp = img_by_name.get(fn) or img_by_stem.get(Path(fn).stem)
                if fp is None or not fp.exists():
                    continue
                with fp.open("rb") as fh:
                    digest = hashlib.file_digest(fh, "sha256").hexdigest()
                try:
                    with Image.open(fp) as pil_im:
                        w, h = pil_im.size
                        dhash = compute_image_dhash(pil_im)
                except (OSError, ValueError):
                    corrupt.append(fp.relative_to(raw_dir).as_posix())
                    continue
                exts[fp.suffix.lower()] += 1
                sizes.append((w, h))
                anns = anns_by_img.get(iid, [])
                boxes: list[list[float]] = []
                polys: list[dict[str, Any]] = []
                primary_lbl = "background" if has_seg else cat_names[0]
                for ann in anns:
                    cid_raw = int(ann.get("category_id", 0))
                    cname = cats.get(cid_raw, cat_names[0])
                    cidx = cat_to_idx.get(cname, 1 if has_seg else 0)
                    primary_lbl = cname
                    bb = ann.get("bbox")
                    if isinstance(bb, list) and len(bb) >= 4 and w > 0 and h > 0:
                        bx, by, bw, bh = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
                        boxes.append([
                            round(max(0.0, (bx + bw / 2.0) / w), 5),
                            round(max(0.0, (by + bh / 2.0) / h), 5),
                            round(max(0.0, min(1.0, bw / w)), 5),
                            round(max(0.0, min(1.0, bh / h)), 5),
                            int(cidx),
                        ])
                    seg = ann.get("segmentation")
                    if isinstance(seg, list) and seg:
                        polys.append({"class_idx": int(cidx), "polygons": seg})
                rel = fp.relative_to(raw_dir)
                src_split, _ = infer_source_split_and_label(rel)
                items.append({
                    "id": f"coco_{len(items)}",
                    "rel_path": rel.as_posix(),
                    "abs_path": str(fp.resolve()),
                    "ext": fp.suffix.lower(),
                    "label": primary_lbl,
                    "boxes": boxes,
                    "polygons": polys,
                    "sha256": digest,
                    "dhash": dhash,
                    "width": w,
                    "height": h,
                    "source_split": src_split,
                    "group": infer_group_from_stem(fp.stem, primary_lbl),
                })
            if items:
                return {
                    "modality": "image",
                    "task": "semantic_segmentation" if has_seg else "object_detection",
                    "detected_pattern": "COCO Segmentation JSON" if has_seg else "COCO Detection JSON",
                    "items": items,
                    "corrupt_files": corrupt,
                    "extensions": dict(exts),
                    "sizes": sizes,
                    "feature_names": [],
                    "class_names": (["background"] + cat_names) if has_seg else cat_names,
                }

    # 2. YOLO TXT detection / segmentation
    yolo_txts = [
        t for t in txt_files
        if t.name.lower() not in {"classes.txt", "obj.names", "labels.txt", "readme.txt"}
        and img_by_stem.get(t.stem) is not None
    ]
    if yolo_txts:
        class_names_cfg = _parse_yaml_or_txt_classes(txt_files + meta_files)
        all_cls_ids: set[int] = set()
        parsed_map: dict[Path, tuple[list[list[float]], list[dict[str, Any]], bool]] = {}
        is_poly = False
        for tp in yolo_txts:
            lines = [ln.strip() for ln in tp.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
            boxes: list[list[float]] = []
            polys: list[dict[str, Any]] = []
            valid_txt = True
            for ln in lines:
                parts = ln.split()
                if len(parts) < 5 or not is_float_str(parts[0]):
                    valid_txt = False
                    break
                cls_id = int(float(parts[0]))
                vals = [float(x) for x in parts[1:]]
                all_cls_ids.add(cls_id)
                if len(parts) == 5:
                    boxes.append([vals[0], vals[1], vals[2], vals[3], cls_id])
                else:
                    is_poly = True
                    polys.append({"class_idx": cls_id + 1, "norm_polygon": vals})
            if valid_txt and (boxes or polys or len(lines) == 0):
                parsed_map[img_by_stem[tp.stem]] = (boxes, polys, valid_txt)
        if parsed_map:
            max_cid = max(all_cls_ids, default=0)
            cls_names = class_names_cfg if len(class_names_cfg) > max_cid else [f"class_{i}" for i in range(max_cid + 1)]
            items = []
            corrupt = []
            sizes = []
            exts = Counter()
            for fp in img_files:
                if fp not in parsed_map:
                    continue
                boxes, polys, _ = parsed_map[fp]
                with fp.open("rb") as fh:
                    digest = hashlib.file_digest(fh, "sha256").hexdigest()
                try:
                    with Image.open(fp) as pil_im:
                        w, h = pil_im.size
                        dhash = compute_image_dhash(pil_im)
                except (OSError, ValueError):
                    corrupt.append(fp.relative_to(raw_dir).as_posix())
                    continue
                exts[fp.suffix.lower()] += 1
                sizes.append((w, h))
                first_cid = int(boxes[0][4]) if boxes else (int(polys[0]["class_idx"]) - 1 if polys else 0)
                lbl = cls_names[first_cid] if first_cid < len(cls_names) else f"class_{first_cid}"
                rel = fp.relative_to(raw_dir)
                src_split, _ = infer_source_split_and_label(rel)
                items.append({
                    "id": f"yolo_{len(items)}",
                    "rel_path": rel.as_posix(),
                    "abs_path": str(fp.resolve()),
                    "ext": fp.suffix.lower(),
                    "label": lbl,
                    "boxes": boxes,
                    "polygons": polys,
                    "sha256": digest,
                    "dhash": dhash,
                    "width": w,
                    "height": h,
                    "source_split": src_split,
                    "group": infer_group_from_stem(fp.stem, lbl),
                })
            if items:
                return {
                    "modality": "image",
                    "task": "semantic_segmentation" if is_poly else "object_detection",
                    "detected_pattern": "YOLO Polygon Segmentation" if is_poly else "YOLO Detection TXT",
                    "items": items,
                    "corrupt_files": corrupt,
                    "extensions": dict(exts),
                    "sizes": sizes,
                    "feature_names": [],
                    "class_names": (["background"] + cls_names) if is_poly else cls_names,
                }

    # 3. Pascal VOC XML detection
    voc_xmls = [xp for xp in xml_files if img_by_stem.get(xp.stem) is not None]
    if voc_xmls:
        voc_classes: set[str] = set()
        temp_recs: list[tuple[Path, list[tuple[float, float, float, float, str]]]] = []
        for xp in voc_xmls:
            try:
                root = ET.fromstring(xp.read_text(encoding="utf-8-sig", errors="replace"))
            except ET.ParseError:
                continue
            objs = []
            for obj_el in root.findall("object"):
                cname = (obj_el.findtext("name") or "object").strip()
                bb_el = obj_el.find("bndbox")
                if bb_el is None:
                    continue
                xmin = float(bb_el.findtext("xmin") or 0)
                ymin = float(bb_el.findtext("ymin") or 0)
                xmax = float(bb_el.findtext("xmax") or 1)
                ymax = float(bb_el.findtext("ymax") or 1)
                voc_classes.add(cname)
                objs.append((xmin, ymin, xmax, ymax, cname))
            temp_recs.append((img_by_stem[xp.stem], objs))
        if temp_recs:
            cls_names = sorted(voc_classes) or ["object"]
            c_idx = {c: i for i, c in enumerate(cls_names)}
            items = []
            corrupt = []
            sizes = []
            exts = Counter()
            for fp, objs in temp_recs:
                with fp.open("rb") as fh:
                    digest = hashlib.file_digest(fh, "sha256").hexdigest()
                try:
                    with Image.open(fp) as pil_im:
                        w, h = pil_im.size
                        dhash = compute_image_dhash(pil_im)
                except (OSError, ValueError):
                    corrupt.append(fp.relative_to(raw_dir).as_posix())
                    continue
                exts[fp.suffix.lower()] += 1
                sizes.append((w, h))
                boxes = [
                    [
                        round((xmin + xmax) / (2.0 * max(w, 1)), 5),
                        round((ymin + ymax) / (2.0 * max(h, 1)), 5),
                        round(max(0.0, (xmax - xmin) / max(w, 1)), 5),
                        round(max(0.0, (ymax - ymin) / max(h, 1)), 5),
                        c_idx.get(cname, 0),
                    ]
                    for xmin, ymin, xmax, ymax, cname in objs
                ]
                lbl = objs[0][4] if objs else cls_names[0]
                rel = fp.relative_to(raw_dir)
                src_split, _ = infer_source_split_and_label(rel)
                items.append({
                    "id": f"voc_{len(items)}",
                    "rel_path": rel.as_posix(),
                    "abs_path": str(fp.resolve()),
                    "ext": fp.suffix.lower(),
                    "label": lbl,
                    "boxes": boxes,
                    "sha256": digest,
                    "dhash": dhash,
                    "width": w,
                    "height": h,
                    "source_split": src_split,
                    "group": infer_group_from_stem(fp.stem, lbl),
                })
            if items:
                return {
                    "modality": "image",
                    "task": "object_detection",
                    "detected_pattern": "Pascal VOC XML Detection",
                    "items": items,
                    "corrupt_files": corrupt,
                    "extensions": dict(exts),
                    "sizes": sizes,
                    "feature_names": [],
                    "class_names": cls_names,
                }

    # 4. Paired Images + Masks folders (e.g., images/ + masks/)
    mask_candidates = [
        fp for fp in img_files
        if any(p.lower() in _MASK_DIR_HINTS for p in fp.relative_to(raw_dir).parts[:-1])
        or fp.stem.lower().endswith("_mask")
    ]
    if mask_candidates and len(mask_candidates) < len(img_files):
        mask_by_stem: dict[str, Path] = {}
        for mp in mask_candidates:
            clean_stem = mp.stem[:-5] if mp.stem.lower().endswith("_mask") else mp.stem
            mask_by_stem[clean_stem] = mp
        src_imgs = [fp for fp in img_files if fp not in set(mask_candidates)]
        paired = [(fp, mask_by_stem[fp.stem]) for fp in src_imgs if fp.stem in mask_by_stem]
        if paired:
            items = []
            corrupt = []
            sizes = []
            exts = Counter()
            max_mask_val = 1
            for fp, mp in paired:
                with fp.open("rb") as fh:
                    digest = hashlib.file_digest(fh, "sha256").hexdigest()
                try:
                    with Image.open(fp) as pil_im:
                        w, h = pil_im.size
                        dhash = compute_image_dhash(pil_im)
                    with Image.open(mp) as m_im:
                        arr = np.asarray(m_im.convert("L"), dtype=np.uint8)
                        uniq = np.unique(arr)
                        if len(uniq) == 2 and int(uniq.max()) > 10:
                            # Binary 0/255 masks map to class 0/1
                            max_mask_val = max(max_mask_val, 1)
                        elif int(uniq.max()) < 64:
                            max_mask_val = max(max_mask_val, int(uniq.max()))
                except (OSError, ValueError):
                    corrupt.append(fp.relative_to(raw_dir).as_posix())
                    continue
                exts[fp.suffix.lower()] += 1
                sizes.append((w, h))
                rel = fp.relative_to(raw_dir)
                src_split, lbl = infer_source_split_and_label(rel)
                items.append({
                    "id": f"seg_{len(items)}",
                    "rel_path": rel.as_posix(),
                    "abs_path": str(fp.resolve()),
                    "mask_path": str(mp.resolve()),
                    "ext": fp.suffix.lower(),
                    "label": f"mask_{lbl}",
                    "sha256": digest,
                    "dhash": dhash,
                    "width": w,
                    "height": h,
                    "source_split": src_split,
                    "group": infer_group_from_stem(fp.stem, lbl),
                })
            if items:
                cls_names = ["background"] + [f"region_{i}" for i in range(1, max_mask_val + 1)]
                return {
                    "modality": "image",
                    "task": "semantic_segmentation",
                    "detected_pattern": "Paired Images + Masks",
                    "items": items,
                    "corrupt_files": corrupt,
                    "extensions": dict(exts),
                    "sizes": sizes,
                    "feature_names": [],
                    "class_names": cls_names,
                }
    return None


def _parse_audio_dataset(
    raw_dir: Path,
    audio_files: list[Path],
    meta_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    corrupt: list[str] = []
    exts: Counter[str] = Counter()
    durations: list[float] = []
    for fp in audio_files:
        rel = fp.relative_to(raw_dir)
        ext = fp.suffix.lower()
        exts[ext] += 1
        with fp.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        dur = 1.0
        sr = 16000
        if ext == ".wav":
            try:
                with wave.open(str(fp), "rb") as wf:
                    sr = wf.getframerate() or 16000
                    dur = wf.getnframes() / float(sr)
            except (wave.Error, OSError):
                corrupt.append(rel.as_posix())
                continue
        durations.append(dur)
        meta = meta_by_name.get(fp.name) or meta_by_name.get(fp.stem) or {}
        src_split, folder_lbl = infer_source_split_and_label(rel)
        lbl = meta.get("label") or folder_lbl
        items.append({
            "id": f"aud_{len(items)}",
            "rel_path": rel.as_posix(),
            "abs_path": str(fp.resolve()),
            "ext": ext,
            "label": str(lbl),
            "sample_rate": sr,
            "duration_sec": round(dur, 3),
            "sha256": digest,
            "source_split": meta.get("source_split") or src_split,
            "group": meta.get("group") or infer_group_from_stem(fp.stem, str(lbl)),
        })
    return {
        "modality": "audio",
        "task": "audio_classification",
        "detected_pattern": "Audio Folder / Metadata",
        "items": items,
        "corrupt_files": corrupt,
        "extensions": dict(exts),
        "sizes": [],
        "durations": durations,
        "feature_names": [],
    }


def _parse_timeseries_or_tabular(
    raw_dir: Path,
    tbl_files: list[Path],
    txt_files: list[Path],
    override_task: str | None,
    label_column: str | None,
    group_column: str | None,
    window_size: int,
    window_stride: int,
) -> dict[str, Any]:
    # Case A: Per-series CSV files organized under class folders (<class>/*.csv)
    nested_csvs = [fp for fp in tbl_files if len(fp.relative_to(raw_dir).parts) >= 2]
    if nested_csvs and (
        len({fp.relative_to(raw_dir).parts[-2] for fp in nested_csvs}) > 1
        or (override_task and override_task.startswith("time_series"))
    ):
        items: list[dict[str, Any]] = []
        corrupt: list[str] = []
        exts: Counter[str] = Counter()
        fnames_out: list[str] = []
        for fp in nested_csvs:
            rel = fp.relative_to(raw_dir)
            src_split, lbl = infer_source_split_and_label(rel)
            delim = "\t" if fp.suffix.lower() == ".tsv" else ","
            exts[fp.suffix.lower()] += 1
            seq_rows: list[list[float]] = []
            try:
                with fp.open("r", encoding="utf-8-sig", newline="") as fh:
                    reader = csv.DictReader(fh, delimiter=delim)
                    fnames = list(reader.fieldnames or [])
                    num_cols = [c for c in fnames if c.lower() not in _TIME_COL_CANDIDATES and c != label_column]
                    if not fnames_out:
                        fnames_out = num_cols
                    for row in reader:
                        seq_rows.append([float(row[c]) if is_float_str(row.get(c)) else 0.0 for c in fnames_out])
            except (OSError, csv.Error, ValueError):
                corrupt.append(rel.as_posix())
                continue
            if not seq_rows:
                continue
            # Pad/truncate to window_size
            d_dim = max(len(fnames_out), 1)
            seq = (seq_rows[:window_size] + [[0.0] * d_dim] * max(0, window_size - len(seq_rows)))
            digest = sha256_bytes(json.dumps(seq).encode("utf-8"))
            items.append({
                "id": f"ts_{len(items)}",
                "rel_path": rel.as_posix(),
                "sequence": seq,
                "label": lbl,
                "sha256": digest,
                "source_split": src_split,
                "group": lbl,
            })
        if items:
            return {
                "modality": "tabular",
                "task": override_task or "time_series_classification",
                "detected_pattern": "Per-Sample Time-Series Folder",
                "items": items,
                "corrupt_files": corrupt,
                "extensions": dict(exts),
                "sizes": [],
                "feature_names": fnames_out,
                "window_size": window_size,
            }

    # Case B: Single/multiple CSV/TSV/JSONL files
    feature_names: list[str] = []
    parsed_rows: list[tuple[list[float], str, str, str | None]] = []
    cat_vocabs: dict[str, dict[str, int]] = {}
    corrupt_files: list[str] = []
    extensions: Counter[str] = Counter()
    has_time_col = False
    raw_dict_rows: list[tuple[dict[str, Any], str]] = []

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
                for r_idx, row in enumerate(reader):
                    raw_dict_rows.append((row, f"{rel.as_posix()}#{r_idx}"))
        elif ext == ".jsonl":
            for r_idx, line in enumerate(fp.read_text(encoding="utf-8-sig").splitlines()):
                if line.strip():
                    raw_dict_rows.append((json.loads(line), f"{rel.as_posix()}#{r_idx}"))

    if not raw_dict_rows:
        raise ValueError("Tabular/time-series dataset requires non-empty .csv, .tsv, or .jsonl files.")

    all_cols = list(raw_dict_rows[0][0].keys())
    lcol, _ = _normalize_row_lookup(raw_dict_rows[0][0], _LABEL_COL_CANDIDATES, explicit=label_column)
    if lcol is None:
        lcol = all_cols[-1]
    tcol, _ = _normalize_row_lookup(raw_dict_rows[0][0], _TIME_COL_CANDIDATES)
    gcol, _ = _normalize_row_lookup(raw_dict_rows[0][0], _GROUP_COL_CANDIDATES, explicit=group_column)
    has_time_col = tcol is not None and (override_task is None or override_task.startswith("time_series"))

    ignored = {c for c in (lcol, tcol, gcol) if c}
    feature_names = [c for c in all_cols if c not in ignored] or [c for c in all_cols if c != lcol]

    for row, src_id in raw_dict_rows:
        vec: list[float] = []
        valid_row = True
        for col in feature_names:
            raw_v = row.get(col)
            if is_float_str(None if raw_v is None else str(raw_v)):
                vec.append(float(str(raw_v)))
            elif raw_v is not None and str(raw_v).strip() != "":
                vocab = cat_vocabs.setdefault(col, {})
                s_val = str(raw_v).strip()
                if s_val not in vocab:
                    vocab[s_val] = len(vocab)
                vec.append(float(vocab[s_val]))
            else:
                valid_row = False
                break
        if not valid_row or row.get(lcol) in (None, ""):
            corrupt_files.append(src_id)
            continue
        grp = str(row[gcol]).strip() if gcol and row.get(gcol) not in (None, "") else None
        parsed_rows.append((vec, str(row[lcol]).strip(), src_id, grp))

    unique_lbls = {lbl for _, lbl, _, _ in parsed_rows}
    all_float = bool(unique_lbls) and all(is_float_str(lbl) for lbl in unique_lbls)
    has_decimal = any("." in lbl for lbl in unique_lbls)
    inferred_reg = all_float and (has_decimal or len(unique_lbls) > 20)

    if has_time_col and len(parsed_rows) >= max(window_size, 4):
        task = override_task or ("time_series_regression" if inferred_reg else "time_series_classification")
        items = []
        # Group windows by group_id if present so windows never cross entities
        grouped_series: dict[str, list[tuple[list[float], str, str]]] = {}
        for vec, lbl, src_id, grp in parsed_rows:
            grouped_series.setdefault(grp or "_all", []).append((vec, lbl, src_id))
        for grp_key, series in grouped_series.items():
            for st in range(0, max(1, len(series) - window_size + 1), max(1, window_stride)):
                chunk = series[st : st + window_size]
                if len(chunk) < window_size:
                    pad = [chunk[-1][0]] * (window_size - len(chunk))
                    seq = [x[0] for x in chunk] + pad
                else:
                    seq = [x[0] for x in chunk]
                tgt_lbl = chunk[-1][1]
                digest = sha256_bytes(json.dumps({"s": seq, "y": tgt_lbl}).encode("utf-8"))
                items.append({
                    "id": f"ts_{len(items)}",
                    "rel_path": f"{chunk[0][2]}..{chunk[-1][2]}",
                    "sequence": seq,
                    "label": float(tgt_lbl) if "regression" in task else tgt_lbl,
                    "sha256": digest,
                    "group": grp_key if grp_key != "_all" else str(tgt_lbl),
                })
        return {
            "modality": "tabular",
            "task": task,
            "detected_pattern": f"Time-Series CSV (time={tcol}, win={window_size})",
            "items": items,
            "corrupt_files": corrupt_files,
            "extensions": dict(extensions),
            "sizes": [],
            "feature_names": feature_names,
            "window_size": window_size,
        }

    task = override_task or ("tabular_regression" if inferred_reg else "tabular_classification")
    items = []
    for idx, (vec, lbl, src_id, grp) in enumerate(parsed_rows):
        digest = sha256_bytes(json.dumps({"v": vec, "y": lbl}).encode("utf-8"))
        items.append({
            "id": f"row_{idx}",
            "rel_path": src_id,
            "features": vec,
            "label": float(lbl) if "regression" in task else lbl,
            "sha256": digest,
            "group": grp or str(lbl),
        })
    return {
        "modality": "tabular",
        "task": task,
        "detected_pattern": "Tabular CSV/TSV/JSONL",
        "items": items,
        "corrupt_files": corrupt_files,
        "extensions": dict(extensions),
        "sizes": [],
        "feature_names": feature_names,
    }


def _try_multimodal_manifest(
    raw_dir: Path,
    tbl_files: list[Path],
    img_by_name: dict[str, Path],
    img_by_stem: dict[str, Path],
    label_column: str | None,
    text_column: str | None,
    group_column: str | None,
) -> dict[str, Any] | None:
    for fp in tbl_files:
        delim = "\t" if fp.suffix.lower() == ".tsv" else ","
        try:
            with fp.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh, delimiter=delim)
                fnames = list(reader.fieldnames or [])
                rows = list(reader)
        except (OSError, csv.Error, UnicodeDecodeError):
            continue
        if not rows or not fnames:
            continue
        fcol, _ = _normalize_row_lookup(rows[0], _FILE_COL_CANDIDATES)
        lcol, _ = _normalize_row_lookup(rows[0], _LABEL_COL_CANDIDATES, explicit=label_column)
        tcol, _ = _normalize_row_lookup(rows[0], ("text", "notes", "report", "caption", "description"), explicit=text_column)
        gcol, _ = _normalize_row_lookup(rows[0], _GROUP_COL_CANDIDATES, explicit=group_column)
        if not fcol or not lcol:
            continue
        num_cols = [
            c for c in fnames
            if c not in {fcol, lcol, tcol, gcol}
            and is_float_str(rows[0].get(c))
        ]
        # Multimodal requires BOTH an image reference AND text or numeric metadata columns
        if not num_cols and not tcol:
            continue
        items: list[dict[str, Any]] = []
        sizes: list[tuple[int, int]] = []
        corrupt: list[str] = []
        exts: Counter[str] = Counter()
        for r_idx, row in enumerate(rows):
            ref = str(row.get(fcol) or "").strip()
            img_p = img_by_name.get(Path(ref).name) or img_by_stem.get(Path(ref).stem)
            if img_p is None:
                continue
            with img_p.open("rb") as f_bin:
                digest = hashlib.file_digest(f_bin, "sha256").hexdigest()
            try:
                with Image.open(img_p) as pil_im:
                    w, h = pil_im.size
                    dhash = compute_image_dhash(pil_im)
            except (OSError, ValueError):
                corrupt.append(img_p.relative_to(raw_dir).as_posix())
                continue
            exts[img_p.suffix.lower()] += 1
            sizes.append((w, h))
            feats = [float(row[c]) if is_float_str(row.get(c)) else 0.0 for c in num_cols]
            txt = str(row.get(tcol) or "").strip() if tcol else ""
            lbl = str(row.get(lcol) or "default").strip()
            grp = str(row.get(gcol) or lbl).strip() if gcol else infer_group_from_stem(img_p.stem, lbl)
            items.append({
                "id": f"mm_{len(items)}",
                "rel_path": img_p.relative_to(raw_dir).as_posix(),
                "abs_path": str(img_p.resolve()),
                "ext": img_p.suffix.lower(),
                "width": w,
                "height": h,
                "dhash": dhash,
                "features": feats,
                "text": txt,
                "label": lbl,
                "sha256": digest,
                "group": grp,
            })
        if items:
            return {
                "modality": "multimodal",
                "task": "multimodal_classification",
                "detected_pattern": "Multimodal Manifest (Image + Metadata)",
                "items": items,
                "corrupt_files": corrupt,
                "extensions": dict(exts),
                "sizes": sizes,
                "feature_names": num_cols,
            }
    return None


def detect_universal_dataset(
    raw_dir: Path,
    *,
    override_modality: str | None = None,
    override_task: str | None = None,
    label_column: str | None = None,
    text_column: str | None = None,
    group_column: str | None = None,
    window_size: int = 32,
    window_stride: int = 8,
) -> dict[str, Any]:
    """Auto-detect arbitrary folder/archive layouts across all supported modalities & tasks."""
    files = sorted([p for p in raw_dir.rglob("*") if p.is_file() and "__MACOSX" not in p.parts])
    img_files = [p for p in files if p.suffix.lower() in IMAGE_EXTENSIONS]
    audio_files = [p for p in files if p.suffix.lower() in AUDIO_EXTENSIONS]
    tbl_files = [p for p in files if p.suffix.lower() in TABLE_EXTENSIONS]
    txt_files = [p for p in files if p.suffix.lower() in TEXT_EXTENSIONS]
    json_files = [p for p in files if p.suffix.lower() == ".json"]
    xml_files = [p for p in files if p.suffix.lower() == ".xml"]
    meta_files = [p for p in files if p.suffix.lower() in {".yaml", ".yml"}]

    img_by_name = {fp.name: fp for fp in img_files}
    img_by_stem = {fp.stem: fp for fp in img_files}

    # Check explicit Multimodal manifest first when requested or when mixed CSV + image + extra cols match
    if override_modality == "multimodal" or override_task == "multimodal_classification":
        mm = _try_multimodal_manifest(raw_dir, tbl_files, img_by_name, img_by_stem, label_column, text_column, group_column)
        if mm:
            return mm

    # Check COCO / YOLO / Pascal VOC / Image+Mask segmentation when images exist
    if img_files and override_modality in (None, "image"):
        annotated = _scan_coco_or_mask_annotations(raw_dir, img_files, json_files, txt_files, xml_files, meta_files)
        if annotated is not None:
            if override_task:
                annotated["task"] = override_task
            return annotated

    # Infer primary modality automatically
    modality = override_modality
    if modality is None:
        if tbl_files and img_files:
            mm = _try_multimodal_manifest(raw_dir, tbl_files, img_by_name, img_by_stem, label_column, text_column, group_column)
            if mm is not None:
                return mm
        if audio_files and len(audio_files) >= len(img_files) and len(audio_files) >= len(tbl_files):
            modality = "audio"
        elif img_files and len(img_files) >= len(tbl_files):
            modality = "image"
        elif txt_files and not tbl_files:
            modality = "text"
        elif tbl_files:
            with tbl_files[0].open("r", encoding="utf-8-sig", newline="") as fh:
                delim = "\t" if tbl_files[0].suffix.lower() == ".tsv" else ","
                reader = csv.DictReader(fh, delimiter=delim)
                fieldnames = reader.fieldnames or []
                first_row = next(reader, None) or {}
            if (
                (text_column and text_column in fieldnames)
                or any(c.lower() in {"text", "sentence", "document", "review", "prompt"} for c in fieldnames)
                or (first_row and any(is_text_like(v) for k, v in first_row.items() if k not in {label_column, "label", "target"}))
            ):
                modality = "text"
            else:
                modality = "tabular"
        else:
            raise ValueError(
                "Unsupported or empty dataset: provide images, audio (.wav/.flac), CSV/TSV, JSONL/TXT, COCO/YOLO/VOC, or image+masks."
            )

    if modality == "audio":
        meta_map, _cols = _parse_csv_image_meta(tbl_files, label_column, group_column)
        res = _parse_audio_dataset(raw_dir, audio_files, meta_map)
        if override_task:
            res["task"] = override_task
        return res

    if modality == "image":
        meta_map, _cols = _parse_csv_image_meta(tbl_files, label_column, group_column)
        items: list[dict[str, Any]] = []
        corrupt_files: list[str] = []
        extensions: Counter[str] = Counter()
        sizes: list[tuple[int, int]] = []
        saw_source_split = False

        for fp in img_files:
            rel = fp.relative_to(raw_dir)
            ext = fp.suffix.lower()
            extensions[ext] += 1
            with fp.open("rb") as f_bin:
                digest = hashlib.file_digest(f_bin, "sha256").hexdigest()
            try:
                with Image.open(fp) as im:
                    w, h = im.size
                    dhash = compute_image_dhash(im)
                sizes.append((w, h))
            except (OSError, ValueError):
                corrupt_files.append(rel.as_posix())
                continue
            src_split, folder_lbl = infer_source_split_and_label(rel)
            csv_meta = meta_map.get(fp.name) or meta_map.get(fp.stem) or {}
            eff_split = csv_meta.get("source_split") or src_split
            if eff_split:
                saw_source_split = True
            label = csv_meta.get("label") or folder_lbl
            grp = csv_meta.get("group") or infer_group_from_stem(fp.stem, str(label))
            items.append({
                "id": f"item_{len(items)}",
                "rel_path": rel.as_posix(),
                "abs_path": str(fp.resolve()),
                "ext": ext,
                "label": str(label),
                "sha256": digest,
                "dhash": dhash,
                "width": w,
                "height": h,
                "source_split": eff_split,
                "group": grp,
            })

        pattern_name = "Image CSV Manifest" if meta_map else ("Image Split Folders ({train/val/test}/class)" if saw_source_split else "Image Class Folders")
        return {
            "modality": "image",
            "task": override_task or "image_classification",
            "detected_pattern": pattern_name,
            "items": items,
            "corrupt_files": corrupt_files,
            "extensions": dict(extensions),
            "sizes": sizes,
            "feature_names": [],
        }

    if modality == "text":
        rows: list[tuple[str, str, str, str | None]] = []
        corrupt_files = []
        extensions = Counter()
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
                    grp_val = obj.get(group_column or "group") if (group_column or "group") in obj else None
                    if txt_val.strip():
                        rows.append((txt_val.strip(), lbl_val.strip(), rel.as_posix(), str(grp_val) if grp_val else None))
            elif ext in TABLE_EXTENSIONS:
                delim = "\t" if ext == ".tsv" else ","
                with fp.open("r", encoding="utf-8-sig", newline="") as fh:
                    reader = csv.DictReader(fh, delimiter=delim)
                    fnames = reader.fieldnames or []
                    tcol = text_column or next((c for c in fnames if c.lower() in {"text", "sentence", "document", "review"}), fnames[0] if fnames else "text")
                    lcol = label_column or next((c for c in fnames if c.lower() in _LABEL_COL_CANDIDATES), fnames[-1] if fnames else "label")
                    gcol = group_column or next((c for c in fnames if c.lower() in _GROUP_COL_CANDIDATES), None)
                    for r in reader:
                        txt_val = str(r.get(tcol) or "").strip()
                        lbl_val = str(r.get(lcol) or "default").strip()
                        grp_val = str(r.get(gcol) or "").strip() if gcol else None
                        if txt_val:
                            rows.append((txt_val, lbl_val, rel.as_posix(), grp_val or None))
            else:
                src_split, lbl_val = infer_source_split_and_label(rel)
                for line in fp.read_text(encoding="utf-8-sig").splitlines():
                    if line.strip():
                        rows.append((line.strip(), lbl_val, rel.as_posix(), None))

        items = []
        for idx, (txt_val, lbl_val, rel_src, grp_val) in enumerate(rows):
            norm_txt = re.sub(r"\s+", " ", txt_val.lower()).strip()
            digest = sha256_bytes(f"{norm_txt}::{lbl_val}".encode())
            items.append({
                "id": f"txt_{idx}",
                "rel_path": f"{rel_src}#{idx}",
                "text": txt_val,
                "label": lbl_val,
                "sha256": digest,
                "group": grp_val or lbl_val,
                "seq_tokens": len(txt_val.split()),
            })
        return {
            "modality": "text",
            "task": override_task or "text_classification",
            "detected_pattern": "Text Corpus (JSONL/CSV/TXT)",
            "items": items,
            "corrupt_files": corrupt_files,
            "extensions": dict(extensions),
            "sizes": [],
            "feature_names": [],
        }

    return _parse_timeseries_or_tabular(
        raw_dir,
        tbl_files,
        txt_files,
        override_task,
        label_column,
        group_column,
        window_size,
        window_stride,
    )


def deduplicate_items(
    items: list[dict[str, Any]],
    mode: str = "exact",
    phash_threshold: int = 4,
) -> tuple[list[dict[str, Any]], int, int]:
    """Deduplicate dataset items using exact SHA-256 and/or perceptual image dHash clustering."""
    if mode == "group_lock":
        return list(items), 0, 0

    kept: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    kept_dhashes: list[str] = []
    exact_removed = 0
    near_removed = 0

    # Keep items tagged as train first so val/test leaks are pruned preferentially
    ordered = sorted(items, key=lambda it: 0 if it.get("source_split") == "train" else 1)
    for it in ordered:
        h = str(it.get("sha256", ""))
        if mode in ("exact", "both") and h in seen_sha:
            exact_removed += 1
            continue
        dh = str(it.get("dhash") or "")
        if mode in ("phash", "both") and dh:
            if any(hamming_distance_hex(dh, prev_dh) <= phash_threshold for prev_dh in kept_dhashes):
                near_removed += 1
                continue
            kept_dhashes.append(dh)
        seen_sha.add(h)
        kept.append(it)
    return kept, exact_removed, near_removed


def render_preview_image_bytes(
    item: dict[str, Any],
    task: str,
    max_size: int = 180,
    overlay: bool = True,
) -> tuple[bytes, str]:
    """Render a resized JPEG thumbnail for preview UI, optionally drawing detection boxes or segmentation mask."""
    fp = Path(str(item.get("abs_path") or ""))
    if not fp.exists():
        raise FileNotFoundError("Image sample not found on disk")
    with Image.open(fp) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if overlay and task == "semantic_segmentation" and item.get("mask_path"):
            mp = Path(str(item["mask_path"]))
            if mp.exists():
                with Image.open(mp) as m_im:
                    mask_l = m_im.convert("L").resize((w, h), Image.Resampling.NEAREST)
                    arr = np.asarray(mask_l, dtype=np.uint8)
                    base = np.asarray(rgb, dtype=np.float32)
                    fg = arr > 0
                    if fg.any():
                        palette = np.array([[0, 0, 0], [56, 189, 248], [61, 220, 151], [255, 197, 61], [255, 92, 92]], dtype=np.float32)
                        color_mask = palette[arr % len(palette)]
                        base[fg] = base[fg] * 0.55 + color_mask[fg] * 0.45
                        rgb = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
        elif overlay and task == "object_detection" and item.get("boxes"):
            draw = ImageDraw.Draw(rgb)
            for box in item["boxes"][:25]:
                if len(box) < 4:
                    continue
                cx, cy, bw, bh = float(box[0]) * w, float(box[1]) * h, float(box[2]) * w, float(box[3]) * h
                x0, y0, x1, y1 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0
                draw.rectangle([x0, y0, x1, y1], outline=(34, 211, 238), width=max(2, w // 128))
        rgb.thumbnail((max_size, max_size), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85)
        return buf.getvalue(), "image/jpeg"
