from __future__ import annotations

import csv
import io
import json
import math
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any

from .dataset_patterns import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, TABLE_EXTENSIONS, TEXT_EXTENSIONS
from .db import ProjectDatabase

MAX_TESTBENCH_FILES = 200

_TESTBENCH_SUBPROCESS_SCRIPT = r'''
import json, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file

artifact_dir = Path(sys.argv[1])
payload_path = Path(sys.argv[2])
sys.path.insert(0, str(artifact_dir))

from model import LayerLabModel
from preprocess import INPUT_SPECS, PreprocessConfig, encode_tabular_row, encode_text_ids, encode_timeseries_seq, load_audio_tensor, load_image_tensor

prep_cfg = PreprocessConfig()
model = LayerLabModel()
state = load_file(str(artifact_dir / "model_best.safetensors"))
model.load_state_dict(state, strict=True)
model.eval()

samples = json.loads(payload_path.read_text(encoding="utf-8"))
in_name = INPUT_SPECS[0][0]
is_reg = "regression" in prep_cfg.task
class_names = list(prep_cfg.class_names) if prep_cfg.class_names else [f"class_{i}" for i in range(max(prep_cfg.num_classes, 1))]

results = []
with torch.no_grad():
    for s in samples:
        t0 = time.perf_counter()
        if prep_cfg.modality in ("image", "multimodal") and "file_path" in s:
            tensor = load_image_tensor(s["file_path"], prep_cfg).unsqueeze(0)
        elif prep_cfg.modality == "audio":
            tensor = load_audio_tensor(s.get("file_path"), prep_cfg).unsqueeze(0)
        elif prep_cfg.task.startswith("time_series") and "sequence" in s:
            tensor = encode_timeseries_seq(s["sequence"], prep_cfg).unsqueeze(0)
        elif prep_cfg.modality == "text":
            tensor = encode_text_ids(s["text"], prep_cfg).unsqueeze(0)
        else:
            tensor = encode_tabular_row(s["features"], prep_cfg).unsqueeze(0)
        out = model(**{in_name: tensor})
        logits = out[0] if isinstance(out, (tuple, list)) else out
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if is_reg:
            val = float(logits.reshape(-1)[0].item())
            results.append({
                "filename": s["filename"],
                "predicted_class": 0,
                "predicted_label": f"{val:.4f}",
                "predicted_value": round(val, 6),
                "confidence": 1.0,
                "probs": [],
                "latency_ms": latency_ms,
                "snippet": s.get("snippet", ""),
            })
        elif prep_cfg.task == "object_detection" and logits.ndim == 4:
            gh, gw = logits.shape[2], logits.shape[3]
            n_cls = max(len(class_names), 1)
            c_end = min(logits.shape[1], 4 + n_cls)
            if c_end > 4:
                probs_map = torch.softmax(logits[0, 4:c_end, :, :], dim=0)
                cell_best_vals, _ = probs_map.max(dim=0)
                flat_idx = int(torch.argmax(cell_best_vals).item())
                gy, gx = divmod(flat_idx, max(gw, 1))
                probs = probs_map[:, gy, gx].cpu().tolist()
                best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
                pred_conf = float(probs[best_idx])
            else:
                gy, gx = gh // 2, gw // 2
                probs = [1.0]
                best_idx = 0
                pred_conf = 1.0
            cx = (gx + float(torch.sigmoid(logits[0, 0, gy, gx]).item())) / max(gw, 1)
            cy = (gy + float(torch.sigmoid(logits[0, 1, gy, gx]).item())) / max(gh, 1)
            bw = min(1.0, max(0.02, float(torch.sigmoid(logits[0, 2, gy, gx]).item())))
            bh = min(1.0, max(0.02, float(torch.sigmoid(logits[0, 3, gy, gx]).item())))
            best_lbl = class_names[best_idx] if best_idx < len(class_names) else f"class_{best_idx}"
            results.append({
                "filename": s["filename"],
                "predicted_class": best_idx,
                "predicted_label": best_lbl,
                "predicted_value": best_idx,
                "confidence": round(pred_conf, 6),
                "probs": [round(float(p), 6) for p in probs[:10]],
                "latency_ms": latency_ms,
                "snippet": f"{s.get('snippet', '')} | box=({cx:.2f},{cy:.2f},{bw:.2f},{bh:.2f})",
            })
        elif prep_cfg.task == "semantic_segmentation" and logits.ndim == 4:
            pred_mask = torch.argmax(logits[0], dim=0)
            total_px = max(int(pred_mask.numel()), 1)
            probs = [(pred_mask == c).float().sum().item() / total_px for c in range(logits.shape[1])]
            fg_probs = probs[1:] if len(probs) > 1 else probs
            fg_best_offset = int(max(range(len(fg_probs)), key=lambda i: fg_probs[i]))
            best_idx = (fg_best_offset + 1) if (len(probs) > 1 and fg_probs[fg_best_offset] > 0.01) else 0
            fg_pct = (1.0 - probs[0]) * 100.0 if len(probs) > 1 else 100.0
            best_lbl = class_names[best_idx] if best_idx < len(class_names) else f"class_{best_idx}"
            results.append({
                "filename": s["filename"],
                "predicted_class": best_idx,
                "predicted_label": best_lbl,
                "predicted_value": best_idx,
                "confidence": round(float(probs[best_idx]), 6),
                "probs": [round(float(p), 6) for p in probs[:10]],
                "latency_ms": latency_ms,
                "snippet": f"{s.get('snippet', '')} | fg={fg_pct:.1f}% mask={tuple(pred_mask.shape)}",
            })
        elif logits.ndim == 4:
            pooled = logits.mean(dim=(2, 3))
            probs = torch.softmax(pooled[0], dim=0).cpu().tolist()
            best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
            best_lbl = class_names[best_idx] if best_idx < len(class_names) else f"class_{best_idx}"
            results.append({
                "filename": s["filename"],
                "predicted_class": best_idx,
                "predicted_label": best_lbl,
                "predicted_value": best_idx,
                "confidence": round(float(probs[best_idx]), 6),
                "probs": [round(float(p), 6) for p in probs[:10]],
                "latency_ms": latency_ms,
                "snippet": f"{s.get('snippet', '')} ({tuple(logits.shape)})",
            })
        else:
            probs = torch.softmax(logits[0], dim=0).cpu().tolist()
            best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
            best_lbl = class_names[best_idx] if best_idx < len(class_names) else f"class_{best_idx}"
            results.append({
                "filename": s["filename"],
                "predicted_class": best_idx,
                "predicted_label": best_lbl,
                "predicted_value": best_idx,
                "confidence": round(float(probs[best_idx]), 6),
                "probs": [round(float(p), 6) for p in probs[:10]],
                "latency_ms": latency_ms,
                "snippet": s.get("snippet", ""),
            })

print(json.dumps({"results": results}))
'''


def _expected_extensions_for_modality(modality: str) -> set[str]:
    if modality in ("image", "multimodal"):
        return IMAGE_EXTENSIONS
    if modality == "audio":
        return AUDIO_EXTENSIONS
    if modality == "text":
        return TEXT_EXTENSIONS | TABLE_EXTENSIONS
    return TABLE_EXTENSIONS | {".json", ".jsonl"}


def run_testbench_batch(
    db: ProjectDatabase,
    run_id: str,
    files: list[tuple[str, bytes]],
) -> dict[str, Any]:
    """Execute Test Bench batch inference using the exact emitted model & preprocess.py (FR-M12-01..04)."""
    if not files:
        raise ValueError("Provide at least 1 file for Test Bench inference.")
    if len(files) > MAX_TESTBENCH_FILES:
        raise ValueError(f"Test Bench supports at most {MAX_TESTBENCH_FILES} files per batch.")

    run = db.get_run(run_id)
    if run is None:
        raise ValueError("Run not found")
    artifact_dir = Path(run["artifact_dir"])
    if not (artifact_dir / "model_best.safetensors").exists():
        raise ValueError("Run has no checkpoint (model_best.safetensors) to score.")

    ds = db.get_dataset(run["dataset_id"]) if run.get("dataset_id") else None
    modality = ds["modality"] if ds else "image"
    expected_exts = _expected_extensions_for_modality(modality)

    for fname, _content in files:
        ext = Path(fname).suffix.lower()
        if ext not in expected_exts:
            allowed = ", ".join(sorted(expected_exts))
            raise ValueError(f"Unsupported extension '{ext}' for {modality} Test Bench on '{fname}'. Expected one of: {allowed}")

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        samples: list[dict[str, Any]] = []
        if modality in ("image", "audio", "multimodal"):
            for idx, (fname, data) in enumerate(files):
                safe = Path(fname).name
                p = tdir / f"{idx}_{safe}"
                p.write_bytes(data)
                samples.append({"filename": safe, "file_path": str(p), "snippet": safe})
        elif modality == "text":
            for fname, data in files:
                safe = Path(fname).name
                ext = Path(safe).suffix.lower()
                txt = data.decode("utf-8-sig", errors="replace")
                if ext == ".jsonl":
                    for i, line in enumerate(txt.splitlines()):
                        if line.strip():
                            obj = json.loads(line)
                            s = str(obj.get("text") or obj.get("sentence") or "")
                            samples.append({"filename": f"{safe}#{i}", "text": s, "snippet": s[:100]})
                elif ext in TABLE_EXTENSIONS:
                    delim = "\t" if ext == ".tsv" else ","
                    reader = csv.DictReader(io.StringIO(txt), delimiter=delim)
                    tcol = next((c for c in (reader.fieldnames or []) if c.lower() in {"text", "sentence"}), (reader.fieldnames or ["text"])[0])
                    for i, row in enumerate(reader):
                        s = str(row.get(tcol) or "")
                        samples.append({"filename": f"{safe}#{i}", "text": s, "snippet": s[:100]})
                else:
                    for i, line in enumerate(txt.splitlines()):
                        if line.strip():
                            samples.append({"filename": f"{safe}#{i}", "text": line.strip(), "snippet": line.strip()[:100]})
        else:  # tabular
            fnames_expected = list((ds["preprocess"].get("feature_names") if ds else None) or [])
            for fname, data in files:
                safe = Path(fname).name
                ext = Path(safe).suffix.lower()
                txt = data.decode("utf-8-sig", errors="replace")
                if ext in TABLE_EXTENSIONS:
                    delim = "\t" if ext == ".tsv" else ","
                    reader = csv.DictReader(io.StringIO(txt), delimiter=delim)
                    fcols = fnames_expected or [c for c in (reader.fieldnames or []) if c.lower() not in {"label", "target", "y", "class"}]
                    for i, row in enumerate(reader):
                        vec = [float(row.get(c, 0.0)) for c in fcols]
                        samples.append({"filename": f"{safe}#{i}", "features": vec, "snippet": ", ".join(f"{v:.2f}" for v in vec[:4])})
                else:
                    raw_obj = json.loads(txt)
                    rows_list = raw_obj if isinstance(raw_obj, list) else [raw_obj]
                    for i, obj in enumerate(rows_list):
                        vec = obj["features"] if "features" in obj else [float(obj.get(c, 0.0)) for c in fnames_expected]
                        samples.append({"filename": f"{safe}#{i}", "features": vec, "snippet": ", ".join(f"{v:.2f}" for v in vec[:4])})

        payload_path = tdir / "samples.json"
        payload_path.write_text(json.dumps(samples), encoding="utf-8")
        runner_path = tdir / "_tb_runner.py"
        runner_path.write_text(_TESTBENCH_SUBPROCESS_SCRIPT, encoding="utf-8")

        proc = subprocess.run(
            [sys.executable, str(runner_path), str(artifact_dir), str(payload_path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or "Test Bench execution failed")
        parsed = json.loads(proc.stdout)
        return {
            "run_id": run_id,
            "modality": modality,
            "count": len(parsed["results"]),
            "results": parsed["results"],
            "csv": predictions_to_csv(parsed["results"]),
        }


def run_testbench_quick_sample(
    db: ProjectDatabase,
    run_id: str,
    *,
    text: str | None = None,
    features: list[float] | None = None,
    filename: str = "quick_sample",
    file_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Quick single-sample inference (FR-M12-05)."""
    run = db.get_run(run_id)
    if run is None:
        raise ValueError("Run not found")
    ds = db.get_dataset(run["dataset_id"]) if run.get("dataset_id") else None
    modality = ds["modality"] if ds else "image"

    if modality == "image":
        if not file_bytes:
            raise ValueError("Image sample requires an uploaded image file.")
        return run_testbench_batch(db, run_id, [(filename, file_bytes)])
    if modality == "audio":
        if file_bytes:
            fname = filename if filename.lower().endswith(".wav") else f"{filename}.wav"
            return run_testbench_batch(db, run_id, [(fname, file_bytes)])
        try:
            hz = max(40.0, min(7500.0, float((text or "440").strip())))
        except ValueError:
            hz = 440.0
        sr = int((ds or {}).get("preprocess", {}).get("audio_sample_rate") or 16000)
        nframes = int((ds or {}).get("preprocess", {}).get("max_length") or 16000)
        wbuf = io.BytesIO()
        with wave.open(wbuf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            pcm = bytearray()
            for t in range(nframes):
                pcm.extend(struct.pack("<h", int(12000 * math.sin(2.0 * math.pi * hz * t / sr))))
            wf.writeframes(bytes(pcm))
        return run_testbench_batch(db, run_id, [(f"quick_{int(hz)}hz.wav", wbuf.getvalue())])
    if modality == "text":
        if not text:
            raise ValueError("Text sample requires non-empty text.")
        return run_testbench_batch(db, run_id, [("quick.txt", text.encode("utf-8"))])
    if features is None:
        raise ValueError("Tabular sample requires a numeric feature vector.")
    return run_testbench_batch(db, run_id, [("quick.json", json.dumps({"features": features}).encode("utf-8"))])


def predictions_to_csv(results: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["filename", "predicted_class", "predicted_label", "predicted_value", "confidence", "latency_ms", "snippet"])
    for r in results:
        writer.writerow([
            r.get("filename", ""),
            r.get("predicted_class", ""),
            r.get("predicted_label", ""),
            r.get("predicted_value", ""),
            r.get("confidence", ""),
            r.get("latency_ms", ""),
            r.get("snippet", ""),
        ])
    return buf.getvalue()
