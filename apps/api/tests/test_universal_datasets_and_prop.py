"""Tests for universal dataset patterns, user splits, perceptual/group dedup, preview, multi-task train, and Fwd/Bwd probe."""

from __future__ import annotations

import io
import math
import struct
import time
import wave
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from layerlab_api import main as api_main
from layerlab_api.db import ProjectDatabase
from PIL import Image, ImageDraw


def _isolated_client(tmp_path: Path) -> TestClient:
    db = ProjectDatabase(tmp_path / "layerlab_test.db")
    api_main.db = db
    api_main.run_manager.db = db
    return TestClient(api_main.app)


def _png_bytes(color: tuple[int, int, int], size: int = 32, dot: tuple[int, int, int] | None = None) -> bytes:
    img = Image.new("RGB", (size, size), color)
    if dot:
        draw = ImageDraw.Draw(img)
        draw.rectangle([6, 6, size - 6, size - 6], fill=dot)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _mask_bytes(size: int = 32, fg_val: int = 1) -> bytes:
    m = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(m)
    draw.rectangle([6, 6, size - 6, size - 6], fill=fg_val)
    buf = io.BytesIO()
    m.save(buf, format="PNG")
    return buf.getvalue()


def _wav_bytes(freq: float = 440.0, nframes: int = 2000, sr: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(nframes):
            val = int(12000 * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def test_universal_yolo_and_segmentation_patterns_with_preview_and_train(tmp_path: Path) -> None:
    client = _isolated_client(tmp_path)

    # 1. Paired Images + Masks ZIP -> semantic_segmentation
    seg_zip = io.BytesIO()
    with zipfile.ZipFile(seg_zip, "w") as zf:
        for i in range(10):
            zf.writestr(f"images/img_{i}.png", _png_bytes((20 + i * 10, 40, 80), 32, dot=(220, 80, 60)))
            zf.writestr(f"masks/img_{i}.png", _mask_bytes(32, fg_val=1 if i % 2 == 0 else 2))
    r_seg = client.post(
        "/api/datasets/upload",
        data={"name": "Seg Pair", "target_image_size": "32", "split_ratios": "[70, 20, 10]"},
        files={"files": ("seg.zip", seg_zip.getvalue(), "application/zip")},
    )
    assert r_seg.status_code == 200, r_seg.text
    seg_ds = r_seg.json()
    assert seg_ds["task"] == "semantic_segmentation"
    assert "Masks" in seg_ds["profile"]["detected_pattern"]

    # Preview + thumbnail overlay
    r_prev = client.get(f"/api/datasets/{seg_ds['id']}/preview?split=all&limit=5")
    assert r_prev.status_code == 200
    prev_body = r_prev.json()
    assert prev_body["total_matching"] == 10
    assert prev_body["items"][0]["has_mask"] is True
    media_r = client.get(prev_body["items"][0]["media_url"])
    assert media_r.status_code == 200 and media_r.headers["content-type"] == "image/jpeg"

    # Bind to seg_conv_transpose project & smoke train 1 epoch
    proj = client.post("/api/projects", json={"name": "Seg Test", "template_id": "seg_conv_transpose"}).json()
    b_res = client.post(f"/api/projects/{proj['id']}/bind-dataset", json={"dataset_id": seg_ds["id"], "allow_cross_task": True})
    assert b_res.status_code == 200 and b_res.json()["l1_valid"] is True

    run = client.post(
        "/api/runs",
        json={"project_id": proj["id"], "config": {"epochs": 1, "batch_size": 2, "device": "cpu", "lr": 0.002}},
    )
    assert run.status_code == 200, run.text

    # 2. YOLO TXT ZIP -> object_detection
    det_zip = io.BytesIO()
    with zipfile.ZipFile(det_zip, "w") as zf:
        zf.writestr("classes.txt", "lesion\nexudate\n")
        for i in range(8):
            zf.writestr(f"images/det_{i}.png", _png_bytes((15, 25, 45), 64, dot=(250, 200, 40)))
            zf.writestr(f"labels/det_{i}.txt", f"{i % 2} 0.5 0.5 0.4 0.4\n")
    r_det = client.post(
        "/api/datasets/upload",
        data={"name": "YOLO Det", "target_image_size": "64"},
        files={"files": ("det.zip", det_zip.getvalue(), "application/zip")},
    )
    assert r_det.status_code == 200, r_det.text
    det_ds = r_det.json()
    assert det_ds["task"] == "object_detection"
    assert det_ds["profile"]["classes"]["names"] == ["lesion", "exudate"]


def test_user_splits_phash_group_lock_and_timeseries_audio_multimodal(tmp_path: Path) -> None:
    client = _isolated_client(tmp_path)

    # 1. Near-duplicate / perceptual pHash + group_lock + 80/20/0 custom split ratios
    img_a = _png_bytes((20, 40, 80), 48, dot=(240, 200, 50))
    # Distinct spatial pattern for class B (striped pattern) so perceptual hash differs cleanly
    im_b_pil = Image.new("RGB", (48, 48), (240, 220, 200))
    d_b = ImageDraw.Draw(im_b_pil)
    d_b.rectangle([0, 0, 24, 48], fill=(15, 30, 60))
    b_buf = io.BytesIO()
    im_b_pil.save(b_buf, format="PNG")
    img_b = b_buf.getvalue()
    dup_zip = io.BytesIO()
    with zipfile.ZipFile(dup_zip, "w") as zf:
        for i in range(6):
            zf.writestr(f"train/healthy/h_{i}.png", img_a)
        for i in range(6):
            zf.writestr(f"val/sick/s_{i}.png", img_b)
    r_up = client.post(
        "/api/datasets/upload",
        data={
            "name": "Leak Test",
            "split_strategy": "random",
            "split_ratios": "[80, 10, 10]",
            "target_image_size": "48",
        },
        files={"files": ("leak.zip", dup_zip.getvalue(), "application/zip")},
    )
    assert r_up.status_code == 200, r_up.text
    ds = r_up.json()
    assert ds["profile"]["quality"]["leakage"] >= 1

    # Group-lock resolves leakage without deleting rows
    r_gl = client.post(
        f"/api/datasets/{ds['id']}/profile",
        json={"dedupe": True, "dedupe_mode": "group_lock", "split_ratios": [80, 20, 0]},
    )
    assert r_gl.status_code == 200, r_gl.text
    ds_gl = r_gl.json()
    assert ds_gl["profile"]["quality"]["leakage"] == 0
    assert ds_gl["profile"]["counts"]["total"] == 12
    assert ds_gl["profile"]["counts"]["test"] == 0

    # Exact + phash dedupe drops duplicates cleanly
    r_dd = client.post(
        f"/api/datasets/{ds['id']}/profile",
        json={"dedupe": True, "dedupe_mode": "both", "phash_threshold": 4},
    )
    assert r_dd.status_code == 200
    assert r_dd.json()["profile"]["counts"]["total"] == 2

    # 2. Time-series CSV auto-detection
    ts_dir = tmp_path / "ts_data"
    ts_dir.mkdir()
    ts_lines = ["timestamp,sensor_a,sensor_b,label"]
    for t in range(80):
        ts_lines.append(f"2026-01-01T00:{t:02d}:00,{math.sin(t * 0.2):.4f},{math.cos(t * 0.2):.4f},{t % 2}")
    (ts_dir / "series.csv").write_text("\n".join(ts_lines), encoding="utf-8")
    r_ts = client.post(
        "/api/datasets/local",
        json={"path": str(ts_dir), "name": "Sensor TS", "window_size": 12, "window_stride": 4},
    )
    assert r_ts.status_code == 200, r_ts.text
    ts_ds = r_ts.json()
    assert ts_ds["task"] == "time_series_classification"
    assert ts_ds["profile"]["input"]["layout"] == "BTD"
    assert ts_ds["profile"]["input"]["shape"] == ["B", 12, 2]

    # 3. Audio WAV auto-detection
    aud_dir = tmp_path / "audio_data"
    for cls_name, hz in [("beep", 440.0), ("boop", 880.0)]:
        (aud_dir / cls_name).mkdir(parents=True)
        for i in range(3):
            (aud_dir / cls_name / f"{cls_name}_{i}.wav").write_bytes(_wav_bytes(hz + i * 20))
    r_aud = client.post("/api/datasets/local", json={"path": str(aud_dir), "name": "Audio Clips"})
    assert r_aud.status_code == 200, r_aud.text
    assert r_aud.json()["modality"] == "audio"
    assert r_aud.json()["profile"]["input"]["layout"] == "BCL"

    # 4. Multimodal manifest (image + tabular + text)
    mm_dir = tmp_path / "mm_data"
    (mm_dir / "imgs").mkdir(parents=True)
    mm_rows = ["filename,age,bmi,notes,label"]
    for i in range(6):
        fn = f"p_{i}.png"
        (mm_dir / "imgs" / fn).write_bytes(_png_bytes((40, 90, 140), 32))
        mm_rows.append(f"{fn},{45 + i},{22.5 + i},patient note {i},{i % 2}")
    (mm_dir / "manifest.csv").write_text("\n".join(mm_rows), encoding="utf-8")
    r_mm = client.post("/api/datasets/local", json={"path": str(mm_dir), "name": "Clinical Multimodal"})
    assert r_mm.status_code == 200, r_mm.text
    assert r_mm.json()["modality"] == "multimodal"
    assert r_mm.json()["task"] == "multimodal_classification"


def test_forward_backward_propagation_probe_and_gradcam(tmp_path: Path) -> None:
    client = _isolated_client(tmp_path)
    proj = client.post("/api/projects", json={"name": "Probe Vision", "template_id": "vgg_lite"}).json()
    ds = client.post("/api/datasets/sample", json={"kind": "vision_shapes"}).json()
    bound = client.post(f"/api/projects/{proj['id']}/bind-dataset", json={"dataset_id": ds["id"], "allow_cross_task": True}).json()
    bound_proj = bound["project"]

    r_probe = client.post(
        "/api/probe/propagation",
        json={
            "graph": bound_proj["graph"],
            "task_card": bound_proj["task_card"],
            "project_id": bound_proj["id"],
            "dataset_id": ds["id"],
            "split": "val",
            "sample_index": 0,
            "batch_size": 2,
        },
    )
    assert r_probe.status_code == 200, r_probe.text
    rep = r_probe.json()
    assert rep["used_real_sample"] is True
    assert isinstance(rep["loss_value"], float) and math.isfinite(rep["loss_value"])
    assert len(rep["nodes"]) == len(bound_proj["graph"]["nodes"])
    assert rep["saliency_overlay_b64"].startswith("data:image/png;base64,")
    assert rep["gradcam_overlay_b64"].startswith("data:image/png;base64,")
    assert any(n["backward"]["param_grad_norm"] is not None for n in rep["nodes"])
    assert any(n["feature_grid_b64"] is not None for n in rep["nodes"])


def test_stage_structuring_and_live_training_propagation(tmp_path: Path) -> None:
    """Large flat models auto-wrap into stage frames, and training emits live prop snapshots."""
    client = _isolated_client(tmp_path)
    # 1. Build a 50-node wide linear chain spanning >11,000px and structure it via /api/graph/auto-layout
    nodes = [
        {
            "id": "in_1",
            "label": "RGB Input",
            "catalog_id": "input_image",
            "catalog_version": "1.0.0",
            "arch_params": {"channels": 3, "height": 32, "width": 32},
            "train_attrs": {},
            "derived_params": [],
            "locked_by": None,
            "frozen": False,
            "pinned_shape": None,
            "provenance": {"module_path": "stem"},
            "position": {"x": 40.0, "y": 180.0},
            "notes": "",
        }
    ]
    edges = []
    prev = "in_1"
    for s_idx in range(4):
        for b_idx in range(12):
            nid = f"n_s{s_idx}_b{b_idx}"
            nodes.append(
                {
                    "id": nid,
                    "label": f"stages.{s_idx}.blocks.{b_idx}.conv",
                    "catalog_id": "conv2d",
                    "catalog_version": "1.0.0",
                    "arch_params": {"out_channels": 16, "kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]},
                    "train_attrs": {},
                    "derived_params": [],
                    "locked_by": None,
                    "frozen": False,
                    "pinned_shape": None,
                    "provenance": {"module_path": f"stages.{s_idx}.blocks.{b_idx}.conv"},
                    "position": {"x": 260.0 + len(nodes) * 220.0, "y": 180.0},
                    "notes": "",
                }
            )
            edges.append({"id": f"e_{len(edges)+1}", "from_node": prev, "from_port": "out", "to_node": nid, "to_port": "in"})
            prev = nid

    res = client.post("/api/graph/auto-layout?collapse_large=true&max_cols=6", json={"nodes": nodes, "edges": edges, "frames": []})
    assert res.status_code == 200, res.text
    laid = res.json()
    assert len(laid["nodes"]) == len(nodes)
    assert len(laid["frames"]) >= 4
    assert any(f.get("collapsed") is True for f in laid["frames"])
    max_x = max(n["position"]["x"] for n in laid["nodes"])
    assert max_x <= 1800.0

    # 1b. Canonical imported ResNet-18 graph re-structures into multiple foldable Stage frames (never swallowed by Stem)
    from layerlab_api.importer import _build_resnet_cig, structure_and_layout_graph

    r18_graph, _, _ = _build_resnet_cig("resnet18", num_classes=10, input_size=48)
    r18_laid = structure_and_layout_graph(r18_graph, max_cols=6, collapse_large=True)
    titles = [f["title"] for f in r18_laid["frames"]]
    assert any(t.startswith("Stage 1") for t in titles) and any(t.startswith("Stage 4") for t in titles), titles
    assert sum(1 for f in r18_laid["frames"] if f.get("collapsed")) >= 4
    stem = next(f for f in r18_laid["frames"] if f["title"] == "Stem / Input")
    assert len(stem["node_ids"]) <= 6

    # 2. Run a tiny 2-epoch training job and verify live propagation snapshot endpoint + weight deltas
    ds = client.post("/api/datasets/sample", json={"kind": "vision_shapes"}).json()
    proj = client.post("/api/projects", json={"name": "LivePropTest", "template_id": "resnet_block"}).json()
    bound = client.post(f"/api/projects/{proj['id']}/bind-dataset", json={"dataset_id": ds["id"], "allow_cross_task": True}).json()["project"]

    run_res = client.post(
        "/api/runs",
        json={
            "project_id": bound["id"],
            "config": {"device": "cpu", "epochs": 2, "batch_size": 16, "lr": 0.005},
        },
    )
    assert run_res.status_code == 200, run_res.text
    run = run_res.json()
    for _ in range(90):
        cur = client.get(f"/api/runs/{run['id']}").json()
        if cur["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.5)
    assert cur["status"] == "completed", cur

    prop_res = client.get(f"/api/runs/{run['id']}/propagation")
    assert prop_res.status_code == 200, prop_res.text
    prep = prop_res.json()
    assert prep["live_training"] is True
    assert prep["epoch"] == 2
    assert len(prep["nodes"]) >= 4
    assert any(n.get("weight_delta") is not None and n["weight_delta"] > 0 for n in prep["nodes"])
    assert any(n["backward"]["param_grad_norm"] is not None for n in prep["nodes"])
