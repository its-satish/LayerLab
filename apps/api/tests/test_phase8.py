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
from PIL import Image


def _make_client(tmp_path: Path) -> TestClient:
    db = ProjectDatabase(tmp_path / "layerlab_p8.db")
    api_main.db = db
    api_main.run_manager.db = db
    return TestClient(api_main.app)


def _wait_for_run(client: TestClient, run_id: str, timeout_s: float = 90.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = client.get(f"/api/runs/{run_id}").json()
        if r["status"] in ("completed", "failed", "cancelled"):
            return r
        time.sleep(0.25)
    raise TimeoutError(f"Run {run_id} did not complete within {timeout_s}s")


def _sample_png(size: int = 64) -> bytes:
    im = Image.new("RGB", (size, size), (25, 45, 75))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _sample_wav(hz: float = 660.0, nframes: int = 16000, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        pcm = bytearray()
        for t in range(nframes):
            pcm.extend(struct.pack("<h", int(12000 * math.sin(2.0 * math.pi * hz * t / sr))))
        wf.writeframes(bytes(pcm))
    return buf.getvalue()


def test_p8_object_detection_end_to_end(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # 1. Bundled sample YOLO detection dataset
    ds = client.post("/api/datasets/sample", json={"kind": "det_boxes"}).json()
    assert ds["task"] == "object_detection"
    assert ds["modality"] == "image"
    assert ds["profile"]["classes"]["names"] == ["square", "circle", "triangle"]

    # 2. Create project, bind detection dataset, & verify baseline recommendation
    proj = client.post("/api/projects", json={"name": "P8 Detector", "template_id": "detection_head_cnn"}).json()
    pid = proj["id"]
    ll_doc = client.get(f"/api/projects/{pid}/export").json()
    assert ll_doc["schema_version"] == 1
    bind = client.post(f"/api/projects/{pid}/bind-dataset", json={"dataset_id": ds["id"], "allow_cross_task": True}).json()
    assert bind["l1_valid"] is True, bind["l1_errors"]
    proj = bind["project"]
    assert proj["task_card"]["required_head"] == "head_detection_box"
    assert proj["task_card"]["losses"] == ["ciou_plus_ce"]

    base_res = client.get(f"/api/projects/{pid}/baselines").json()
    tids = [c["template_id"] for c in base_res]
    assert "detection_head_cnn" in tids

    # 3. L1-L5 Validation
    ladder = client.post(
        "/api/validate/ladder",
        json={
            "project_id": pid,
            "version_id": proj["current_version_id"],
            "graph": proj["graph"],
            "task_card": proj["task_card"],
            "dataset_draft": proj["dataset_draft"],
            "max_tier": "L5",
        },
    ).json()
    assert ladder["passed"] is True, ladder
    assert ladder["l3"]["predicted_params"] == ladder["l3"]["actual_params"]

    # 4. Real PyTorch CIoU + CE training & detection evaluation metrics (mAP@0.5 & mAP@0.5:0.95)
    run = client.post(
        "/api/runs",
        json={"project_id": pid, "config": {"epochs": 2, "batch_size": 6, "device": "cpu", "lr": 0.003}},
    ).json()
    done = _wait_for_run(client, run["id"])
    assert done["status"] == "completed", done
    rep = done["eval_report"]
    assert rep["task_type"] == "object_detection"
    assert "map_50" in rep and "map_50_95" in rep and "mean_iou" in rep
    assert len(rep["per_class"]) == 3
    assert done["summary"]["headline_name"] == "map_50"

    # 5. Held-out Test evaluation
    test_eval = client.post(f"/api/runs/{run['id']}/evaluate-test").json()
    assert test_eval["report"]["task_type"] == "object_detection"
    assert "map_50_95" in test_eval["report"]

    # 6. Test Bench batch inference returns decoded box coordinates
    tb = client.post(
        f"/api/testbench/{run['id']}/predict",
        files={"files": ("probe.png", _sample_png(64), "image/png")},
    )
    assert tb.status_code == 200, tb.text
    tb_body = tb.json()
    assert tb_body["count"] == 1
    assert "box=(" in tb_body["results"][0]["snippet"]
    assert tb_body["results"][0]["predicted_label"] in {"square", "circle", "triangle"}

    # 7. Export Bundle & ONNX
    exp = client.post(f"/api/projects/{pid}/export-bundle")
    assert exp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exp.content)) as zf:
        assert "export/model.py" in zf.namelist()
        assert "export/preprocess.py" in zf.namelist()
        assert "export/onnx/model.onnx" in zf.namelist()


def test_p8_semantic_segmentation_end_to_end(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    ds = client.post("/api/datasets/sample", json={"kind": "seg_masks"}).json()
    assert ds["task"] == "semantic_segmentation"
    assert ds["profile"]["classes"]["num"] == 3

    proj = client.post("/api/projects", json={"name": "P8 Seg", "template_id": "seg_conv_transpose"}).json()
    pid = proj["id"]
    bind = client.post(f"/api/projects/{pid}/bind-dataset", json={"dataset_id": ds["id"], "allow_cross_task": True}).json()
    assert bind["l1_valid"] is True, bind["l1_errors"]
    proj = bind["project"]
    assert proj["task_card"]["required_head"] == "head_segmentation_mask"
    assert proj["task_card"]["losses"] == ["ce_plus_dice"]

    base_res = client.get(f"/api/projects/{pid}/baselines").json()
    assert base_res[0]["template_id"] == "seg_conv_transpose"

    ladder = client.post(
        "/api/validate/ladder",
        json={
            "project_id": pid,
            "version_id": proj["current_version_id"],
            "graph": proj["graph"],
            "task_card": proj["task_card"],
            "dataset_draft": proj["dataset_draft"],
            "max_tier": "L5",
        },
    ).json()
    assert ladder["passed"] is True, ladder

    run = client.post(
        "/api/runs",
        json={"project_id": pid, "config": {"epochs": 2, "batch_size": 6, "device": "cpu", "lr": 0.003}},
    ).json()
    done = _wait_for_run(client, run["id"])
    assert done["status"] == "completed", done
    rep = done["eval_report"]
    assert rep["task_type"] == "semantic_segmentation"
    assert "miou" in rep and "dice" in rep and rep["miou"] >= 0.0
    assert done["summary"]["headline_name"] == "miou"

    tb = client.post(
        f"/api/testbench/{run['id']}/predict",
        files={"files": ("probe.png", _sample_png(48), "image/png")},
    )
    assert tb.status_code == 200, tb.text
    assert "fg=" in tb.json()["results"][0]["snippet"]


def test_p8_audio_classification_end_to_end(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    ds = client.post("/api/datasets/sample", json={"kind": "audio_waves"}).json()
    assert ds["task"] == "audio_classification"
    assert ds["modality"] == "audio"
    assert ds["preprocess"]["audio_sample_rate"] == 16000
    assert ds["preprocess"]["n_mels"] == 64

    proj = client.post("/api/projects", json={"name": "P8 Audio Mel", "template_id": "audio_mel_cnn"}).json()
    pid = proj["id"]
    bind = client.post(f"/api/projects/{pid}/bind-dataset", json={"dataset_id": ds["id"], "allow_cross_task": True}).json()
    assert bind["l1_valid"] is True, bind["l1_errors"]
    proj = bind["project"]

    base_res = client.get(f"/api/projects/{pid}/baselines").json()
    assert base_res[0]["template_id"] == "audio_mel_cnn"

    ladder = client.post(
        "/api/validate/ladder",
        json={
            "project_id": pid,
            "version_id": proj["current_version_id"],
            "graph": proj["graph"],
            "task_card": proj["task_card"],
            "dataset_draft": proj["dataset_draft"],
            "max_tier": "L5",
        },
    ).json()
    assert ladder["passed"] is True, ladder
    assert ladder["l3"]["predicted_params"] == ladder["l3"]["actual_params"]

    run = client.post(
        "/api/runs",
        json={"project_id": pid, "config": {"epochs": 2, "batch_size": 5, "device": "cpu", "lr": 0.005}},
    ).json()
    done = _wait_for_run(client, run["id"])
    assert done["status"] == "completed", done
    rep = done["eval_report"]
    assert rep["task_type"] == "classification"
    assert "accuracy" in rep and "macro_f1" in rep

    # Test Bench quick synthetic tone + WAV batch upload
    q_tb = client.post(f"/api/testbench/{run['id']}/quick", json={"text": "660"})
    assert q_tb.status_code == 200, q_tb.text
    assert q_tb.json()["results"][0]["predicted_label"] in {"high_chirp", "low_hum", "mid_tone"}

    b_tb = client.post(
        f"/api/testbench/{run['id']}/predict",
        files={"files": ("tone.wav", _sample_wav(220.0), "audio/wav")},
    )
    assert b_tb.status_code == 200, b_tb.text
    assert b_tb.json()["count"] == 1

    # Export bundle verifies preprocess.py embeds audio_sample_rate & spectrogram params
    exp = client.post(f"/api/projects/{pid}/export-bundle")
    assert exp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(exp.content)) as zf:
        prep_py = zf.read("export/preprocess.py").decode("utf-8")
        assert "audio_sample_rate: int = 16000" in prep_py
        assert "n_mels: int = 64" in prep_py
