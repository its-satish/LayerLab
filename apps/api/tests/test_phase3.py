from __future__ import annotations

import io
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from layerlab_api import main as api_main
from layerlab_api.datasets import generate_mixed_format_image_files
from layerlab_api.db import ProjectDatabase


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = ProjectDatabase(db_path=tmp_path / "layerlab_p3.db")
    monkeypatch.setattr(api_main, "db", test_db)
    api_main.run_manager.db = test_db
    return TestClient(api_main.app)


def _wait_for_run(client: TestClient, run_id: str, timeout_s: float = 45.0) -> dict:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        res = client.get(f"/api/runs/{run_id}")
        assert res.status_code == 200
        run = res.json()
        if run["status"] in {"completed", "failed", "cancelled"}:
            return run
        time.sleep(0.2)
    raise TimeoutError(f"Run {run_id} did not finish within {timeout_s}s")


def test_l6_smoke_training_validation(isolated_client: TestClient) -> None:
    projects = isolated_client.get("/api/projects").json()
    proj = isolated_client.get(f"/api/projects/{projects[0]['id']}").json()
    res = isolated_client.post(
        "/api/validate/ladder",
        json={
            "project_id": proj["id"],
            "version_id": proj["current_version_id"],
            "graph": proj["graph"],
            "task_card": proj["task_card"],
            "dataset_draft": proj["dataset_draft"],
            "max_tier": "L6",
            "smoke_steps": 2,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["passed"] is True
    assert body["highest_passed_tier"] == "L6"
    assert len(body["l6"]["steps"]) == 2
    assert all(isinstance(s["loss"], float) for s in body["l6"]["steps"])


def test_archive_bomb_and_traversal_rejected(isolated_client: TestClient) -> None:
    # 1. Path traversal inside ZIP
    buf_trav = io.BytesIO()
    with zipfile.ZipFile(buf_trav, "w") as zf:
        zf.writestr("../../evil.png", b"notanimage")
    r1 = isolated_client.post(
        "/api/datasets/upload",
        data={"name": "Traversal Test"},
        files={"files": ("bad.zip", buf_trav.getvalue(), "application/zip")},
    )
    assert r1.status_code == 400
    assert "traversal" in r1.json()["detail"].lower()

    # 2. Decompression bomb ratio check (>50x on >1MB file)
    buf_bomb = io.BytesIO()
    with zipfile.ZipFile(buf_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("class_a/zeros.txt", b"0" * (2 * 1024 * 1024))
    r2 = isolated_client.post(
        "/api/datasets/upload",
        data={"name": "Bomb Test"},
        files={"files": ("bomb.zip", buf_bomb.getvalue(), "application/zip")},
    )
    assert r2.status_code == 400
    assert "bomb" in r2.json()["detail"].lower()


def test_leakage_detection_and_dedupe(isolated_client: TestClient) -> None:
    # Build a ZIP with identical image files across samples to guarantee cross-split leakage
    img_files = generate_mixed_format_image_files(count_per_class=2, size=32)[:2]
    dup_bytes = img_files[0][1]
    other_bytes = img_files[1][1]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(6):
            zf.writestr(f"circle/dup_{i}.png", dup_bytes)
        for i in range(6):
            zf.writestr(f"circle/uniq_{i}.png", other_bytes + bytes([i]))
        for i in range(6):
            zf.writestr(f"square/sq_{i}.jpg", other_bytes + bytes([i + 20]))

    res = isolated_client.post(
        "/api/datasets/upload",
        data={"name": "Leakage Set", "target_image_size": "32"},
        files={"files": ("leak.zip", buf.getvalue(), "application/zip")},
    )
    assert res.status_code == 200
    ds = res.json()
    assert ds["profile"]["quality"]["leakage"] >= 1
    assert ds["profile"]["status"] == "blocked_leakage"

    fixed = isolated_client.post(
        f"/api/datasets/{ds['id']}/profile",
        json={"dedupe": True, "target_image_size": 32},
    )
    assert fixed.status_code == 200
    assert fixed.json()["profile"]["quality"]["leakage"] == 0


def test_local_folder_and_csv_stem_ingestion(isolated_client: TestClient, tmp_path: Path) -> None:
    """Verify local folder ingestion without copying plus CSV id_code/diagnosis stem matching."""
    local_dir = tmp_path / "ddr_local"
    imgs_dir = local_dir / "images"
    imgs_dir.mkdir(parents=True)
    mixed = generate_mixed_format_image_files(count_per_class=2, size=32)[:6]
    csv_rows = ["id_code,diagnosis"]
    for idx, (_rel, content) in enumerate(mixed):
        stem = f"sample_{idx}"
        (imgs_dir / f"{stem}.png").write_bytes(content)
        csv_rows.append(f"{stem},{idx % 3}")
    (local_dir / "labels.csv").write_text("\n".join(csv_rows), encoding="utf-8")

    r_loc = isolated_client.post(
        "/api/datasets/local",
        json={"path": str(local_dir), "name": "DDR Local", "target_image_size": 224},
    )
    assert r_loc.status_code == 200, r_loc.text
    ds_loc = r_loc.json()
    assert ds_loc["storage_path"] == str(local_dir.resolve())
    assert ds_loc["profile"]["classes"]["num"] == 3
    assert ds_loc["profile"]["input"]["shape"] == ["B", 3, 224, 224]

    reprof = isolated_client.post(
        f"/api/datasets/{ds_loc['id']}/profile",
        json={"target_image_size": 224},
    )
    assert reprof.status_code == 200


def test_t1_end_to_end_vision_loop_and_t10_t12_t13(isolated_client: TestClient, tmp_path: Path) -> None:
    """PRD T1 (mixed image upload -> baseline -> train -> test 10 files -> export + run) plus T10, T12, T13."""
    mixed = generate_mixed_format_image_files(count_per_class=16, size=48)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for rel, content in mixed:
            zf.writestr(rel, content)

    up = isolated_client.post(
        "/api/datasets/upload",
        data={"name": "Mixed Vision T1", "target_image_size": "48"},
        files={"files": ("t1_mixed.zip", buf.getvalue(), "application/zip")},
    )
    assert up.status_code == 200
    ds = up.json()
    assert ds["modality"] == "image"
    assert ds["profile"]["classes"]["num"] == 4

    # Create project & bind dataset
    proj = isolated_client.post("/api/projects", json={"name": "T1 Vision Project", "template_id": "vgg_lite"}).json()
    bound = isolated_client.post(
        f"/api/projects/{proj['id']}/bind-dataset",
        json={"dataset_id": ds["id"], "allow_cross_task": True},
    ).json()
    assert bound["blocked_requires_fork"] is False

    # Accept ranked baseline
    baselines = isolated_client.get(f"/api/projects/{proj['id']}/baselines").json()
    assert len(baselines) >= 2
    chosen = next(b for b in baselines if b["template_id"] == "vgg_lite")
    snap = isolated_client.post(
        f"/api/projects/{proj['id']}/versions",
        json={"note": "Accept vgg_lite baseline", "graph": chosen["graph"], "dataset_draft": chosen["dataset_draft"]},
    )
    assert snap.status_code == 200

    # VRAM estimate
    vram = isolated_client.post(
        "/api/runs/vram-estimate",
        json={"graph": chosen["graph"], "task_card": snap.json()["task_card"], "batch_size": 16, "amp": False},
    ).json()
    assert vram["estimated_vram_mb"] > 0

    # Train 2 epochs with determinism (Run 1)
    r1 = isolated_client.post(
        "/api/runs",
        json={"project_id": proj["id"], "config": {"epochs": 2, "batch_size": 16, "lr": 0.005, "seed": 42, "determinism": True}},
    )
    assert r1.status_code == 200
    run1 = _wait_for_run(isolated_client, r1.json()["id"])
    assert run1["status"] == "completed"
    assert run1["eval_report"]["task_type"] == "classification"
    assert "ece" in run1["eval_report"]
    assert run1["eval_report"]["bootstrap_ci"]["resamples"] == 1000

    # T10: CPU determinism repeat within 1e-6
    r2 = isolated_client.post(
        "/api/runs",
        json={"project_id": proj["id"], "config": {"epochs": 2, "batch_size": 16, "lr": 0.005, "seed": 42, "determinism": True}},
    )
    run2 = _wait_for_run(isolated_client, r2.json()["id"])
    assert run2["status"] == "completed"
    assert abs(run1["metrics_history"][-1]["loss"] - run2["metrics_history"][-1]["loss"]) < 1e-6

    # T1: Test Bench on 10 mixed-format files + CSV + correction
    tb_files = [("files", (f"sample_{i}{Path(rel).suffix}", data, "application/octet-stream")) for i, (rel, data) in enumerate(mixed[:10])]
    tb = isolated_client.post(f"/api/testbench/{run1['id']}/predict", files=tb_files)
    assert tb.status_code == 200
    tb_body = tb.json()
    assert tb_body["count"] == 10
    assert len(tb_body["csv"].splitlines()) == 11

    corr = isolated_client.post(
        f"/api/testbench/{run1['id']}/corrections",
        json={"filename": tb_body["results"][0]["filename"], "predicted_label": tb_body["results"][0]["predicted_label"], "corrected_label": "circle", "confidence": 0.9, "notes": "verified"},
    )
    assert corr.status_code == 200

    # T1: Reject wrong extension
    bad_tb = isolated_client.post(
        f"/api/testbench/{run1['id']}/predict",
        files=[("files", ("wrong.csv", b"a,b\n1,2\n", "text/csv"))],
    )
    assert bad_tb.status_code == 400

    # T13: Held-out test evaluation warning after 3rd use
    for attempt in range(1, 5):
        ev_res = isolated_client.post(f"/api/runs/{run1['id']}/evaluate-test")
        assert ev_res.status_code == 200
        ev_body = ev_res.json()
        assert ev_body["test_eval_count"] == attempt
        assert ev_body["holdout_locked"] is True
        if attempt <= 3:
            assert ev_body["holdout_warning"] is None
        else:
            assert ev_body["holdout_warning"] is not None

    # T12: Trigger simulated OOM & confirm automatic batch-halving recovery succeeds
    r_oom = isolated_client.post(
        "/api/runs",
        json={"project_id": proj["id"], "config": {"epochs": 1, "batch_size": 16, "lr": 0.005, "seed": 42, "simulate_oom": True}},
    )
    run_oom = _wait_for_run(isolated_client, r_oom.json()["id"])
    assert run_oom["status"] == "completed"
    assert len(run_oom["summary"]["oom_recoveries"]) == 1
    assert run_oom["summary"]["final_batch_size"] == 8
    assert run_oom["summary"]["final_grad_accum"] == 2

    # Export bundle includes safetensors weights & eval report, and runs train.py cleanly
    exp = isolated_client.post(f"/api/projects/{proj['id']}/export-bundle?run_id={run1['id']}")
    assert exp.status_code == 200
    bundle_dir = tmp_path / "t1_bundle"
    with zipfile.ZipFile(io.BytesIO(exp.content)) as zf:
        names = set(zf.namelist())
        assert "export/weights/model.safetensors" in names
        assert "export/report/evaluation_report.json" in names
        zf.extractall(bundle_dir)
    proc = subprocess.run([sys.executable, "train.py"], cwd=bundle_dir / "export", capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # T3 Swap cascade check: attempt cross-task swap to text dataset without fork -> blocked
    ds_text = isolated_client.post("/api/datasets/sample", json={"kind": "text_topics"}).json()
    blocked_swap = isolated_client.post(
        f"/api/projects/{proj['id']}/bind-dataset",
        json={"dataset_id": ds_text["id"], "allow_cross_task": False},
    ).json()
    assert blocked_swap["blocked_requires_fork"] is True


def test_text_and_tabular_regression_end_to_end(isolated_client: TestClient) -> None:
    # Text end-to-end
    ds_txt = isolated_client.post("/api/datasets/sample", json={"kind": "text_topics"}).json()
    proj_txt = isolated_client.post("/api/projects", json={"name": "Text P3", "template_id": "bilstm_text"}).json()
    isolated_client.post(f"/api/projects/{proj_txt['id']}/bind-dataset", json={"dataset_id": ds_txt["id"], "allow_cross_task": True})
    base_txt = isolated_client.get(f"/api/projects/{proj_txt['id']}/baselines").json()[0]
    isolated_client.post(
        f"/api/projects/{proj_txt['id']}/versions",
        json={"note": "Baseline", "graph": base_txt["graph"], "dataset_draft": base_txt["dataset_draft"]},
    )
    r_txt = isolated_client.post("/api/runs", json={"project_id": proj_txt["id"], "config": {"epochs": 2, "batch_size": 16, "lr": 0.004}})
    run_txt = _wait_for_run(isolated_client, r_txt.json()["id"])
    assert run_txt["status"] == "completed"
    quick_txt = isolated_client.post(
        f"/api/testbench/{run_txt['id']}/quick",
        json={"text": "convolutional kernels extract spatial edges"},
    )
    assert quick_txt.status_code == 200
    assert quick_txt.json()["count"] == 1

    # Tabular regression end-to-end
    ds_tab = isolated_client.post("/api/datasets/sample", json={"kind": "tabular_reg_synth"}).json()
    proj_tab = isolated_client.post("/api/projects", json={"name": "Reg P3", "template_id": "tabular_regressor"}).json()
    isolated_client.post(f"/api/projects/{proj_tab['id']}/bind-dataset", json={"dataset_id": ds_tab["id"], "allow_cross_task": True})
    base_tab = isolated_client.get(f"/api/projects/{proj_tab['id']}/baselines").json()[0]
    isolated_client.post(
        f"/api/projects/{proj_tab['id']}/versions",
        json={"note": "Baseline", "graph": base_tab["graph"], "dataset_draft": base_tab["dataset_draft"]},
    )
    r_tab = isolated_client.post("/api/runs", json={"project_id": proj_tab["id"], "config": {"epochs": 2, "batch_size": 16, "lr": 0.01}})
    run_tab = _wait_for_run(isolated_client, r_tab.json()["id"])
    assert run_tab["status"] == "completed"
    assert run_tab["eval_report"]["task_type"] == "regression"
    assert "rmse" in run_tab["eval_report"]
    quick_tab = isolated_client.post(
        f"/api/testbench/{run_tab['id']}/quick",
        json={"features": [1.0, -0.5, 0.4] + [0.0] * 13},
    )
    assert quick_tab.status_code == 200
    assert quick_tab.json()["count"] == 1
