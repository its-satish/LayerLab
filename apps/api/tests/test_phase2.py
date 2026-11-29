from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from layerlab_api.codegen import compute_unified_diff, emit_pytorch_module
from layerlab_api.templates import TEMPLATES, build_task_card
from layerlab_api.validation import run_l2_validation, run_validation_ladder


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("LAYERLAB_DATA_DIR", str(tmp_path))
    import importlib

    import layerlab_api.main as main_mod

    importlib.reload(main_mod)
    return TestClient(main_mod.app)


def test_deterministic_pytorch_codegen_and_notes() -> None:
    tpl = TEMPLATES["resnet_block"]
    graph = json.loads(json.dumps(tpl["graph"]))
    graph["nodes"][1]["notes"] = "Primary 7x7 conv stem"
    tc = build_task_card(tpl["dataset_draft"])

    first = emit_pytorch_module(graph, task_card=tc, project_name="Determinism Check")
    second = emit_pytorch_module(graph, task_card=tc, project_name="Determinism Check")

    assert first["code"] == second["code"]
    assert "# Note: Primary 7x7 conv stem" in first["code"]
    assert "stem_conv" in first["node_line_spans"]
    span = first["node_line_spans"]["stem_conv"]
    assert span["init_line"] is not None
    assert span["forward_line"] is not None


def test_all_20_templates_pass_l5_and_smoke_train(client: TestClient, tmp_path: Path) -> None:
    assert len(TEMPLATES) == 20
    for tid in TEMPLATES:
        proj = client.post("/api/projects", json={"name": f"P2 {tid}", "template_id": tid}).json()
        res = client.post(
            "/api/validate/ladder",
            json={
                "project_id": proj["id"],
                "version_id": proj["current_version_id"],
                "graph": proj["graph"],
                "task_card": proj["task_card"],
                "dataset_draft": proj["dataset_draft"],
                "max_tier": "L5",
            },
        )
        assert res.status_code == 200
        ladder = res.json()
        assert ladder["passed"] is True, f"{tid} failed at {ladder['highest_passed_tier']}: {ladder}"
        assert ladder["highest_passed_tier"] == "L5"
        assert ladder["l3"]["predicted_params"] == ladder["l3"]["actual_params"], f"{tid} param mismatch"
        assert ladder["l4"]["mismatches"] == [], f"{tid} L4 mismatches: {ladder['l4']['mismatches']}"
        assert ladder["l5"]["failures"] == [], f"{tid} L5 failures: {ladder['l5']['failures']}"

    # Export bundle v1 for representative multi-modality templates & execute train.py unmodified
    for tid in ("resnet_block", "transformer_block", "tabular_mlp", "audio_conv1d"):
        proj = client.post("/api/projects", json={"name": f"Export {tid}", "template_id": tid}).json()
        exp = client.post(f"/api/projects/{proj['id']}/export-bundle")
        assert exp.status_code == 200
        assert exp.headers["content-type"] == "application/zip"

        zf = zipfile.ZipFile(io.BytesIO(exp.content))
        names = set(zf.namelist())
        for req_file in (
            "export/model.py",
            "export/preprocess.py",
            "export/train.py",
            "export/config.json",
            "export/requirements.txt",
            "export/requirements.lock",
            "export/README.md",
            "export/MODEL_CARD.md",
            "export/graph.layerlab.json",
            "export/manifest.json",
            "export/report/validation_report.json",
        ):
            assert req_file in names, f"Missing {req_file} in bundle for {tid}"

        extract_dir = tmp_path / f"bundle_{tid}"
        zf.extractall(extract_dir)
        train_proc = subprocess.run(
            [sys.executable, str(extract_dir / "export" / "train.py")],
            cwd=str(extract_dir / "export"),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert train_proc.returncode == 0, f"train.py failed for {tid}: {train_proc.stderr}"
        assert "smoke training step passed" in train_proc.stdout


def test_l4_gates_export_and_diff_viewer(client: TestClient) -> None:
    proj = client.post("/api/projects", json={"name": "Broken Export Gate", "template_id": "tabular_mlp"}).json()
    bad_graph = json.loads(json.dumps(proj["graph"]))
    # Break output classes so L1 Task Card check fails and blocks export
    bad_graph["nodes"][-1]["arch_params"]["num_classes"] = 99
    client.put(f"/api/graphs/{proj['current_version_id']}/draft", json={"graph": bad_graph})

    ladder = run_validation_ladder(bad_graph, proj["task_card"], max_tier="L5")
    assert ladder["passed"] is False

    exp = client.post(f"/api/projects/{proj['id']}/export-bundle")
    assert exp.status_code == 422

    # Diff check
    good_code = emit_pytorch_module(proj["graph"], proj["task_card"])["code"]
    diff = compute_unified_diff(good_code, emit_pytorch_module(bad_graph, proj["task_card"])["code"])
    assert "-        self." in diff or "+        self." in diff
    l2 = run_l2_validation(proj["graph"], proj["task_card"])
    assert l2["passed"] is True
