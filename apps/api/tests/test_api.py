from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from layerlab_api.db import migrate_project_payload


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("LAYERLAB_DATA_DIR", str(tmp_path))
    import importlib

    import layerlab_api.main as main_mod

    importlib.reload(main_mod)
    return TestClient(main_mod.app)


def test_health_diagnostics_and_catalog(client: TestClient) -> None:
    h = client.get("/api/health").json()
    assert h["status"] == "ok"

    d = client.get("/api/diagnostics").json()
    assert d["python"].startswith("3.12")
    assert d["cpu_count"] >= 1

    cat = client.get("/api/catalog").json()
    assert len(cat["layers"]) >= 60


def test_resnet_and_transformer_templates_pass_l1_and_l3(client: TestClient) -> None:
    for tid in ("resnet_block", "transformer_block", "tabular_mlp"):
        proj = client.post("/api/projects", json={"name": f"Test {tid}", "template_id": tid}).json()
        assert proj["task_card"] is not None

        res_l1 = client.post("/api/validate/l1", json={
            "project_id": proj["id"],
            "version_id": proj["current_version_id"],
            "graph": proj["graph"],
            "task_card": proj["task_card"],
        }).json()
        assert res_l1["passed"] is True, f"{tid} L1 failed: {res_l1['eval']['issues']}"

        res_l3 = client.post("/api/validate/l3", json={
            "project_id": proj["id"],
            "version_id": proj["current_version_id"],
            "graph": proj["graph"],
            "task_card": proj["task_card"],
        }).json()
        assert res_l3["passed"] is True, f"{tid} L3 failed: {res_l3['errors']}"
        assert res_l3["predicted_params"] == res_l3["actual_params"]


def test_autosave_snapshot_and_layerlab_roundtrip(client: TestClient) -> None:
    proj = client.post("/api/projects", json={"name": "Roundtrip Test", "template_id": "resnet_block"}).json()
    vid = proj["current_version_id"]

    # Autosave mutated graph
    graph = proj["graph"]
    graph["nodes"][0]["notes"] = "autosaved note"
    save_res = client.put(f"/api/graphs/{vid}/draft", json={"graph": graph})
    assert save_res.status_code == 200

    reloaded = client.get(f"/api/projects/{proj['id']}").json()
    assert reloaded["has_uncommitted_autosave"] is True
    assert reloaded["graph"]["nodes"][0]["notes"] == "autosaved note"

    # Snapshot commits draft
    snap = client.post(f"/api/projects/{proj['id']}/versions", json={"note": "v2", "graph": graph}).json()
    assert snap["has_uncommitted_autosave"] is False
    assert len(snap["versions"]) == 2

    # .layerlab export & import roundtrip
    exported = client.get(f"/api/projects/{proj['id']}/export").json()
    assert exported["schema_version"] == 1
    imported = client.post("/api/projects/import", json=exported).json()
    assert imported["name"].endswith("(Imported)")
    assert len(imported["graph"]["nodes"]) == len(graph["nodes"])

    # Unknown schema_version rejected cleanly
    with pytest.raises(ValueError, match="Unsupported .layerlab schema_version=99"):
        migrate_project_payload({"schema_version": 99})


def test_100_node_l1_latency_budget(client: TestClient) -> None:
    nodes = [
        {"id": "n0", "catalog_id": "input_image", "catalog_version": "1.0.0", "arch_params": {"channels": 3, "height": 224, "width": 224}, "position": {"x": 0, "y": 0}}
    ]
    edges = []
    for i in range(1, 100):
        nodes.append({"id": f"n{i}", "catalog_id": "conv2d", "catalog_version": "1.0.0", "arch_params": {"out_channels": 32, "kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]}, "position": {"x": i * 50, "y": 0}})
        edges.append({"id": f"e{i}", "from_node": f"n{i-1}", "from_port": "out", "to_node": f"n{i}", "to_port": "in"})

    t0 = time.perf_counter()
    res = client.post("/api/validate/l1", json={"graph": {"nodes": nodes, "edges": edges, "frames": []}}).json()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res["passed"] is True
    assert res["eval"]["eval_time_ms"] < 200.0
    assert elapsed_ms < 500.0
