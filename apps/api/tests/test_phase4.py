from __future__ import annotations

import copy
import json
import statistics
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from layerlab_api import main as api_main
from layerlab_api.db import ProjectDatabase
from layerlab_api.suggestions import commit_ghost_chain, suggest_ghosts


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = ProjectDatabase(db_path=tmp_path / "layerlab_p4.db")
    monkeypatch.setattr(api_main, "db", test_db)
    api_main.run_manager.db = test_db
    return TestClient(api_main.app)


def _sample_cnn_graph() -> tuple[dict, dict]:
    graph = {
        "nodes": [
            {
                "id": "input_1",
                "label": "Image Input",
                "catalog_id": "input_image",
                "catalog_version": "1.0.0",
                "arch_params": {"channels": 3, "height": 32, "width": 32},
                "train_attrs": {},
                "derived_params": [],
                "locked_by": None,
                "frozen": False,
                "pinned_shape": None,
                "position": {"x": 80, "y": 160},
                "notes": "",
            },
            {
                "id": "conv_1",
                "label": "Conv2d",
                "catalog_id": "conv2d",
                "catalog_version": "1.0.0",
                "arch_params": {"in_channels": 3, "out_channels": 32, "kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]},
                "train_attrs": {},
                "derived_params": ["in_channels"],
                "locked_by": "input_1",
                "frozen": False,
                "pinned_shape": None,
                "position": {"x": 344, "y": 160},
                "notes": "",
            },
            {
                "id": "relu_1",
                "label": "ReLU",
                "catalog_id": "relu",
                "catalog_version": "1.0.0",
                "arch_params": {},
                "train_attrs": {},
                "derived_params": [],
                "locked_by": None,
                "frozen": False,
                "pinned_shape": None,
                "position": {"x": 608, "y": 160},
                "notes": "",
            },
        ],
        "edges": [
            {"id": "e_1", "from_node": "input_1", "from_port": "out", "to_node": "conv_1", "to_port": "in"},
            {"id": "e_2", "from_node": "conv_1", "from_port": "out", "to_node": "relu_1", "to_port": "in"},
        ],
        "frames": [],
    }
    task_card = {
        "task": "image_classification",
        "modality": "image",
        "required_head": "head_image_classification",
        "num_classes": 10,
        "losses": ["cross_entropy"],
        "metrics": ["accuracy"],
        "locked_input_shape": ["B", 3, 32, 32],
        "locked_input_layout": "NCHW",
    }
    return graph, task_card


def _walk_ghost_tree(nodes: list[dict]):
    for g in nodes:
        yield g
        yield from _walk_ghost_tree(g.get("children", []))


def test_depth3_beam_search_and_scoring_profiles(isolated_client: TestClient) -> None:
    prof_res = isolated_client.get("/api/suggestions/profiles")
    assert prof_res.status_code == 200
    profiles = prof_res.json()["profiles"]
    assert "image_classification" in profiles

    graph, task_card = _sample_cnn_graph()
    res = isolated_client.post(
        "/api/suggestions/ghosts",
        json={
            "graph": graph,
            "anchor": {"kind": "node", "node_id": "conv_1"},
            "task_card": task_card,
            "max_depth": 3,
            "beam_width": 3,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["tree"]) == 3
    depths_seen = {g["depth"] for g in _walk_ghost_tree(body["tree"])}
    assert depths_seen == {1, 2, 3}

    # Verify branch limit <= 3 and no duplicate canonical chains at root
    canon_chains = [tuple(s["catalog_id"] for s in g["chain"]) for g in _walk_ghost_tree(body["tree"])]
    assert len(canon_chains) == len(set(canon_chains))
    for g in _walk_ghost_tree(body["tree"]):
        assert g["resulting_shape"]
        assert g["param_delta"] >= 0
        assert len(g["children"]) <= 3

    # Verify changing scoring profile changes ranking without code changes (FR-M05-02)
    override_prof = copy.deepcopy(profiles["image_classification"])
    override_prof["category_affinities"] = {"norm": 0.1, "activation": 0.1, "conv": 0.1, "regularization": 8.0, "reshape": 7.0}
    res2 = suggest_ghosts(
        graph=graph,
        anchor={"kind": "node", "node_id": "conv_1"},
        task_card=task_card,
        scoring_profile_override=override_prof,
    )
    top_ids_default = [g["catalog_id"] for g in body["tree"]]
    top_ids_override = [g["catalog_id"] for g in res2["tree"]]
    assert top_ids_default != top_ids_override


def test_budget_aware_ranking_downranks_over_budget(isolated_client: TestClient) -> None:
    graph, task_card = _sample_cnn_graph()
    res = isolated_client.post(
        "/api/suggestions/ghosts",
        json={
            "graph": graph,
            "anchor": {"kind": "node", "node_id": "relu_1"},
            "task_card": task_card,
            "budget": {"max_params": 1200},
            "max_depth": 2,
            "beam_width": 3,
        },
    )
    assert res.status_code == 200
    tree = res.json()["tree"]
    assert len(tree) > 0
    # Zero/low-param branches (under budget) must outrank heavy Conv2d branches exceeding budget
    under = [g for g in tree if not g["over_budget"]]
    over = [g for g in tree if g["over_budget"]]
    if under and over:
        assert min(g["score"] for g in under) > max(g["score"] for g in over)


def test_t2_invalid_ghost_and_edge_insert_rollback(isolated_client: TestClient) -> None:
    """PRD Appendix B T2: Invalid ghost chain commit & mid-edge terminal insertion leave graph byte-identical."""
    graph, task_card = _sample_cnn_graph()
    before_bytes = json.dumps(graph, sort_keys=True)

    # 1. Incompatible chain: attention on 4D spatial tensor (expects 3D BTD)
    res_bad = isolated_client.post(
        "/api/suggestions/commit",
        json={
            "graph": graph,
            "anchor": {"kind": "node", "node_id": "conv_1"},
            "chain": [{"catalog_id": "multihead_attention", "arch_params": {}}],
            "task_card": task_card,
        },
    )
    assert res_bad.status_code == 200
    bad_body = res_bad.json()
    assert bad_body["committed"] is False
    assert bad_body["error"]
    assert len(bad_body["fix_options"]) >= 1
    assert bad_body["graph"] == graph

    # 2. Terminal head mid-edge rejected & rolled back
    res_mid_head = commit_ghost_chain(
        graph=graph,
        anchor={"kind": "edge", "edge_id": "e_2"},
        chain=[{"catalog_id": "head_image_classification", "arch_params": {}}],
        task_card=task_card,
    )
    assert res_mid_head["committed"] is False
    assert "mid-edge" in res_mid_head["error"].lower()
    assert json.dumps(res_mid_head["graph"], sort_keys=True) == before_bytes


def test_edge_insert_in_middle_succeeds_and_preserves_validity(isolated_client: TestClient) -> None:
    graph, task_card = _sample_cnn_graph()
    res_suggest = isolated_client.post(
        "/api/suggestions/ghosts",
        json={
            "graph": graph,
            "anchor": {"kind": "edge", "edge_id": "e_2"},
            "task_card": task_card,
            "max_depth": 2,
            "beam_width": 3,
        },
    )
    assert res_suggest.status_code == 200
    tree = res_suggest.json()["tree"]
    assert len(tree) >= 1
    chosen = tree[0]
    assert all(s["catalog_id"] != "head_image_classification" for s in chosen["chain"])

    res_commit = isolated_client.post(
        "/api/suggestions/commit",
        json={
            "graph": graph,
            "anchor": {"kind": "edge", "edge_id": "e_2"},
            "chain": [{"catalog_id": s["catalog_id"], "arch_params": s["arch_params"]} for s in chosen["chain"]],
            "task_card": task_card,
            "expected_out_shape": chosen["resulting_shape"],
        },
    )
    assert res_commit.status_code == 200
    body = res_commit.json()
    assert body["committed"] is True
    assert body["eval"]["valid"] is True
    assert "e_2" in body["removed_edge_ids"]
    assert len(body["added_node_ids"]) == len(chosen["chain"])


def test_200_node_ghost_search_p95_under_50ms() -> None:
    """PRD FR-M05-06: p95 under 50 ms for depth-3 beam search on graphs of 200 nodes or fewer."""
    nodes = [
        {
            "id": "input_0",
            "label": "Image Input",
            "catalog_id": "input_image",
            "catalog_version": "1.0.0",
            "arch_params": {"channels": 16, "height": 32, "width": 32},
            "train_attrs": {},
            "derived_params": [],
            "locked_by": None,
            "frozen": False,
            "pinned_shape": None,
            "position": {"x": 0, "y": 0},
            "notes": "",
        }
    ]
    edges = []
    for i in range(1, 200):
        cid = "relu" if i % 2 == 0 else "batch_norm2d"
        nodes.append({
            "id": f"n_{i}",
            "label": cid,
            "catalog_id": cid,
            "catalog_version": "1.0.0",
            "arch_params": {"num_features": 16} if cid == "batch_norm2d" else {},
            "train_attrs": {},
            "derived_params": [],
            "locked_by": None,
            "frozen": False,
            "pinned_shape": None,
            "position": {"x": i * 240, "y": 0},
            "notes": "",
        })
        prev_id = "input_0" if i == 1 else f"n_{i - 1}"
        edges.append({"id": f"e_{i}", "from_node": prev_id, "from_port": "out", "to_node": f"n_{i}", "to_port": "in"})

    graph = {"nodes": nodes, "edges": edges, "frames": []}
    task_card = {
        "task": "image_classification",
        "modality": "image",
        "required_head": "head_image_classification",
        "num_classes": 10,
        "losses": ["cross_entropy"],
        "metrics": ["accuracy"],
        "locked_input_shape": ["B", 16, 32, 32],
        "locked_input_layout": "NCHW",
    }

    # Warmup call + 10 timed runs
    suggest_ghosts(graph, {"kind": "node", "node_id": "n_199"}, task_card=task_card)
    timings: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        out = suggest_ghosts(graph, {"kind": "node", "node_id": "n_199"}, task_card=task_card)
        dt = (time.perf_counter() - t0) * 1000.0
        timings.append(dt)
        assert len(out["tree"]) == 3

    timings.sort()
    p95 = timings[-1] if len(timings) < 20 else statistics.quantiles(timings, n=20)[-1]
    assert p95 < 50.0, f"Depth-3 200-node p95={p95:.2f}ms exceeded 50ms budget (all={timings})"
