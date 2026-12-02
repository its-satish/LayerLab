from __future__ import annotations

import io
import json
import os
import pickle
import struct
import time
import zipfile
from pathlib import Path
from typing import Any

import torch
from fastapi.testclient import TestClient
from layerlab_api import main as api_main
from layerlab_api.db import ProjectDatabase
from layerlab_api.importer import ModelCacheManager, _ReferenceTorchMLP
from layerlab_api.training import RunManager
from safetensors.torch import load_file as st_load
from safetensors.torch import save_file as st_save


def _setup_isolated_env(tmp_path: Path) -> TestClient:
    os.environ["LAYERLAB_DATA_DIR"] = str(tmp_path)
    api_main.db = ProjectDatabase(tmp_path / "layerlab.db")
    api_main.run_manager = RunManager(api_main.db)
    api_main.model_cache = ModelCacheManager(tmp_path)
    return TestClient(api_main.app)


def _pb_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_bytes(field_num: int, payload: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(payload)) + payload


def _build_minimal_onnx_bytes() -> bytes:
    """Build valid binary ONNX ModelProto: Input -> Conv -> CustomFusedSwish (opaque) -> GlobalAveragePool -> Gemm."""
    def _val_info(name: str, dims: list[int]) -> bytes:
        shape_pb = b"".join(_pb_bytes(1, _pb_varint((1 << 3) | 0) + _pb_varint(d)) for d in dims)
        tensor_pb = _pb_bytes(2, shape_pb)
        type_pb = _pb_bytes(1, tensor_pb)
        return _pb_bytes(1, name.encode("utf-8")) + _pb_bytes(2, type_pb)

    def _node(op_type: str, name: str, ins: list[str], outs: list[str]) -> bytes:
        b = bytearray()
        for i in ins:
            b.extend(_pb_bytes(1, i.encode("utf-8")))
        for o in outs:
            b.extend(_pb_bytes(2, o.encode("utf-8")))
        b.extend(_pb_bytes(3, name.encode("utf-8")))
        b.extend(_pb_bytes(4, op_type.encode("utf-8")))
        return bytes(b)

    graph_pb = (
        _pb_bytes(1, _node("Conv", "conv_stem", ["x"], ["h1"]))
        + _pb_bytes(1, _node("CustomFusedSwish", "opaque_swish", ["h1"], ["h2"]))
        + _pb_bytes(1, _node("GlobalAveragePool", "gap", ["h2"], ["h3"]))
        + _pb_bytes(1, _node("Flatten", "flat", ["h3"], ["h4"]))
        + _pb_bytes(1, _node("Gemm", "fc", ["h4"], ["logits"]))
        + _pb_bytes(11, _val_info("x", [1, 3, 32, 32]))
        + _pb_bytes(13, _val_info("h2", [1, 32, 32, 32]))
    )
    return _pb_bytes(7, graph_pb)


def test_three_families_roundtrip_and_resnet50_exact(tmp_path: Path) -> None:
    """PRD P5 milestone & FR-M08-02/05/08: three families import, annotate shapes, and round-trip <= 1e-4."""
    client = _setup_isolated_env(tmp_path)

    for model_id in (
        "torchvision/resnet50",
        "hf/vit-tiny-patch16-224",
        "hf/bert-tiny-classifier",
    ):
        res = client.post(
            "/api/import/zoo",
            json={"model_id": model_id, "offline_mode": True, "adapt_head": False, "run_roundtrip": True},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        rep = body["import_report"]
        assert rep["fidelity_tier"] == "exact"
        assert rep["roundtrip_claimed"] is True
        assert rep["roundtrip_report"]["passed"] is True
        assert rep["roundtrip_report"]["max_abs_diff"] <= 1e-4
        assert rep["eval"]["valid"] is True
        # FR-M08-05: every node in imported graph has annotated output shape before canvas opens
        for node in rep["graph"]["nodes"]:
            assert node["id"] in rep["eval"]["nodes"]
            assert len(rep["eval"]["nodes"][node["id"]]["outputs"]) >= 1
        assert len(rep["weight_map"]) > 0


def test_hf_sharded_index_and_offline_cache_manager(tmp_path: Path) -> None:
    """PRD FR-M08-01, FR-M08-09, FR-M08-12: HF sharded safetensors round-trip + cache verify/prune/offline."""
    client = _setup_isolated_env(tmp_path)

    torch.manual_seed(7)
    ref = _ReferenceTorchMLP(in_features=16, hidden_dims=[32, 16], num_classes=3)
    sd = {k: v.detach().cpu().contiguous() for k, v in ref.state_dict().items()}
    keys = sorted(sd.keys())
    half = len(keys) // 2
    s1_keys, s2_keys = keys[:half], keys[half:]

    s1_path = tmp_path / "model-00001-of-00002.safetensors"
    s2_path = tmp_path / "model-00002-of-00002.safetensors"
    st_save({k: sd[k] for k in s1_keys}, str(s1_path))
    st_save({k: sd[k] for k in s2_keys}, str(s2_path))

    cfg = {
        "model_type": "mlp",
        "in_features": 16,
        "hidden_dims": [32, 16],
        "num_classes": 3,
        "license": "MIT",
    }
    index = {
        "metadata": {"total_size": 1},
        "weight_map": {
            **{k: "model-00001-of-00002.safetensors" for k in s1_keys},
            **{k: "model-00002-of-00002.safetensors" for k in s2_keys},
        },
    }
    res = client.post(
        "/api/import/upload",
        files=[
            ("files", ("config.json", json.dumps(cfg).encode("utf-8"), "application/json")),
            ("files", ("model.safetensors.index.json", json.dumps(index).encode("utf-8"), "application/json")),
            ("files", ("model-00001-of-00002.safetensors", s1_path.read_bytes(), "application/octet-stream")),
            ("files", ("model-00002-of-00002.safetensors", s2_path.read_bytes(), "application/octet-stream")),
        ],
        data={"project_name": "Sharded MLP Test"},
    )
    assert res.status_code == 200, res.text
    rep = res.json()["import_report"]
    assert rep["license"] == "MIT"
    assert rep["roundtrip_claimed"] is True
    assert rep["roundtrip_report"]["max_abs_diff"] <= 1e-4

    # Cache manager: populate via Zoo, verify hash, reject uncached remote in offline mode, prune
    zoo_res = client.post("/api/import/zoo", json={"model_id": "hf/mlp-tabular-classifier", "offline_mode": True, "run_roundtrip": False})
    assert zoo_res.status_code == 200
    ver = client.post("/api/import/cache/hf/mlp-tabular-classifier/verify")
    assert ver.status_code == 200 and ver.json()["valid"] is True

    offline_miss = client.post("/api/import/zoo", json={"model_id": "unknown-org/uncached-remote-llm", "offline_mode": True})
    assert offline_miss.status_code == 400
    assert "Offline mode" in offline_miss.text

    pruned = client.delete("/api/import/cache/hf/mlp-tabular-classifier")
    assert pruned.status_code == 200 and pruned.json()["deleted"] is True

    # On-demand download + clear all cache
    dl = client.post("/api/import/cache/hf/mlp-tabular-classifier/download", json={"prefer_remote": False})
    assert dl.status_code == 200 and dl.json()["downloaded"] is True
    listed = client.get("/api/import/cache").json()
    assert len(listed["entries"]) == 1 and listed["total_size_bytes"] > 0
    cleared = client.delete("/api/import/cache")
    assert cleared.status_code == 200 and cleared.json()["cleared_count"] == 1
    assert client.get("/api/import/cache").json()["entries"] == []

    # Verify all 6 domain categories in Model Zoo generate L1-valid graphs & enforce gated HF token check
    zoo_all = client.get("/api/import/zoo").json()["models"]
    cats = {m["category"] for m in zoo_all}
    assert {"classification", "segmentation", "object_detection", "regression_timeseries", "anomaly_detection", "medical"} <= cats
    gated_fail = client.post("/api/import/cache/hf/uni-pathology/download", json={"prefer_remote": True})
    assert gated_fail.status_code == 400 and "Token" in gated_fail.text

    for cat in ("classification", "segmentation", "object_detection", "regression_timeseries", "anomaly_detection", "medical"):
        sample_m = next(m for m in zoo_all if m["category"] == cat and m["fidelity_tier"] == "structural")
        if sample_m["availability"] == "architecture_template":
            imp = client.post("/api/import/zoo", json={"model_id": sample_m["model_id"], "offline_mode": True, "run_roundtrip": False})
            assert imp.status_code == 200, imp.text
            assert imp.json()["import_report"]["eval"]["valid"] is True


def test_onnx_and_keras_opaque_custom_module_validation(tmp_path: Path) -> None:
    """PRD FR-M08-03, FR-M08-04, §13.2: unsupported ops map to custom_module requiring user confirmation."""
    client = _setup_isolated_env(tmp_path)

    # 1) ONNX import with unknown CustomFusedSwish op
    onnx_bytes = _build_minimal_onnx_bytes()
    onnx_res = client.post(
        "/api/import/upload",
        files=[("files", ("net.onnx", onnx_bytes, "application/octet-stream"))],
        data={"project_name": "ONNX CustomNet", "source_format": "onnx"},
    )
    assert onnx_res.status_code == 200, onnx_res.text
    rep = onnx_res.json()["import_report"]
    assert rep["source_format"] == "onnx"
    assert rep["roundtrip_claimed"] is False
    assert len(rep["opaque_node_ids"]) == 1
    opaque_nid = rep["opaque_node_ids"][0]
    graph = rep["graph"]

    # Initially unconfirmed -> L1 validation fails with CUSTOM-001
    l1_bad = client.post("/api/validate/l1", json={"graph": graph, "task_card": rep["task_card"]})
    assert l1_bad.status_code == 200
    assert l1_bad.json()["passed"] is False
    assert any(iss["code"] == "CUSTOM-001" for iss in l1_bad.json()["eval"]["issues"])

    # Confirm opaque output shape -> L1..L5 passes with warning
    for n in graph["nodes"]:
        if n["id"] == opaque_nid:
            n["arch_params"]["shape_confirmed"] = True
            n["arch_params"]["output_shape"] = [32, 32, 32]
            n["arch_params"]["output_layout"] = "NCHW"
    ladder = client.post("/api/validate/ladder", json={"graph": graph, "task_card": rep["task_card"], "max_tier": "L5"})
    assert ladder.status_code == 200, ladder.text
    assert ladder.json()["passed"] is True
    assert "Custom / Opaque Module" in ladder.json()["emitted_code"]

    # 2) Sandboxed .keras archive with unsupported Lambda layer
    keras_cfg = {
        "class_name": "Sequential",
        "config": {
            "layers": [
                {"class_name": "InputLayer", "config": {"batch_shape": [None, 32]}},
                {"class_name": "Dense", "config": {"name": "dense_1", "units": 64}},
                {"class_name": "CustomWeirdLambda", "config": {"name": "lambda_x"}},
                {"class_name": "Dense", "config": {"name": "dense_2", "units": 10}},
            ]
        },
    }
    kbuf = io.BytesIO()
    with zipfile.ZipFile(kbuf, "w") as zf:
        zf.writestr("config.json", json.dumps(keras_cfg))
    kres = client.post(
        "/api/import/upload",
        files=[("files", ("demo.keras", kbuf.getvalue(), "application/octet-stream"))],
        data={"project_name": "Keras Demo", "source_format": "keras"},
    )
    assert kres.status_code == 200, kres.text
    krep = kres.json()["import_report"]
    assert krep["source_format"] == "keras"
    assert krep["fidelity_tier"] == "best_effort"
    assert len(krep["opaque_node_ids"]) == 1


def test_malicious_file_corpus_rejected_without_execution(tmp_path: Path) -> None:
    """PRD FR-M08-11: malicious pickle, traversal, zip bomb, corrupt safetensors rejected without execution."""
    client = _setup_isolated_env(tmp_path)
    pwn_marker = tmp_path / "pwned_marker.txt"

    class Exploit:
        def __reduce__(self) -> tuple[Any, tuple[str]]:
            return (Path(pwn_marker).write_text, ("executed",))

    malicious_pkl = pickle.dumps(Exploit())

    # 1. Raw .pkl rejected
    r1 = client.post("/api/import/upload", files=[("files", ("evil.pkl", malicious_pkl, "application/octet-stream"))])
    assert r1.status_code == 400 and "SEC-PICKLE" in r1.text

    # 2. Fake .pt legacy pickle rejected
    r2 = client.post("/api/import/upload", files=[("files", ("evil.pt", malicious_pkl, "application/octet-stream"))])
    assert r2.status_code == 400 and "SEC-PICKLE" in r2.text

    # 3. Path traversal in .keras zip rejected
    z_trav = io.BytesIO()
    with zipfile.ZipFile(z_trav, "w") as zf:
        zf.writestr("../../../evil.txt", "bad")
        zf.writestr("config.json", "{}")
    r3 = client.post("/api/import/upload", files=[("files", ("trav.keras", z_trav.getvalue(), "application/octet-stream"))])
    assert r3.status_code == 400 and "SEC-TRAVERSAL" in r3.text

    # 4. Zip bomb compression ratio > 20x rejected
    z_bomb = io.BytesIO()
    with zipfile.ZipFile(z_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("config.json", "{}")
        zf.writestr("bomb.bin", b"\x00" * (2 * 1024 * 1024))
    r4 = client.post("/api/import/upload", files=[("files", ("bomb.keras", z_bomb.getvalue(), "application/octet-stream"))])
    assert r4.status_code == 400 and "SEC-RATIO" in r4.text

    # 5. Out-of-bounds safetensors header rejected
    bad_header = json.dumps({"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 999999]}}).encode("utf-8")
    bad_st = struct.pack("<Q", len(bad_header)) + bad_header + b"\x00" * 16
    r5 = client.post("/api/import/upload", files=[("files", ("bad.safetensors", bad_st, "application/octet-stream"))])
    assert r5.status_code == 400 and "SEC-CORRUPT" in r5.text

    assert not pwn_marker.exists()


def test_standalone_pt_and_corrupt_pt_diagnostics(tmp_path: Path) -> None:
    """Verify valid .pt state_dict imports cleanly via weights_only=True and corrupt/LFS .pt gives clear error."""
    client = _setup_isolated_env(tmp_path)

    # 1. Valid standalone PyTorch .pt state_dict (ZIP serialization)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 16, kernel_size=3, padding=1),
        torch.nn.BatchNorm2d(16),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d((1, 1)),
        torch.nn.Flatten(),
        torch.nn.Linear(16, 5),
    )
    pt_buf = io.BytesIO()
    torch.save({"state_dict": model.state_dict()}, pt_buf)
    res = client.post(
        "/api/import/upload",
        files=[("files", ("custom_cnn.pt", pt_buf.getvalue(), "application/octet-stream"))],
        data={"project_name": "Custom CNN PT", "source_format": "pytorch"},
    )
    assert res.status_code == 200, res.text
    rep = res.json()["import_report"]
    assert rep["source_format"] == "timm_torchvision"
    assert rep["eval"]["valid"] is True
    assert len(rep["weight_map"]) == 3  # Conv2d + BatchNorm2d + Head

    # 2. Truncated zip .pt fails with clear SEC-CORRUPT diagnostic
    trunc = pt_buf.getvalue()[:128]
    r_bad = client.post("/api/import/upload", files=[("files", ("broken.pt", trunc, "application/octet-stream"))])
    assert r_bad.status_code == 400 and "SEC-CORRUPT" in r_bad.text

    # 3. Git LFS pointer .pt fails with actionable LFS diagnostic
    lfs = b"version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 12345\n"
    r_lfs = client.post("/api/import/upload", files=[("files", ("lfs_model.pt", lfs, "application/octet-stream"))])
    assert r_lfs.status_code == 400 and "Git LFS pointer" in r_lfs.text

    # 4. ConvNeXt-style depthwise + LayerNorm + channel-MLP + downsample state_dict
    convnext_sd = {
        "trunk.stem_0.weight": torch.randn(16, 3, 4, 4),
        "trunk.stem_0.bias": torch.randn(16),
        "trunk.stem_1.weight": torch.randn(16),
        "trunk.stem_1.bias": torch.randn(16),
        "trunk.stages_0.blocks.0.gamma": torch.ones(16),
        "trunk.stages_0.blocks.0.conv_dw.weight": torch.randn(16, 1, 7, 7),
        "trunk.stages_0.blocks.0.conv_dw.bias": torch.randn(16),
        "trunk.stages_0.blocks.0.norm.weight": torch.randn(16),
        "trunk.stages_0.blocks.0.norm.bias": torch.randn(16),
        "trunk.stages_0.blocks.0.mlp.fc1.weight": torch.randn(64, 16),
        "trunk.stages_0.blocks.0.mlp.fc1.bias": torch.randn(64),
        "trunk.stages_0.blocks.0.mlp.fc2.weight": torch.randn(16, 64),
        "trunk.stages_0.blocks.0.mlp.fc2.bias": torch.randn(16),
        "trunk.stages_1.downsample.0.weight": torch.randn(16),
        "trunk.stages_1.downsample.0.bias": torch.randn(16),
        "trunk.stages_1.downsample.1.weight": torch.randn(32, 16, 2, 2),
        "trunk.stages_1.downsample.1.bias": torch.randn(32),
        "head.fc.weight": torch.randn(5, 32),
        "head.fc.bias": torch.randn(5),
    }
    cnx_buf = io.BytesIO()
    torch.save({"state_dict": convnext_sd, "epoch": 6}, cnx_buf)
    r_cnx = client.post(
        "/api/import/upload",
        files=[("files", ("convnext_tiny.pt", cnx_buf.getvalue(), "application/octet-stream"))],
        data={"project_name": "ConvNeXt Custom", "source_format": "pytorch"},
    )
    assert r_cnx.status_code == 200, r_cnx.text
    cnx_body = r_cnx.json()
    cnx_rep = cnx_body["import_report"]
    assert cnx_rep["eval"]["valid"] is True
    assert cnx_rep["eval"]["issues"] == []
    cnx_proj = cnx_body["project"]
    r_l3 = client.post("/api/validate/l3", json={"graph": cnx_proj["graph"], "task_card": cnx_proj["task_card"]})
    assert r_l3.status_code == 200 and r_l3.json()["passed"] is True


def test_t4_resnet_import_head_adapt_freeze_train_export(tmp_path: Path) -> None:
    """PRD T4: Import ResNet, inspect edit impact, adapt head, freeze backbone, train, and export runnable bundle."""
    client = _setup_isolated_env(tmp_path)

    # 1. Import pretrained ResNet-18 with round-trip proof and adapt head -> 4 classes (matching sample vision_shapes)
    imp = client.post(
        "/api/import/zoo",
        json={"model_id": "hf/resnet-18", "offline_mode": True, "adapt_head": False, "run_roundtrip": True},
    )
    assert imp.status_code == 200, imp.text
    proj = imp.json()["project"]
    rep = imp.json()["import_report"]
    assert rep["roundtrip_report"]["passed"] is True

    # Verify edit impact analysis flags destructive conv channel reshape
    impact = client.post(
        "/api/import/edit-impact",
        json={"graph": proj["graph"], "node_id": "stem_conv", "new_arch_params": {"out_channels": 32}, "action": "edit", "weight_map": rep["weight_map"]},
    )
    assert impact.status_code == 200
    assert impact.json()["destructive"] is True

    # One-click head swap -> 4 classes
    adapt = client.post(
        "/api/import/head-adapt",
        json={"graph": proj["graph"], "task_card": proj["task_card"], "target_num_classes": 4, "weight_map": rep["weight_map"], "apply": True},
    )
    assert adapt.status_code == 200 and adapt.json()["detected"] is True
    assert adapt.json()["proposal"]["before_classes"] == 1000
    assert adapt.json()["proposal"]["after_classes"] == 4
    assert adapt.json()["proposal"]["discarded_params"] > 0

    # Create sample vision dataset (4 classes) & bind to project
    ds_res = client.post("/api/datasets/sample", json={"kind": "vision_shapes"})
    assert ds_res.status_code == 200
    ds = ds_res.json()

    bind_res = client.post(f"/api/projects/{proj['id']}/bind-dataset", json={"dataset_id": ds["id"], "allow_cross_task": True})
    assert bind_res.status_code == 200, bind_res.text

    # Apply head_only preset & launch training run with pretrained weights preserved for backbone
    run_res = client.post(
        "/api/runs",
        json={
            "project_id": proj["id"],
            "config": {"epochs": 1, "batch_size": 8, "lr": 1e-3, "finetune_preset": "head_only"},
        },
    )
    assert run_res.status_code == 200, run_res.text
    run_id = run_res.json()["id"]

    deadline = time.time() + 45.0
    final_run = None
    while time.time() < deadline:
        cur = client.get(f"/api/runs/{run_id}").json()
        if cur["status"] in ("completed", "failed"):
            final_run = cur
            break
        time.sleep(0.25)
    assert final_run is not None and final_run["status"] == "completed", final_run

    # Export bundle with provenance & license metadata + trained safetensors
    exp = client.post(f"/api/projects/{proj['id']}/export-bundle?run_id={run_id}")
    assert exp.status_code == 200, exp.text
    with zipfile.ZipFile(io.BytesIO(exp.content), "r") as zf:
        names = set(zf.namelist())
        assert "export/weights/model.safetensors" in names
        model_card = zf.read("export/MODEL_CARD.md").decode("utf-8")
        assert "Apache-2.0" in model_card
        assert "hf/resnet-18" in model_card
        manifest = json.loads(zf.read("export/manifest.json"))
        assert manifest["source_provenance"]["license"] == "Apache-2.0"


def test_t5_lora_peft_validation_train_and_merge_export(tmp_path: Path) -> None:
    """PRD T5 & FR-M06-08/FR-M11-08: LoRA validation, training on Linear+Attention, merge equivalence, and export."""
    client = _setup_isolated_env(tmp_path)

    imp = client.post(
        "/api/import/zoo",
        json={"model_id": "hf/bert-tiny-classifier", "offline_mode": True, "adapt_head": False, "run_roundtrip": True},
    )
    assert imp.status_code == 200, imp.text
    proj = imp.json()["project"]

    lora_cfg = {
        "enabled": True,
        "rank": 4,
        "alpha": 8.0,
        "dropout": 0.0,
        "target_modules": ["linear", "attention"],
        "bias": "none",
        "merge_on_export": True,
    }

    # Adapter-aware L1-L5 validation with merge equivalence check
    ladder = client.post(
        "/api/validate/ladder",
        json={"graph": proj["graph"], "task_card": proj["task_card"], "max_tier": "L5", "lora_config": lora_cfg},
    )
    assert ladder.status_code == 200, ladder.text
    l_body = ladder.json()
    assert l_body["passed"] is True
    assert l_body["l3"]["lora_enabled"] is True
    assert l_body["l3"]["adapter_params"] > 0
    assert l_body["l3"]["trainable_params"] < l_body["l3"]["actual_params"]
    assert l_body["l4"]["lora_merge_check"]["passed"] is True
    assert l_body["l4"]["lora_merge_check"]["max_abs_diff"] <= 1e-4

    # Bind text dataset & run LoRA fine-tune
    ds = client.post("/api/datasets/sample", json={"kind": "text_topics"}).json()
    bind = client.post(f"/api/projects/{proj['id']}/bind-dataset", json={"dataset_id": ds["id"], "allow_cross_task": True})
    assert bind.status_code == 200

    run_res = client.post(
        "/api/runs",
        json={
            "project_id": proj["id"],
            "config": {"epochs": 1, "batch_size": 8, "lr": 1e-3, "finetune_preset": "lora", "lora": lora_cfg},
        },
    )
    assert run_res.status_code == 200, run_res.text
    run_id = run_res.json()["id"]

    deadline = time.time() + 45.0
    final_run = None
    while time.time() < deadline:
        cur = client.get(f"/api/runs/{run_id}").json()
        if cur["status"] in ("completed", "failed"):
            final_run = cur
            break
        time.sleep(0.25)
    assert final_run is not None and final_run["status"] == "completed", final_run

    # Export merged bundle and verify standalone merged model matches trained unmerged LoRA output <= 1e-4
    exp = client.post(f"/api/projects/{proj['id']}/export-bundle?run_id={run_id}")
    assert exp.status_code == 200, exp.text
    with zipfile.ZipFile(io.BytesIO(exp.content), "r") as zf:
        names = set(zf.namelist())
        assert "export/weights/model.safetensors" in names
        assert "export/adapter/adapter_model.safetensors" in names
        assert "export/adapter/adapter_config.json" in names
        manifest = json.loads(zf.read("export/manifest.json"))
        assert manifest["lora_enabled"] is True
        assert manifest["lora_merged"] is True

        export_dir = tmp_path / "exported_t5"
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / "model.py").write_bytes(zf.read("export/model.py"))
        (export_dir / "merged.safetensors").write_bytes(zf.read("export/weights/model.safetensors"))

    # Execute standalone exported merged model vs trained unmerged worker model
    import importlib.util

    run_dir = Path(final_run["artifact_dir"])
    spec_u = importlib.util.spec_from_file_location("unmerged_mod", str(run_dir / "model.py"))
    assert spec_u and spec_u.loader
    unmerged_mod = importlib.util.module_from_spec(spec_u)
    spec_u.loader.exec_module(unmerged_mod)
    u_net = unmerged_mod.LayerLabModel()
    u_net.load_state_dict(st_load(str(run_dir / "model_best.safetensors"), device="cpu"), strict=True)
    u_net.eval()

    spec_m = importlib.util.spec_from_file_location("merged_mod", str(export_dir / "model.py"))
    assert spec_m and spec_m.loader
    merged_mod = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(merged_mod)
    m_net = merged_mod.LayerLabModel()
    m_net.load_state_dict(st_load(str(export_dir / "merged.safetensors"), device="cpu"), strict=True)
    m_net.eval()

    # Bind seq_len from updated project input node
    seq_len = int(client.get(f"/api/projects/{proj['id']}").json()["graph"]["nodes"][0]["arch_params"]["seq_len"])
    x = torch.randint(0, 1000, (2, seq_len), dtype=torch.int64)
    with torch.no_grad():
        diff = (u_net(x) - m_net(x)).abs().max().item()
    assert diff <= 1e-4, f"Merged export diverged from unmerged trained LoRA model: diff={diff}"
