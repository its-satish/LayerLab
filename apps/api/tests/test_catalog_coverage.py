from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from layerlab_api.codegen import emit_target_module
from layerlab_api.engine import IncrementalShapeEngine
from layerlab_api.validation import run_validation_ladder


def _node(nid: str, cid: str, x: float, params: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": nid,
        "catalog_id": cid,
        "catalog_version": "1.0.0",
        "arch_params": params or {},
        "position": {"x": x, "y": 0.0},
    }


def _edge(eid: str, src: str, dst: str, dst_port: str = "in") -> dict[str, Any]:
    return {"id": eid, "from_node": src, "from_port": "out", "to_node": dst, "to_port": dst_port}


def test_all_98_layers_present_and_covered_across_targets() -> None:
    catalog_path = Path(__file__).resolve().parents[3] / "packages" / "protocol" / "catalog" / "v1" / "layers.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    layers = catalog["layers"]
    assert len(layers) == 98

    # Ensure every non-input, non-custom layer emits non-trivial target code or explicit Identity
    codegen_src = (Path(__file__).resolve().parents[1] / "src" / "layerlab_api" / "codegen.py").read_text(encoding="utf-8")
    targets_src = (Path(__file__).resolve().parents[1] / "src" / "layerlab_api" / "codegen_targets.py").read_text(encoding="utf-8")
    for layer in layers:
        cid = layer["id"]
        assert cid in codegen_src, f"PyTorch emitter missing explicit entry for {cid}"
        if layer["category"] != "input":
            assert cid in targets_src or cid == "identity_skip", f"Keras/Flax targets missing explicit entry for {cid}"


def test_new_vision_and_activation_layers_pass_l5_and_keras_flax() -> None:
    vision_graph = {
        "nodes": [
            _node("in1", "input_image", 0, {"channels": 3, "height": 32, "width": 32}),
            _node("pad1", "reflection_pad2d", 120, {"padding": 1}),
            _node("pad2", "replication_pad2d", 240, {"padding": 1}),
            _node("c1", "conv2d", 360, {"out_channels": 16, "kernel_size": [3, 3], "stride": [1, 1], "padding": [0, 0]}),
            _node("ln2", "layer_norm2d", 480),
            _node("hs", "hardswish", 600),
            _node("hg", "hardsigmoid", 720),
            _node("r6", "relu6", 840),
            _node("sl", "selu", 960),
            _node("pr", "prelu", 1080, {"num_parameters": 1}),
            _node("sp", "softplus", 1200),
            _node("se", "se_block", 1320, {"reduction": 4}),
            _node("cs", "channel_shuffle", 1440, {"groups": 2}),
            _node("ls", "layer_scale", 1560, {"init_value": 1e-5}),
            _node("id1", "identity_skip", 1680),
            _node("gmp", "global_max_pool2d", 1800, {"flatten_out": True}),
            _node("head", "head_image_classification", 1920, {"num_classes": 5}),
        ],
        "edges": [
            _edge("e1", "in1", "pad1"),
            _edge("e2", "pad1", "pad2"),
            _edge("e3", "pad2", "c1"),
            _edge("e4", "c1", "ln2"),
            _edge("e5", "ln2", "hs"),
            _edge("e6", "hs", "hg"),
            _edge("e7", "hg", "r6"),
            _edge("e8", "r6", "sl"),
            _edge("e9", "sl", "pr"),
            _edge("e10", "pr", "sp"),
            _edge("e11", "sp", "se"),
            _edge("e12", "se", "cs"),
            _edge("e13", "cs", "ls"),
            _edge("e14", "ls", "id1"),
            _edge("e15", "id1", "gmp"),
            _edge("e16", "gmp", "head"),
        ],
        "frames": [],
    }
    eval_res = IncrementalShapeEngine().evaluate(vision_graph)
    assert eval_res["valid"] is True, eval_res["issues"]

    l5 = run_validation_ladder(vision_graph, None, max_tier="L5", target="pytorch")
    assert l5["passed"] is True, l5
    assert l5["l3"]["predicted_params"] == l5["l3"]["actual_params"]
    assert l5["l4"]["mismatches"] == []
    assert l5["l5"]["failures"] == []

    for tgt in ("keras", "flax"):
        res = run_validation_ladder(vision_graph, None, max_tier="L4", target=tgt)
        assert res["passed"] is True, f"{tgt} failed: {res}"
        assert res["l4"]["mismatches"] == [], f"{tgt} mismatch: {res}"


def test_new_transformer_and_vae_merge_layers_pass_l5_and_keras_flax() -> None:
    llm_vae_graph = {
        "nodes": [
            _node("in1", "input_sequence", 0, {"seq_len": 16, "embed_dim": 32, "is_token_ids": True}),
            _node("emb", "embedding", 120, {"num_embeddings": 128, "embedding_dim": 32}),
            _node("rp", "rope", 240, {"max_len": 64}),
            _node("sw", "swiglu", 360, {"hidden_dim": 64}),
            _node("lv", "linear", 480, {"out_features": 32}),
            _node("vae", "vae_reparameterize", 600),
            _node("sub", "subtract", 720),
            _node("mm", "mean_merge", 840),
            _node("head", "head_text_classification", 960, {"num_classes": 4, "pooling": "mean"}),
        ],
        "edges": [
            _edge("e1", "in1", "emb"),
            _edge("e2", "emb", "rp"),
            _edge("e3", "rp", "sw"),
            _edge("e4", "sw", "lv"),
            _edge("e5", "sw", "vae", "in"),
            _edge("e6", "lv", "vae", "logvar"),
            _edge("e7", "vae", "sub", "a"),
            _edge("e8", "sw", "sub", "b"),
            _edge("e9", "sub", "mm", "a"),
            _edge("e10", "vae", "mm", "b"),
            _edge("e11", "mm", "head"),
        ],
        "frames": [],
    }
    eval_res = IncrementalShapeEngine().evaluate(llm_vae_graph)
    assert eval_res["valid"] is True, eval_res["issues"]

    l5 = run_validation_ladder(llm_vae_graph, None, max_tier="L5", target="pytorch")
    assert l5["passed"] is True, l5
    assert l5["l3"]["predicted_params"] == l5["l3"]["actual_params"]
    assert l5["l4"]["mismatches"] == []

    for tgt in ("keras", "flax"):
        res = run_validation_ladder(llm_vae_graph, None, max_tier="L4", target=tgt)
        assert res["passed"] is True, f"{tgt} failed: {res}"
        assert res["l4"]["mismatches"] == [], f"{tgt} mismatch: {res}"


def test_new_audio_layers_pass_l5_and_keras_flax() -> None:
    audio_graph = {
        "nodes": [
            _node("in1", "input_audio", 0, {"channels": 1, "length": 1600}),
            _node("c1", "conv1d", 120, {"out_channels": 8, "kernel_size": 5, "stride": 2, "padding": 2}),
            _node("inorm", "instance_norm1d", 240, {"affine": True}),
            _node("ap1", "adaptive_avg_pool1d", 360, {"output_size": 400}),
            _node("mel", "mel_spectrogram", 480, {"n_fft": 64, "hop_length": 32, "n_mels": 16}),
            _node("gmp1", "global_max_pool1d", 600, {"flatten_out": True}),
            _node("gap1", "global_avg_pool1d", 600, {"flatten_out": True}),
            _node("mrg", "mean_merge", 720),
            _node("ahead", "head_audio_classification", 840, {"num_classes": 6}),
            _node("g2", "global_avg_pool2d", 600, {"flatten_out": True}),
        ],
        "edges": [
            _edge("e1", "in1", "c1"),
            _edge("e2", "c1", "inorm"),
            _edge("e3", "inorm", "ap1"),
            _edge("e4", "ap1", "gmp1"),
            _edge("e5", "ap1", "gap1"),
            _edge("e6", "gmp1", "mrg", "a"),
            _edge("e7", "gap1", "mrg", "b"),
            _edge("e8", "mrg", "ahead"),
        ],
        "frames": [],
    }
    # Test pure 1D audio branch -> Audio Classifier Head
    g1d = {
        "nodes": [n for n in audio_graph["nodes"] if n["id"] not in ("mel", "g2")],
        "edges": audio_graph["edges"],
        "frames": [],
    }
    l5_1d = run_validation_ladder(g1d, None, max_tier="L5", target="pytorch")
    assert l5_1d["passed"] is True, l5_1d
    assert l5_1d["l3"]["predicted_params"] == l5_1d["l3"]["actual_params"]

    # Test MelSpectrogram waveform -> 2D spectrogram -> GlobalAvgPool2d -> Audio Classifier Head
    g_mel = {
        "nodes": [
            _node("in1", "input_audio", 0, {"channels": 1, "length": 1600}),
            _node("mel", "mel_spectrogram", 120, {"n_fft": 64, "hop_length": 32, "n_mels": 16}),
            _node("c2", "conv2d", 240, {"out_channels": 8, "kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]}),
            _node("g2", "global_avg_pool2d", 360, {"flatten_out": True}),
            _node("ahead", "head_audio_classification", 480, {"num_classes": 6}),
        ],
        "edges": [
            _edge("e1", "in1", "mel"),
            _edge("e2", "mel", "c2"),
            _edge("e3", "c2", "g2"),
            _edge("e4", "g2", "ahead"),
        ],
        "frames": [],
    }
    l5_mel = run_validation_ladder(g_mel, None, max_tier="L5", target="pytorch")
    assert l5_mel["passed"] is True, l5_mel
    assert l5_mel["l3"]["predicted_params"] == l5_mel["l3"]["actual_params"]
    assert l5_mel["l4"]["mismatches"] == []

    for tgt in ("keras", "flax"):
        res_1d = run_validation_ladder(g1d, None, max_tier="L4", target=tgt)
        assert res_1d["passed"] is True, f"{tgt} audio 1d failed: {res_1d}"
        res_mel = run_validation_ladder(g_mel, None, max_tier="L4", target=tgt)
        assert res_mel["passed"] is True, f"{tgt} audio mel failed: {res_mel}"
        assert emit_target_module(g_mel, target=tgt)["code"]
