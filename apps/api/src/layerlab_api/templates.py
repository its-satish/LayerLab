from __future__ import annotations

from typing import Any


def _task_card_for_draft(draft: dict[str, Any] | None) -> dict[str, Any] | None:
    if draft is None:
        return None
    presets = {
        "image_classification": ("head_image_classification", ["cross_entropy", "focal_loss"], ["accuracy", "top5_accuracy", "macro_f1", "ece"]),
        "text_classification": ("head_text_classification", ["cross_entropy", "focal_loss"], ["accuracy", "macro_f1", "ece"]),
        "tabular_classification": ("head_tabular_classification", ["cross_entropy"], ["accuracy", "macro_f1", "ece"]),
        "tabular_regression": ("head_tabular_regression", ["mse", "huber"], ["rmse", "mae", "r2"]),
        "object_detection": ("head_detection_box", ["ciou_plus_ce"], ["map_50", "map_50_95"]),
        "semantic_segmentation": ("head_segmentation_mask", ["ce_plus_dice"], ["miou", "dice"]),
        "audio_classification": ("head_image_classification", ["cross_entropy"], ["accuracy", "macro_f1"]),
    }
    task = draft["task"]
    head, losses, metrics = presets[task]
    return {
        "task": task,
        "modality": draft["modality"],
        "required_head": head,
        "num_classes": 1 if task == "tabular_regression" else draft["num_classes"],
        "losses": losses,
        "metrics": metrics,
        "locked_input_shape": draft["input_shape"],
        "locked_input_layout": draft["input_layout"],
    }


def build_task_card(draft: dict[str, Any] | None) -> dict[str, Any] | None:
    return _task_card_for_draft(draft)


def _node(nid: str, cid: str, x: float, y: float, params: dict[str, Any], label: str | None = None, z: float = 0.0) -> dict[str, Any]:
    return {
        "id": nid,
        "label": label,
        "catalog_id": cid,
        "catalog_version": "1.0.0",
        "arch_params": params,
        "train_attrs": {},
        "derived_params": [],
        "locked_by": None,
        "frozen": False,
        "pinned_shape": None,
        "position": {"x": x, "y": y, "z": z},
        "notes": "",
    }


def _edge(eid: str, fn: str, fp: str, tn: str, tp: str) -> dict[str, Any]:
    return {"id": eid, "from_node": fn, "from_port": fp, "to_node": tn, "to_port": tp}


TEMPLATES: dict[str, dict[str, Any]] = {
    "resnet_block": {
        "id": "resnet_block",
        "name": "ResNet Residual Vision Classifier",
        "description": "Image stem + 2-conv Residual Skip block + GlobalAvgPool2d + Classifier Head (224x224 RGB, 10 classes).",
        "dataset_draft": {
            "dataset_id": "draft_vision_10",
            "name": "Vision 10-Class Draft",
            "modality": "image",
            "task": "image_classification",
            "input_layout": "NCHW",
            "input_shape": ["B", 3, 224, 224],
            "num_classes": 10,
            "class_names": [f"class_{i}" for i in range(10)],
            "split_strategy": "stratified",
            "split_ratios": [0.7, 0.15, 0.15],
            "is_provisional": True,
        },
        "graph": {
            "nodes": [
                _node("in_1", "input_image", 40, 180, {"channels": 3, "height": 224, "width": 224}, "RGB Input"),
                _node("stem_conv", "conv2d", 280, 180, {"out_channels": 64, "kernel_size": [7, 7], "stride": [2, 2], "padding": [3, 3]}, "Stem Conv 7x7"),
                _node("stem_bn", "batch_norm2d", 520, 180, {}, "Stem BN"),
                _node("stem_relu", "relu", 740, 180, {}, "Stem ReLU"),
                _node("stem_pool", "max_pool2d", 950, 180, {"kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "Stem Pool"),
                _node("res_c1", "conv2d", 1180, 80, {"out_channels": 64, "kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]}, "Res Conv 1"),
                _node("res_bn1", "batch_norm2d", 1410, 80, {}, "Res BN 1"),
                _node("res_relu1", "relu", 1630, 80, {}, "Res ReLU"),
                _node("res_c2", "conv2d", 1840, 80, {"out_channels": 64, "kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]}, "Res Conv 2"),
                _node("res_bn2", "batch_norm2d", 2070, 80, {}, "Res BN 2"),
                _node("res_add", "residual_add", 2300, 180, {}, "Skip Add"),
                _node("res_out_relu", "relu", 2520, 180, {}, "Post-Skip ReLU"),
                _node("gap", "global_avg_pool2d", 2740, 180, {"flatten_out": True}, "Global Avg Pool"),
                _node("head", "head_image_classification", 2980, 180, {"num_classes": 10}, "10-Class Head"),
            ],
            "edges": [
                _edge("e1", "in_1", "out", "stem_conv", "in"),
                _edge("e2", "stem_conv", "out", "stem_bn", "in"),
                _edge("e3", "stem_bn", "out", "stem_relu", "in"),
                _edge("e4", "stem_relu", "out", "stem_pool", "in"),
                _edge("e5", "stem_pool", "out", "res_c1", "in"),
                _edge("e6", "res_c1", "out", "res_bn1", "in"),
                _edge("e7", "res_bn1", "out", "res_relu1", "in"),
                _edge("e8", "res_relu1", "out", "res_c2", "in"),
                _edge("e9", "res_c2", "out", "res_bn2", "in"),
                _edge("e10", "res_bn2", "out", "res_add", "main"),
                _edge("e11", "stem_pool", "out", "res_add", "skip"),
                _edge("e12", "res_add", "out", "res_out_relu", "in"),
                _edge("e13", "res_out_relu", "out", "gap", "in"),
                _edge("e14", "gap", "out", "head", "in"),
            ],
            "frames": [
                {"id": "f_res", "title": "Residual Block", "node_ids": ["res_c1", "res_bn1", "res_relu1", "res_c2", "res_bn2", "res_add"], "collapsed": False, "color": "#38BDF8"}
            ],
        },
    },
    "transformer_block": {
        "id": "transformer_block",
        "name": "Transformer Encoder Classifier",
        "description": "Token Embedding + Learned PosEmbed + Pre-LN Self-Attention + Residual FFN + Sequence Head.",
        "dataset_draft": {
            "dataset_id": "draft_text_4",
            "name": "Text 4-Class Draft",
            "modality": "text",
            "task": "text_classification",
            "input_layout": "BTD",
            "input_shape": ["B", 128],
            "num_classes": 4,
            "class_names": ["world", "sports", "business", "tech"],
            "split_strategy": "stratified",
            "split_ratios": [0.7, 0.15, 0.15],
            "is_provisional": True,
        },
        "graph": {
            "nodes": [
                _node("tok_in", "input_sequence", 40, 180, {"seq_len": 128, "is_token_ids": True}, "Token IDs"),
                _node("emb", "embedding", 270, 180, {"num_embeddings": 30522, "embedding_dim": 256}, "Token Emb"),
                _node("pos", "pos_encoding_learned", 500, 180, {"max_len": 512}, "Pos Embed"),
                _node("ln1", "layer_norm", 730, 80, {}, "Pre-LN 1"),
                _node("attn", "multihead_attention", 960, 80, {"num_heads": 8, "dropout": 0.1}, "MHA (8h)"),
                _node("add1", "residual_add", 1200, 180, {}, "Attn Residual"),
                _node("ln2", "layer_norm", 1430, 80, {}, "Pre-LN 2"),
                _node("ffn1", "linear", 1660, 80, {"out_features": 1024}, "FFN Up"),
                _node("gelu", "gelu", 1880, 80, {}, "GELU"),
                _node("ffn2", "linear", 2100, 80, {"out_features": 256}, "FFN Down"),
                _node("add2", "residual_add", 2340, 180, {}, "FFN Residual"),
                _node("head", "head_text_classification", 2580, 180, {"num_classes": 4, "pooling": "cls"}, "4-Class Head"),
            ],
            "edges": [
                _edge("e1", "tok_in", "out", "emb", "in"),
                _edge("e2", "emb", "out", "pos", "in"),
                _edge("e3", "pos", "out", "ln1", "in"),
                _edge("e4", "ln1", "out", "attn", "query"),
                _edge("e5", "attn", "out", "add1", "main"),
                _edge("e6", "pos", "out", "add1", "skip"),
                _edge("e7", "add1", "out", "ln2", "in"),
                _edge("e8", "ln2", "out", "ffn1", "in"),
                _edge("e9", "ffn1", "out", "gelu", "in"),
                _edge("e10", "gelu", "out", "ffn2", "in"),
                _edge("e11", "ffn2", "out", "add2", "main"),
                _edge("e12", "add1", "out", "add2", "skip"),
                _edge("e13", "add2", "out", "head", "in"),
            ],
            "frames": [
                {"id": "f_enc", "title": "Transformer Block", "node_ids": ["ln1", "attn", "add1", "ln2", "ffn1", "gelu", "ffn2", "add2"], "collapsed": False, "color": "#F472B6"}
            ],
        },
    },
    "tabular_mlp": {
        "id": "tabular_mlp",
        "name": "Tabular MLP Classifier",
        "description": "Clean 2-layer tabular residual-free MLP with BatchNorm1d, SiLU, Dropout, and Classifier Head.",
        "dataset_draft": {
            "dataset_id": "draft_tab_2",
            "name": "Tabular Binary Draft",
            "modality": "tabular",
            "task": "tabular_classification",
            "input_layout": "BD",
            "input_shape": ["B", 32],
            "num_classes": 2,
            "class_names": ["negative", "positive"],
            "split_strategy": "stratified",
            "split_ratios": [0.7, 0.15, 0.15],
            "is_provisional": True,
        },
        "graph": {
            "nodes": [
                _node("tab_in", "input_tabular", 60, 180, {"num_features": 32}, "32 Features"),
                _node("fc1", "linear", 300, 180, {"out_features": 128}, "Dense 128"),
                _node("bn1", "batch_norm1d", 540, 180, {}, "BN 1D"),
                _node("act1", "silu", 760, 180, {}, "SiLU"),
                _node("drop1", "dropout", 980, 180, {"p": 0.15}, "Dropout"),
                _node("fc2", "linear", 1200, 180, {"out_features": 64}, "Dense 64"),
                _node("act2", "silu", 1420, 180, {}, "SiLU"),
                _node("head", "head_tabular_classification", 1640, 180, {"num_classes": 2}, "Binary Head"),
            ],
            "edges": [
                _edge("e1", "tab_in", "out", "fc1", "in"),
                _edge("e2", "fc1", "out", "bn1", "in"),
                _edge("e3", "bn1", "out", "act1", "in"),
                _edge("e4", "act1", "out", "drop1", "in"),
                _edge("e5", "drop1", "out", "fc2", "in"),
                _edge("e6", "fc2", "out", "act2", "in"),
                _edge("e7", "act2", "out", "head", "in"),
            ],
            "frames": [],
        },
    },
}
