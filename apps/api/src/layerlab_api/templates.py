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
        "time_series_classification": ("head_text_classification", ["cross_entropy", "focal_loss"], ["accuracy", "macro_f1", "ece"]),
        "time_series_regression": ("head_tabular_regression", ["mse", "huber"], ["rmse", "mae", "r2"]),
        "object_detection": ("head_detection_box", ["ciou_plus_ce"], ["map_50", "map_50_95"]),
        "semantic_segmentation": ("head_segmentation_mask", ["ce_plus_dice"], ["miou", "dice"]),
        "audio_classification": ("head_image_classification", ["cross_entropy"], ["accuracy", "macro_f1"]),
        "multimodal_classification": ("head_tabular_classification", ["cross_entropy", "focal_loss"], ["accuracy", "macro_f1", "ece"]),
    }
    task = draft["task"]
    head, losses, metrics = presets[task]
    return {
        "task": task,
        "modality": draft["modality"],
        "required_head": head,
        "num_classes": 1 if "regression" in task else draft["num_classes"],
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


def _chain_template(
    tid: str,
    name: str,
    description: str,
    draft: dict[str, Any],
    specs: list[tuple[str, str, dict[str, Any], str]],
) -> dict[str, Any]:
    nodes = [_node(nid, cid, 40 + i * 230, 180, params, label) for i, (nid, cid, params, label) in enumerate(specs)]
    edges = [_edge(f"e{i}", specs[i - 1][0], "out", specs[i][0], "in") for i in range(1, len(specs))]
    return {"id": tid, "name": name, "description": description, "dataset_draft": draft, "graph": {"nodes": nodes, "edges": edges, "frames": []}}


def _draft(
    did: str,
    name: str,
    modality: str,
    task: str,
    layout: str,
    shape: list[int | str],
    num_classes: int,
    strategy: str = "stratified",
) -> dict[str, Any]:
    return {
        "dataset_id": did,
        "name": name,
        "modality": modality,
        "task": task,
        "input_layout": layout,
        "input_shape": shape,
        "num_classes": num_classes,
        "class_names": [f"class_{i}" for i in range(num_classes)],
        "split_strategy": strategy,
        "split_ratios": [0.7, 0.15, 0.15],
        "is_provisional": True,
    }


def _vision_draft(num_classes: int = 10, size: int = 224) -> dict[str, Any]:
    return _draft(f"draft_vis_{num_classes}_{size}", f"Vision {num_classes}c ({size}px)", "image", "image_classification", "NCHW", ["B", 3, size, size], num_classes)


def _text_draft(num_classes: int = 4, seq_len: int = 128) -> dict[str, Any]:
    return _draft(f"draft_txt_{num_classes}_{seq_len}", f"Text {num_classes}c (T={seq_len})", "text", "text_classification", "BTD", ["B", seq_len], num_classes)


def _tab_draft(features: int = 32, num_classes: int = 2, task: str = "tabular_classification") -> dict[str, Any]:
    return _draft(f"draft_tab_{features}_{task}", f"Tabular ({features}f)", "tabular", task, "BD", ["B", features], num_classes, "random")


def _audio_draft(num_classes: int = 10, length: int = 4000) -> dict[str, Any]:
    return _draft(f"draft_aud_{num_classes}_{length}", f"Audio {num_classes}c", "audio", "audio_classification", "BCL", ["B", 1, length], num_classes)


TEMPLATES: dict[str, dict[str, Any]] = {
    # 1. ResNet Residual Block
    "resnet_block": {
        "id": "resnet_block",
        "name": "ResNet Residual Vision Classifier",
        "description": "Image stem + 2-conv Residual Skip block + GlobalAvgPool2d + Classifier Head (224x224 RGB, 10 classes).",
        "dataset_draft": _vision_draft(10, 224),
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
    # 2. Transformer Encoder
    "transformer_block": {
        "id": "transformer_block",
        "name": "Transformer Encoder Classifier",
        "description": "Token Embedding + Learned PosEmbed + Pre-LN Self-Attention + Residual FFN + Sequence Head.",
        "dataset_draft": _text_draft(4, 128),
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
    # 3. Tabular MLP
    "tabular_mlp": _chain_template(
        "tabular_mlp",
        "Tabular MLP Classifier",
        "Clean 2-layer tabular MLP with BatchNorm1d, SiLU, Dropout, and Classifier Head.",
        _tab_draft(32, 2, "tabular_classification"),
        [
            ("tab_in", "input_tabular", {"num_features": 32}, "32 Features"),
            ("fc1", "linear", {"out_features": 128}, "Dense 128"),
            ("bn1", "batch_norm1d", {}, "BN 1D"),
            ("act1", "silu", {}, "SiLU"),
            ("drop1", "dropout", {"p": 0.15}, "Dropout"),
            ("fc2", "linear", {"out_features": 64}, "Dense 64"),
            ("act2", "silu", {}, "SiLU"),
            ("head", "head_tabular_classification", {"num_classes": 2}, "Binary Head"),
        ],
    ),
    # 4. Vision VGG-Lite
    "vgg_lite": _chain_template(
        "vgg_lite",
        "VGG-Lite ConvNet",
        "Double-conv blocks with MaxPool downsampling and dense classification head (64x64).",
        _vision_draft(10, 64),
        [
            ("in1", "input_image", {"channels": 3, "height": 64, "width": 64}, "Image 64px"),
            ("c1", "conv2d", {"out_channels": 32, "kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]}, "Conv 32"),
            ("r1", "relu", {}, "ReLU 1"),
            ("p1", "max_pool2d", {"kernel_size": [2, 2], "stride": [2, 2], "padding": [0, 0]}, "Pool /2"),
            ("c2", "conv2d", {"out_channels": 64, "kernel_size": [3, 3], "stride": [1, 1], "padding": [1, 1]}, "Conv 64"),
            ("r2", "relu", {}, "ReLU 2"),
            ("gap", "global_avg_pool2d", {"flatten_out": True}, "GAP"),
            ("head", "head_image_classification", {"num_classes": 10}, "Head"),
        ],
    ),
    # 5. Depthwise Separable MobileNet Stem
    "mobilenet_sep": _chain_template(
        "mobilenet_sep",
        "MobileNet Depthwise Separable CNN",
        "Lightweight separable convolutions with BatchNorm and SiLU for edge vision.",
        _vision_draft(10, 128),
        [
            ("in1", "input_image", {"channels": 3, "height": 128, "width": 128}, "Image 128px"),
            ("stem", "conv2d", {"out_channels": 32, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "Stem 32"),
            ("bn1", "batch_norm2d", {}, "BN 1"),
            ("s1", "silu", {}, "SiLU 1"),
            ("sep1", "separable_conv2d", {"out_channels": 64, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "SepConv 64"),
            ("bn2", "batch_norm2d", {}, "BN 2"),
            ("sep2", "separable_conv2d", {"out_channels": 128, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "SepConv 128"),
            ("gap", "global_avg_pool2d", {"flatten_out": True}, "GAP"),
            ("head", "head_image_classification", {"num_classes": 10}, "Head"),
        ],
    ),
    # 6. ViT Tiny Patch Classifier
    "vit_tiny": _chain_template(
        "vit_tiny",
        "Vision Transformer (ViT-Tiny)",
        "PatchEmbed 16x16 + [CLS] token + Sinusoidal PosEnc + Self-Attention + Spatial Pool + Image Head.",
        _vision_draft(10, 224),
        [
            ("in1", "input_image", {"channels": 3, "height": 224, "width": 224}, "RGB 224px"),
            ("patch", "patch_embed", {"patch_size": 16, "embed_dim": 192}, "Patch 16x16"),
            ("cls", "cls_token_prepend", {}, "[CLS] Token"),
            ("pos", "pos_encoding_sinusoidal", {"max_len": 512}, "Sinusoidal Pos"),
            ("ln1", "layer_norm", {}, "LN Pre"),
            ("attn", "self_attention", {"num_heads": 4, "dropout": 0.1}, "Self-Attn 4h"),
            ("ln2", "layer_norm", {}, "LN Post"),
            ("tr", "transpose", {"dim0": 1, "dim1": 2}, "Transpose BDT"),
            ("unsq", "unsqueeze", {"dim": 3}, "Expand 4D"),
            ("gap", "global_avg_pool2d", {"flatten_out": True}, "Pool Tokens"),
            ("head", "head_image_classification", {"num_classes": 10}, "ViT Image Head"),
        ],
    ),
    # 7. GroupNorm ConvNet
    "groupnorm_cnn": _chain_template(
        "groupnorm_cnn",
        "GroupNorm Small-Batch CNN",
        "Batch-size invariant CNN using GroupNorm(8) and GELU activations.",
        _vision_draft(5, 96),
        [
            ("in1", "input_image", {"channels": 3, "height": 96, "width": 96}, "Image 96px"),
            ("c1", "conv2d", {"out_channels": 32, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "Conv 32"),
            ("gn1", "group_norm", {"num_groups": 8}, "GroupNorm 8"),
            ("g1", "gelu", {}, "GELU"),
            ("c2", "conv2d", {"out_channels": 64, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "Conv 64"),
            ("gn2", "group_norm", {"num_groups": 8}, "GroupNorm 8"),
            ("gap", "global_avg_pool2d", {"flatten_out": True}, "GAP"),
            ("head", "head_image_classification", {"num_classes": 5}, "5-Class Head"),
        ],
    ),
    # 8. Semantic Segmentation UNet-Encoder-Decoder
    "seg_conv_transpose": _chain_template(
        "seg_conv_transpose",
        "Segmentation Encoder-Decoder (ConvTranspose2d)",
        "Downsampling Conv stem followed by ConvTranspose2d upsampling + Pixel Mask Head.",
        _draft("draft_seg_4", "Segmentation 4-Class", "image", "semantic_segmentation", "NCHW", ["B", 3, 64, 64], 4),
        [
            ("in1", "input_image", {"channels": 3, "height": 64, "width": 64}, "Image 64px"),
            ("enc1", "conv2d", {"out_channels": 32, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "Down /2"),
            ("r1", "relu", {}, "ReLU"),
            ("dec1", "conv_transpose2d", {"out_channels": 32, "kernel_size": [2, 2], "stride": [2, 2], "padding": [0, 0]}, "Up x2"),
            ("r2", "relu", {}, "ReLU"),
            ("head", "head_segmentation_mask", {"num_classes": 4}, "Mask Head"),
        ],
    ),
    # 9. PixelShuffle Super-Resolution Classifier
    "pixel_shuffle_sr": _chain_template(
        "pixel_shuffle_sr",
        "PixelShuffle Upscaler + Segmentation",
        "Sub-pixel convolution (PixelShuffle r=2) restoring spatial detail before mask prediction.",
        _draft("draft_ps_3", "PixelShuffle 3-Class", "image", "semantic_segmentation", "NCHW", ["B", 3, 32, 32], 3),
        [
            ("in1", "input_image", {"channels": 3, "height": 32, "width": 32}, "Image 32px"),
            ("c1", "conv2d", {"out_channels": 32, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "Compress"),
            ("ps", "pixel_shuffle", {"upscale_factor": 2}, "PixelShuffle x2"),
            ("mish", "mish", {}, "Mish"),
            ("head", "head_segmentation_mask", {"num_classes": 3}, "3-Class Mask"),
        ],
    ),
    # 10. Object Detection Head Backbone
    "detection_head_cnn": _chain_template(
        "detection_head_cnn",
        "Dense Anchor Detector Backbone",
        "Multi-stride Conv2d feature extractor feeding a dense anchor box + class predictor.",
        _draft("draft_det_6", "Detection 6-Class", "image", "object_detection", "NCHW", ["B", 3, 128, 128], 6),
        [
            ("in1", "input_image", {"channels": 3, "height": 128, "width": 128}, "Image 128px"),
            ("c1", "conv2d", {"out_channels": 32, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "Stride 2"),
            ("bn1", "batch_norm2d", {}, "BN 1"),
            ("act1", "leaky_relu", {"negative_slope": 0.1}, "LeakyReLU"),
            ("c2", "conv2d", {"out_channels": 64, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "Stride 4"),
            ("head", "head_detection_box", {"num_classes": 6, "num_anchors": 3}, "Anchor Head"),
        ],
    ),
    # 11. Hybrid CNN-to-Transformer Vision Bridge
    "hybrid_cnn_vit": _chain_template(
        "hybrid_cnn_vit",
        "Hybrid CNN + Attention Bridge",
        "Conv2d stem flattened via Spatial-to-Sequence into RMSNorm + Self-Attention + Pooled Image Head.",
        _vision_draft(8, 64),
        [
            ("in1", "input_image", {"channels": 3, "height": 64, "width": 64}, "Image 64px"),
            ("c1", "conv2d", {"out_channels": 64, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "Stem Conv"),
            ("p1", "max_pool2d", {"kernel_size": [2, 2], "stride": [2, 2], "padding": [0, 0]}, "Pool"),
            ("seq", "view_sequence", {}, "To BTD Sequence"),
            ("rms", "rms_norm", {}, "RMSNorm"),
            ("attn", "self_attention", {"num_heads": 4, "dropout": 0.0}, "Attention"),
            ("tr", "transpose", {"dim0": 1, "dim1": 2}, "Transpose BDT"),
            ("unsq", "unsqueeze", {"dim": 3}, "Expand 4D"),
            ("gap", "global_avg_pool2d", {"flatten_out": True}, "Pool Tokens"),
            ("head", "head_image_classification", {"num_classes": 8}, "Image Head"),
        ],
    ),
    # 12. Bidirectional LSTM Sequence Classifier
    "bilstm_text": _chain_template(
        "bilstm_text",
        "BiLSTM Text Classifier",
        "Token Embedding + Bidirectional LSTM + LayerNorm + Mean-Pool Sequence Head.",
        _text_draft(5, 64),
        [
            ("in1", "input_sequence", {"seq_len": 64, "is_token_ids": True}, "Tokens"),
            ("emb", "embedding", {"num_embeddings": 10000, "embedding_dim": 64}, "Embed 64"),
            ("lstm", "lstm", {"hidden_size": 64, "bidirectional": True}, "BiLSTM 128"),
            ("ln", "layer_norm", {}, "LayerNorm"),
            ("head", "head_text_classification", {"num_classes": 5, "pooling": "mean"}, "5-Class Head"),
        ],
    ),
    # 13. GRU Sequence Classifier
    "gru_text": _chain_template(
        "gru_text",
        "GRU Sequence Encoder",
        "Compact GRU sequence classifier with Sinusoidal position features and last-token pooling.",
        _text_draft(3, 64),
        [
            ("in1", "input_sequence", {"seq_len": 64, "is_token_ids": True}, "Tokens"),
            ("emb", "embedding", {"num_embeddings": 8000, "embedding_dim": 96}, "Embed 96"),
            ("pos", "pos_encoding_sinusoidal", {"max_len": 256}, "Pos Enc"),
            ("gru", "gru", {"hidden_size": 96}, "GRU 96"),
            ("head", "head_text_classification", {"num_classes": 3, "pooling": "last"}, "Last-Token Head"),
        ],
    ),
    # 14. Causal Self-Attention GPT-style Decoder Block
    "causal_lm_classifier": _chain_template(
        "causal_lm_classifier",
        "Causal RMSNorm Decoder Head",
        "RMSNorm + Causal Self-Attention + Linear FFN with Last-Token pooling.",
        _text_draft(6, 96),
        [
            ("in1", "input_sequence", {"seq_len": 96, "is_token_ids": True}, "Tokens"),
            ("emb", "embedding", {"num_embeddings": 16000, "embedding_dim": 128}, "Embed 128"),
            ("rms", "rms_norm", {}, "RMSNorm"),
            ("attn", "self_attention", {"num_heads": 4, "causal": True}, "Causal Attn"),
            ("ffn", "linear", {"out_features": 256}, "Proj 256"),
            ("gelu", "gelu", {}, "GELU"),
            ("head", "head_text_classification", {"num_classes": 6, "pooling": "last"}, "6-Class Head"),
        ],
    ),
    # 15. Cross-Attention Dual-Stream Sequence Classifier
    "cross_attention_text": {
        "id": "cross_attention_text",
        "name": "Cross-Attention Dual Stream",
        "description": "Splits embedding into Query (LN) and Key/Value projection fused by CrossAttention.",
        "dataset_draft": _text_draft(4, 64),
        "graph": {
            "nodes": [
                _node("in1", "input_sequence", 40, 180, {"seq_len": 64, "is_token_ids": True}, "Tokens"),
                _node("emb", "embedding", 270, 180, {"num_embeddings": 8000, "embedding_dim": 128}, "Embed 128"),
                _node("q_ln", "layer_norm", 500, 90, {}, "Query LN"),
                _node("kv_proj", "linear", 500, 270, {"out_features": 128}, "KV Proj"),
                _node("xattn", "cross_attention", 760, 180, {"num_heads": 4}, "CrossAttn"),
                _node("head", "head_text_classification", 1000, 180, {"num_classes": 4, "pooling": "mean"}, "4-Class Head"),
            ],
            "edges": [
                _edge("e1", "in1", "out", "emb", "in"),
                _edge("e2", "emb", "out", "q_ln", "in"),
                _edge("e3", "emb", "out", "kv_proj", "in"),
                _edge("e4", "q_ln", "out", "xattn", "query"),
                _edge("e5", "kv_proj", "out", "xattn", "key_value"),
                _edge("e6", "xattn", "out", "head", "in"),
            ],
            "frames": [],
        },
    },
    # 16. Tabular Residual Highway Network
    "tabular_resmlp": {
        "id": "tabular_resmlp",
        "name": "Tabular Residual Highway MLP",
        "description": "Linear projection followed by skip-connected GELU residual block for tabular data.",
        "dataset_draft": _tab_draft(24, 4, "tabular_classification"),
        "graph": {
            "nodes": [
                _node("in1", "input_tabular", 40, 180, {"num_features": 24}, "24 Features"),
                _node("proj", "linear", 270, 180, {"out_features": 64}, "Proj 64"),
                _node("ln1", "layer_norm", 500, 80, {}, "LN"),
                _node("h1", "linear", 730, 80, {"out_features": 64}, "Hidden 64"),
                _node("act", "gelu", 950, 80, {}, "GELU"),
                _node("add", "residual_add", 1180, 180, {}, "Skip Add"),
                _node("head", "head_tabular_classification", 1410, 180, {"num_classes": 4}, "4-Class Head"),
            ],
            "edges": [
                _edge("e1", "in1", "out", "proj", "in"),
                _edge("e2", "proj", "out", "ln1", "in"),
                _edge("e3", "ln1", "out", "h1", "in"),
                _edge("e4", "h1", "out", "act", "in"),
                _edge("e5", "act", "out", "add", "main"),
                _edge("e6", "proj", "out", "add", "skip"),
                _edge("e7", "add", "out", "head", "in"),
            ],
            "frames": [],
        },
    },
    # 17. Tabular Continuous Regressor
    "tabular_regressor": _chain_template(
        "tabular_regressor",
        "Tabular Continuous Regressor",
        "SELU/ELU dense regression stack predicting a single continuous target.",
        _tab_draft(16, 1, "tabular_regression"),
        [
            ("in1", "input_tabular", {"num_features": 16}, "16 Features"),
            ("fc1", "linear", {"out_features": 64}, "Dense 64"),
            ("elu1", "elu", {}, "ELU"),
            ("fc2", "linear", {"out_features": 32}, "Dense 32"),
            ("elu2", "elu", {}, "ELU"),
            ("head", "head_tabular_regression", {"out_features": 1}, "Scalar Head"),
        ],
    ),
    # 18. Gated Tabular Feature Fusion
    "tabular_gated_fusion": {
        "id": "tabular_gated_fusion",
        "name": "Gated Feature Fusion MLP",
        "description": "Dual Linear branches combined via sigmoid GatedFusion before regression.",
        "dataset_draft": _tab_draft(20, 1, "tabular_regression"),
        "graph": {
            "nodes": [
                _node("in1", "input_tabular", 40, 180, {"num_features": 20}, "20 Features"),
                _node("val", "linear", 280, 90, {"out_features": 48}, "Value Branch"),
                _node("gate", "linear", 280, 270, {"out_features": 48}, "Gate Branch"),
                _node("fuse", "gated_fusion", 540, 180, {}, "Sigmoid Gate"),
                _node("head", "head_tabular_regression", 780, 180, {"out_features": 1}, "Regressor Head"),
            ],
            "edges": [
                _edge("e1", "in1", "out", "val", "in"),
                _edge("e2", "in1", "out", "gate", "in"),
                _edge("e3", "val", "out", "fuse", "a"),
                _edge("e4", "gate", "out", "fuse", "b"),
                _edge("e5", "fuse", "out", "head", "in"),
            ],
            "frames": [],
        },
    },
    # 19. 1D Audio ConvNet Classifier
    "audio_conv1d": _chain_template(
        "audio_conv1d",
        "Audio 1D Temporal ConvNet",
        "Multi-stage Conv1d + MaxPool1d waveform classifier.",
        _audio_draft(10, 4000),
        [
            ("in1", "input_audio", {"channels": 1, "length": 4000}, "Audio Waveform"),
            ("c1", "conv1d", {"out_channels": 16, "kernel_size": 7, "stride": 2, "padding": 3}, "Conv1d 16"),
            ("r1", "relu", {}, "ReLU 1"),
            ("p1", "max_pool1d", {"kernel_size": 4, "stride": 4}, "Pool /4"),
            ("c2", "conv1d", {"out_channels": 32, "kernel_size": 5, "stride": 2, "padding": 2}, "Conv1d 32"),
            ("p2", "avg_pool1d", {"kernel_size": 250, "stride": 250}, "Global Pool"),
            ("flat", "flatten", {"start_dim": 1, "end_dim": -1}, "Flatten"),
            ("head", "head_image_classification", {"num_classes": 10}, "10-Class Audio Head"),
        ],
    ),
    # 19b. MelSpectrogram 2D Audio CNN Classifier (P8)
    "audio_mel_cnn": _chain_template(
        "audio_mel_cnn",
        "Audio MelSpectrogram 2D CNN",
        "Converts 1D waveform BCL -> log-Mel spectrogram NCHW + Conv2d + Audio Classifier Head.",
        _audio_draft(3, 16000),
        [
            ("in1", "input_audio", {"channels": 1, "length": 16000}, "Audio Waveform"),
            ("mel", "mel_spectrogram", {"n_fft": 400, "hop_length": 160, "n_mels": 64, "sample_rate": 16000}, "MelSpectrogram"),
            ("c1", "conv2d", {"out_channels": 16, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "Conv2d 16"),
            ("bn1", "batch_norm2d", {}, "BN 1"),
            ("r1", "relu", {}, "ReLU 1"),
            ("c2", "conv2d", {"out_channels": 32, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "Conv2d 32"),
            ("gap", "global_avg_pool2d", {"flatten_out": True}, "Global Pool"),
            ("head", "head_audio_classification", {"num_classes": 3}, "Audio Head"),
        ],
    ),
    # 20. Dual-Branch Concat Vision Stem
    "multi_branch_concat": {
        "id": "multi_branch_concat",
        "name": "Inception Dual-Branch Concat CNN",
        "description": "Parallel 3x3 and 5x5 Conv2d branches concatenated along channel dimension.",
        "dataset_draft": _vision_draft(10, 64),
        "graph": {
            "nodes": [
                _node("in1", "input_image", 40, 180, {"channels": 3, "height": 64, "width": 64}, "Image 64px"),
                _node("b3", "conv2d", 280, 90, {"out_channels": 24, "kernel_size": [3, 3], "stride": [2, 2], "padding": [1, 1]}, "3x3 Branch"),
                _node("b5", "conv2d", 280, 270, {"out_channels": 24, "kernel_size": [5, 5], "stride": [2, 2], "padding": [2, 2]}, "5x5 Branch"),
                _node("cat", "concat", 540, 180, {"dim": 1}, "Channel Concat"),
                _node("bn", "batch_norm2d", 770, 180, {}, "Fused BN"),
                _node("act", "silu", 990, 180, {}, "SiLU"),
                _node("gap", "global_avg_pool2d", 1210, 180, {"flatten_out": True}, "GAP"),
                _node("head", "head_image_classification", 1440, 180, {"num_classes": 10}, "10-Class Head"),
            ],
            "edges": [
                _edge("e1", "in1", "out", "b3", "in"),
                _edge("e2", "in1", "out", "b5", "in"),
                _edge("e3", "b3", "out", "cat", "a"),
                _edge("e4", "b5", "out", "cat", "b"),
                _edge("e5", "cat", "out", "bn", "in"),
                _edge("e6", "bn", "out", "act", "in"),
                _edge("e7", "act", "out", "gap", "in"),
                _edge("e8", "gap", "out", "head", "in"),
            ],
            "frames": [],
        },
    },
}
