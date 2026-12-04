from __future__ import annotations

import json
from typing import Any

from .datasets import _adapt_graph_to_profile, dataset_profile_to_draft
from .engine import IncrementalShapeEngine
from .templates import TEMPLATES, build_task_card

_BASELINE_RATIONALES: dict[str, str] = {
    "vgg_lite": "Fast CPU/GPU compact ConvNet; learns reliably on small & medium image datasets.",
    "groupnorm_cnn": "Batch-size independent GroupNorm + GELU ConvNet; resilient on imbalanced classes.",
    "resnet_block": "Residual skip CNN backbone; preserves gradient flow in deeper visual tasks.",
    "mobilenet_sep": "Lightweight depthwise-separable CNN minimizing FLOPs and VRAM footprint.",
    "multi_branch_concat": "Dual 3x3 + 5x5 multi-scale CNN fusion.",
    "vit_tiny": "Patch-embedded Vision Transformer; higher capacity for large vision sets.",
    "bilstm_text": "Bidirectional LSTM + LayerNorm; strong CPU/GPU baseline for text classification.",
    "gru_text": "Compact GRU sequence encoder with low memory overhead.",
    "transformer_block": "Self-attention Transformer encoder with residual FFN.",
    "causal_lm_classifier": "RMSNorm causal attention decoder head.",
    "tabular_mlp": "Balanced Linear + BatchNorm1d + SiLU + Dropout classifier.",
    "tabular_resmlp": "Highway skip-connected Residual MLP for structured features.",
    "tabular_regressor": "ELU MLP continuous regressor predicting scalar targets.",
    "tabular_gated_fusion": "Dual-branch sigmoid-gated MLP for nonlinear feature interactions.",
    "seg_conv_transpose": "Encoder-decoder Conv2d + ConvTranspose2d trained with CE + Dice for pixel segmentation.",
    "pixel_shuffle_sr": "Sub-pixel PixelShuffle segmentation decoder preserving high-frequency boundaries.",
    "detection_head_cnn": "Multi-stride Conv2d backbone with dense anchor box predictor trained with CIoU + CE.",
    "audio_mel_cnn": "Log-Mel Spectrogram front-end + 2D ConvNet + Audio Classifier Head (P8 end-to-end).",
    "audio_conv1d": "1D temporal ConvNet operating directly on raw audio waveforms.",
}


def suggest_baselines(
    task_card: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Recommend ranked starter baselines matching Task Card & Dataset Profile (PRD FR-M05-08)."""
    if profile is not None:
        draft = dataset_profile_to_draft(profile)
        tc = build_task_card(draft)
    else:
        tc = task_card
        draft = None

    target_task = (tc or {}).get("task", "image_classification")
    sample_count = ((profile or {}).get("counts") or {}).get("train", 100)

    engine = IncrementalShapeEngine()
    candidates: list[dict[str, Any]] = []

    priority_order = {
        "image_classification": ["vgg_lite", "groupnorm_cnn", "resnet_block", "mobilenet_sep", "vit_tiny"],
        "text_classification": ["bilstm_text", "gru_text", "transformer_block", "causal_lm_classifier"],
        "tabular_classification": ["tabular_mlp", "tabular_resmlp"],
        "tabular_regression": ["tabular_regressor", "tabular_gated_fusion"],
        "time_series_classification": ["bilstm_text", "gru_text", "transformer_block"],
        "time_series_regression": ["tabular_regressor", "tabular_mlp"],
        "semantic_segmentation": ["seg_conv_transpose", "pixel_shuffle_sr"],
        "object_detection": ["detection_head_cnn"],
        "audio_classification": ["audio_mel_cnn", "audio_conv1d"],
        "multimodal_classification": ["tabular_gated_fusion", "vgg_lite"],
    }.get(target_task, [])

    ordered_ids = list(priority_order) + [tid for tid in TEMPLATES if tid not in priority_order]
    for tid in ordered_ids:
        tpl = TEMPLATES[tid]
        tpl_draft = tpl["dataset_draft"]
        if tpl_draft["task"] != target_task and tid not in priority_order:
            continue

        graph = json.loads(json.dumps(tpl["graph"]))
        if profile is not None:
            graph, _fixes = _adapt_graph_to_profile(graph, profile)
        elif tc is not None:
            synthetic_prof = {
                "modality": tc["modality"],
                "task": tc["task"],
                "input": {"shape": tc["locked_input_shape"], "layout": tc["locked_input_layout"]},
                "classes": {"num": tc["num_classes"]},
            }
            graph, _fixes = _adapt_graph_to_profile(graph, synthetic_prof)

        ev = engine.evaluate(graph, tc)
        if not ev["valid"]:
            continue

        rank_bonus = (10 - priority_order.index(tid)) * 10 if tid in priority_order else 0
        # Penalize very large models slightly when train set is tiny (< 200 samples)
        param_penalty = 8.0 if (sample_count < 200 and ev["total_params"] > 1_000_000) else 0.0
        score = round(80.0 + rank_bonus - param_penalty, 1)

        candidates.append({
            "template_id": tid,
            "name": tpl["name"],
            "description": tpl["description"],
            "rationale": _BASELINE_RATIONALES.get(tid, tpl["description"]),
            "score": score,
            "node_count": len(graph["nodes"]),
            "total_params": ev["total_params"],
            "total_flops": ev["total_flops"],
            "l1_valid": ev["valid"],
            "graph": graph,
            "dataset_draft": draft or tpl_draft,
        })

    candidates.sort(key=lambda item: -item["score"])
    return candidates[:4]
