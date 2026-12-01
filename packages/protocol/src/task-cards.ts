import type { DatasetDraft, TaskCard, TaskKind } from "./types.js";

const TASK_CARD_PRESETS: Record<
  TaskKind,
  { required_head: string; losses: string[]; metrics: string[]; default_layout: "NCHW" | "BTD" | "BD" | "BCL" }
> = {
  image_classification: {
    required_head: "head_image_classification",
    losses: ["cross_entropy", "focal_loss"],
    metrics: ["accuracy", "top5_accuracy", "macro_f1", "micro_f1", "ece"],
    default_layout: "NCHW",
  },
  text_classification: {
    required_head: "head_text_classification",
    losses: ["cross_entropy", "focal_loss"],
    metrics: ["accuracy", "macro_f1", "ece"],
    default_layout: "BTD",
  },
  tabular_classification: {
    required_head: "head_tabular_classification",
    losses: ["cross_entropy"],
    metrics: ["accuracy", "macro_f1", "ece"],
    default_layout: "BD",
  },
  tabular_regression: {
    required_head: "head_tabular_regression",
    losses: ["mse", "huber"],
    metrics: ["rmse", "mae", "r2"],
    default_layout: "BD",
  },
  time_series_classification: {
    required_head: "head_text_classification",
    losses: ["cross_entropy", "focal_loss"],
    metrics: ["accuracy", "macro_f1", "ece"],
    default_layout: "BTD",
  },
  time_series_regression: {
    required_head: "head_tabular_regression",
    losses: ["mse", "huber"],
    metrics: ["rmse", "mae", "r2"],
    default_layout: "BTD",
  },
  object_detection: {
    required_head: "head_detection_box",
    losses: ["ciou_plus_ce"],
    metrics: ["map_50", "map_50_95"],
    default_layout: "NCHW",
  },
  semantic_segmentation: {
    required_head: "head_segmentation_mask",
    losses: ["ce_plus_dice"],
    metrics: ["miou", "dice"],
    default_layout: "NCHW",
  },
  audio_classification: {
    required_head: "head_image_classification",
    losses: ["cross_entropy"],
    metrics: ["accuracy", "macro_f1"],
    default_layout: "BCL",
  },
  multimodal_classification: {
    required_head: "head_tabular_classification",
    losses: ["cross_entropy", "focal_loss"],
    metrics: ["accuracy", "macro_f1", "ece"],
    default_layout: "BD",
  },
};

export function buildTaskCardFromDraft(draft: DatasetDraft): TaskCard {
  const preset = TASK_CARD_PRESETS[draft.task];
  return {
    task: draft.task,
    modality: draft.modality,
    required_head: preset.required_head,
    num_classes: draft.task.includes("regression") ? 1 : draft.num_classes,
    losses: preset.losses,
    metrics: preset.metrics,
    locked_input_shape: draft.input_shape,
    locked_input_layout: draft.input_layout ?? preset.default_layout,
  };
}
