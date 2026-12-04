from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PositionModel(BaseModel):
    x: float
    y: float
    z: float | None = None


class GraphNodeModel(BaseModel):
    id: str
    label: str | None = None
    catalog_id: str
    catalog_version: str = "1.0.0"
    arch_params: dict[str, Any] = Field(default_factory=dict)
    train_attrs: dict[str, Any] = Field(default_factory=dict)
    derived_params: list[str] = Field(default_factory=list)
    locked_by: str | None = None
    frozen: bool = False
    pinned_shape: list[int | str] | None = None
    provenance: dict[str, Any] | None = None
    position: PositionModel
    notes: str = ""


class GraphEdgeModel(BaseModel):
    id: str
    from_node: str
    from_port: str
    to_node: str
    to_port: str


class GraphFrameModel(BaseModel):
    id: str
    title: str
    node_ids: list[str]
    collapsed: bool = False
    color: str | None = None


class GraphDocumentModel(BaseModel):
    nodes: list[GraphNodeModel]
    edges: list[GraphEdgeModel]
    frames: list[GraphFrameModel] = Field(default_factory=list)
    viewport: dict[str, float] | None = None


ModalityLiteral = Literal["image", "text", "tabular", "audio", "multimodal"]
TaskKindLiteral = Literal[
    "image_classification",
    "text_classification",
    "tabular_regression",
    "tabular_classification",
    "time_series_classification",
    "time_series_regression",
    "object_detection",
    "semantic_segmentation",
    "audio_classification",
    "multimodal_classification",
]
SplitStrategyLiteral = Literal["stratified", "grouped", "temporal", "random", "preserve_source"]


class DatasetDraftModel(BaseModel):
    dataset_id: str = "ds_draft_1"
    name: str
    modality: ModalityLiteral
    task: TaskKindLiteral
    input_layout: Literal["NCHW", "BTD", "BD", "BCL", "ANY"]
    input_shape: list[int | str]
    num_classes: int = Field(default=10, ge=1)
    class_names: list[str] = Field(default_factory=list)
    split_strategy: SplitStrategyLiteral = "stratified"
    split_ratios: tuple[float, float, float] = (0.7, 0.15, 0.15)
    is_provisional: bool = True


class TaskCardModel(BaseModel):
    task: str
    modality: str
    required_head: str
    num_classes: int
    losses: list[str]
    metrics: list[str]
    locked_input_shape: list[int | str]
    locked_input_layout: str


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    template_id: str | None = None
    dataset_draft: DatasetDraftModel | None = None


class ProjectUpdateRequest(BaseModel):
    name: str | None = None
    dataset_draft: DatasetDraftModel | None = None


class DatasetUpdateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class VersionSnapshotRequest(BaseModel):
    note: str = "Manual snapshot"
    graph: GraphDocumentModel
    dataset_draft: DatasetDraftModel | None = None


class DraftAutosaveRequest(BaseModel):
    graph: GraphDocumentModel
    dataset_draft: DatasetDraftModel | None = None


class LoRAConfigModel(BaseModel):
    enabled: bool = False
    rank: int = Field(default=8, ge=1, le=256)
    alpha: float = Field(default=16.0, gt=0.0, le=512.0)
    dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[Literal["linear", "attention"]] = Field(default_factory=lambda: ["linear", "attention"])
    bias: Literal["none", "lora_only", "all"] = "none"
    merge_on_export: bool = True


class ValidateRequest(BaseModel):
    project_id: str | None = None
    version_id: str | None = None
    graph: GraphDocumentModel
    task_card: TaskCardModel | None = None
    dataset_draft: DatasetDraftModel | None = None
    max_tier: Literal["L1", "L2", "L3", "L4", "L5", "L6"] = "L5"
    smoke_steps: int = Field(default=2, ge=1, le=3)
    lora_config: LoRAConfigModel | None = None
    target: Literal["pytorch", "keras", "flax"] = "pytorch"


class CodeEmitRequest(BaseModel):
    project_name: str = "LayerLab Architecture"
    class_name: str = "LayerLabModel"
    target: Literal["pytorch", "keras", "flax"] = "pytorch"
    graph: GraphDocumentModel
    task_card: TaskCardModel | None = None
    dataset_draft: DatasetDraftModel | None = None
    lora_config: LoRAConfigModel | None = None


class CodeDiffRequest(BaseModel):
    previous_code: str
    target: Literal["pytorch", "keras", "flax"] = "pytorch"
    graph: GraphDocumentModel
    task_card: TaskCardModel | None = None
    project_name: str = "LayerLab Architecture"


class InverseSolveRequestModel(BaseModel):
    layer_kind: Literal["conv2d", "pool2d", "conv_transpose2d"]
    in_h: int = Field(ge=1)
    in_w: int = Field(ge=1)
    target_h: int = Field(ge=1)
    target_w: int = Field(ge=1)
    kernel_size: tuple[int, int] = (3, 3)
    current_stride: tuple[int, int] = (1, 1)
    current_padding: tuple[int, int] = (1, 1)
    current_dilation: tuple[int, int] = (1, 1)


class LayerLabProjectFile(BaseModel):
    schema_version: int = 1
    id: str
    name: str
    catalog_version: str = "1.0.0"
    dataset_draft: DatasetDraftModel | None = None
    task_card: TaskCardModel | None = None
    graph: GraphDocumentModel
    created_at: str
    updated_at: str


class SampleDatasetRequest(BaseModel):
    kind: Literal[
        "vision_shapes",
        "text_topics",
        "tabular_synth",
        "tabular_reg_synth",
        "det_boxes",
        "seg_masks",
        "audio_waves",
    ] = "vision_shapes"


class LocalDatasetRequest(BaseModel):
    path: str
    name: str | None = None
    override_modality: ModalityLiteral | None = None
    override_task: TaskKindLiteral | None = None
    split_strategy: SplitStrategyLiteral = "stratified"
    split_ratios: tuple[float, float, float] | list[float] | None = None
    seed: int = 42
    target_image_size: int = Field(default=48, ge=16, le=512)
    max_seq_len: int = Field(default=64, ge=8, le=1024)
    window_size: int = Field(default=32, ge=4, le=512)
    window_stride: int = Field(default=8, ge=1, le=256)
    label_column: str | None = None
    text_column: str | None = None
    group_column: str | None = None


class ReprofileDatasetRequest(BaseModel):
    override_modality: ModalityLiteral | None = None
    override_task: TaskKindLiteral | None = None
    split_strategy: SplitStrategyLiteral = "stratified"
    split_ratios: tuple[float, float, float] | list[float] | None = None
    seed: int = 42
    target_image_size: int = Field(default=48, ge=16, le=512)
    max_seq_len: int = Field(default=64, ge=8, le=1024)
    window_size: int = Field(default=32, ge=4, le=512)
    window_stride: int = Field(default=8, ge=1, le=256)
    label_column: str | None = None
    text_column: str | None = None
    group_column: str | None = None
    dedupe: bool = False
    dedupe_mode: Literal["exact", "phash", "both", "group_lock"] = "exact"
    phash_threshold: int = Field(default=4, ge=0, le=32)


class PropagationProbeRequest(BaseModel):
    graph: GraphDocumentModel
    task_card: TaskCardModel | None = None
    project_id: str | None = None
    dataset_id: str | None = None
    split: Literal["train", "val", "test"] = "val"
    sample_index: int = Field(default=0, ge=0, le=5000)
    batch_size: int = Field(default=2, ge=1, le=16)


class BindDatasetRequest(BaseModel):
    dataset_id: str
    allow_cross_task: bool = False


class RunConfigModel(BaseModel):
    device: str = "auto"
    epochs: int = Field(default=3, ge=1, le=200)
    batch_size: int = Field(default=16, ge=1, le=512)
    optimizer: Literal["adamw", "adam", "sgd"] = "adamw"
    lr: float = Field(default=0.002, gt=0.0, le=1.0)
    scheduler: Literal["cosine", "linear", "constant"] = "cosine"
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    amp: bool = False
    grad_accum: int = Field(default=1, ge=1, le=64)
    early_stop_patience: int = Field(default=5, ge=0, le=50)
    seed: int = 42
    determinism: bool = True
    imbalance_mode: Literal["none", "class_weights", "focal", "label_smoothing"] = "none"
    loss: str = "cross_entropy"
    simulate_oom: bool = False
    finetune_preset: Literal["full", "head_only", "freeze_by_depth", "lora"] = "full"
    freeze_depth: int = Field(default=0, ge=0, le=100)
    backbone_lr: float | None = Field(default=None, gt=0.0, le=1.0)
    head_lr: float | None = Field(default=None, gt=0.0, le=1.0)
    lora: LoRAConfigModel | None = None
    checkpoint_path: str | None = None


class StartRunRequest(BaseModel):
    project_id: str
    config: RunConfigModel = Field(default_factory=RunConfigModel)


class VramEstimateRequest(BaseModel):
    graph: GraphDocumentModel
    task_card: TaskCardModel | None = None
    batch_size: int = Field(default=16, ge=1, le=512)
    amp: bool = False


class TestBenchQuickRequest(BaseModel):
    text: str | None = None
    features: list[float] | None = None


class TestBenchCorrectionRequest(BaseModel):
    filename: str
    predicted_label: str
    corrected_label: str
    confidence: float = 0.0
    notes: str = ""


class SuggestionBudgetModel(BaseModel):
    max_params: int | None = Field(default=None, ge=1)
    max_flops: int | None = Field(default=None, ge=1)
    max_vram_mb: float | None = Field(default=None, gt=0.0)


class SuggestionAnchorModel(BaseModel):
    kind: Literal["node", "port", "edge"] = "node"
    node_id: str | None = None
    port_id: str | None = None
    edge_id: str | None = None


class GhostSuggestRequest(BaseModel):
    graph: GraphDocumentModel
    anchor: SuggestionAnchorModel
    task_card: TaskCardModel | None = None
    budget: SuggestionBudgetModel | None = None
    max_depth: int = Field(default=3, ge=1, le=3)
    beam_width: int = Field(default=3, ge=1, le=5)
    scoring_profile_override: dict[str, Any] | None = None
    recent_layer_ids: list[str] = Field(default_factory=list)


class GhostStepInputModel(BaseModel):
    catalog_id: str
    arch_params: dict[str, Any] = Field(default_factory=dict)


class GhostCommitRequest(BaseModel):
    graph: GraphDocumentModel
    anchor: SuggestionAnchorModel
    chain: list[GhostStepInputModel] = Field(min_length=1, max_length=5)
    task_card: TaskCardModel | None = None
    budget: SuggestionBudgetModel | None = None
    expected_out_shape: str | None = None


class ImportZooRequest(BaseModel):
    model_id: str
    source_format: Literal["hf_safetensors", "timm_torchvision", "onnx", "keras"] | None = None
    offline_mode: bool = True
    hf_token: str | None = None
    project_name: str | None = None
    adapt_head: bool = False
    target_num_classes: int | None = Field(default=None, ge=1)
    run_roundtrip: bool = True


class HeadAdaptRequest(BaseModel):
    graph: GraphDocumentModel
    task_card: TaskCardModel | None = None
    target_num_classes: int | None = Field(default=None, ge=1)
    weight_map: list[dict[str, Any]] = Field(default_factory=list)
    apply: bool = True


class EditImpactRequest(BaseModel):
    graph: GraphDocumentModel
    node_id: str
    new_arch_params: dict[str, Any] = Field(default_factory=dict)
    action: Literal["edit", "delete"] = "edit"
    weight_map: list[dict[str, Any]] = Field(default_factory=list)


class PresetsApplyRequest(BaseModel):
    graph: GraphDocumentModel
    preset: Literal["full", "head_only", "freeze_by_depth", "lora"]
    freeze_depth: int = Field(default=2, ge=0, le=100)


class CacheSettingsRequest(BaseModel):
    offline_mode: bool | None = None
    hf_token: str | None = None


class RegisterRequest(BaseModel):
    email: str = Field(min_length=3, max_length=120)
    display_name: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=4, max_length=128)
    role: Literal["admin", "member"] = "member"


class LoginRequest(BaseModel):
    email: str
    password: str


class RefreshRequest(BaseModel):
    refresh_token: str | None = None


class UserUpdateRequest(BaseModel):
    display_name: str | None = None
    role: Literal["admin", "owner", "member"] | None = None
    quota_bytes: int | None = Field(default=None, ge=1024)
    concurrency_limit: int | None = Field(default=None, ge=1, le=16)
    is_active: bool | None = None


class ProjectShareRequest(BaseModel):
    user_id: str
    role: Literal["owner", "editor", "viewer"] | None = "editor"


class ProjectForkRequest(BaseModel):
    name: str | None = None


class QueuePriorityRequest(BaseModel):
    priority: int = Field(ge=-10, le=100)


class RunsCompareRequest(BaseModel):
    run_ids: list[str] = Field(min_length=1, max_length=50)


class AdminSettingsRequest(BaseModel):
    llm_endpoint: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None
    copilot_context_window: int | None = Field(default=None, ge=1024, le=128000)
    copilot_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    default_quota_bytes: int | None = Field(default=None, ge=1024)
    default_concurrency_limit: int | None = Field(default=None, ge=1, le=16)
    cache_dir: str | None = None


class WorkspaceWriteRequest(BaseModel):
    path: str
    content: str


class DownloadCacheRequest(BaseModel):
    hf_token: str | None = None
    prefer_remote: bool = True
    force: bool = False


class CopilotChatRequest(BaseModel):
    project_id: str | None = None
    graph: GraphDocumentModel
    task_card: TaskCardModel | None = None
    dataset_draft: DatasetDraftModel | None = None
    prompt: str = Field(min_length=1, max_length=8000)
    preset: Literal["explain_block", "why_invalid", "convert_target", "suggest_next_layers", "draft_training_script"] | None = None
    selected_node_id: str | None = None
    target: Literal["pytorch", "keras", "flax"] = "keras"
    offline_only: bool = False
    pasted_excerpt: str | None = Field(default=None, max_length=2000)


class CopilotTestConnectionRequest(BaseModel):
    llm_endpoint: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None


class CopilotPatchOperation(BaseModel):
    op: Literal["add", "remove", "replace", "move"]
    path: str = Field(min_length=1, max_length=200)
    value: Any = None
    from_path: str | None = Field(default=None, alias="from")


class CopilotPatchRequest(BaseModel):
    project_id: str | None = None
    graph: GraphDocumentModel
    task_card: TaskCardModel | None = None
    patch: list[dict[str, Any]] = Field(min_length=1, max_length=32)
    audit_id: int | None = None


class CopilotOptOutRequest(BaseModel):
    opt_out: bool
