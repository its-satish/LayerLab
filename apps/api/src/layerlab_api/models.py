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


class DatasetDraftModel(BaseModel):
    dataset_id: str = "ds_draft_1"
    name: str
    modality: Literal["image", "text", "tabular", "audio"]
    task: Literal[
        "image_classification",
        "text_classification",
        "tabular_regression",
        "tabular_classification",
        "object_detection",
        "semantic_segmentation",
        "audio_classification",
    ]
    input_layout: Literal["NCHW", "BTD", "BD", "BCL"]
    input_shape: list[int | str]
    num_classes: int = Field(default=10, ge=1)
    class_names: list[str] = Field(default_factory=list)
    split_strategy: Literal["stratified", "grouped", "temporal", "random"] = "stratified"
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


class VersionSnapshotRequest(BaseModel):
    note: str = "Manual snapshot"
    graph: GraphDocumentModel
    dataset_draft: DatasetDraftModel | None = None


class DraftAutosaveRequest(BaseModel):
    graph: GraphDocumentModel
    dataset_draft: DatasetDraftModel | None = None


class ValidateRequest(BaseModel):
    project_id: str | None = None
    version_id: str | None = None
    graph: GraphDocumentModel
    task_card: TaskCardModel | None = None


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
