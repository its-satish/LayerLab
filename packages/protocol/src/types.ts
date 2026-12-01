import { z } from "zod";
import { ErrorCodeSchema } from "./errors.js";

export const TensorLayoutSchema = z.enum(["NCHW", "BTD", "BD", "BCL", "ANY"]);
export type TensorLayout = z.infer<typeof TensorLayoutSchema>;

export const TensorFamilySchema = z.enum(["spatial", "sequence", "vector", "logits", "mask"]);
export type TensorFamily = z.infer<typeof TensorFamilySchema>;

export const LayerCategorySchema = z.enum([
  "input",
  "conv",
  "norm",
  "activation",
  "attention",
  "recurrent",
  "linear",
  "reshape",
  "merge",
  "regularization",
  "custom",
  "output",
]);
export type LayerCategory = z.infer<typeof LayerCategorySchema>;

export const TaskKindSchema = z.enum([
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
]);
export type TaskKind = z.infer<typeof TaskKindSchema>;

export const ModalitySchema = z.enum(["image", "text", "tabular", "audio", "multimodal"]);
export type Modality = z.infer<typeof ModalitySchema>;

// Symbolic Dimension AST — identical structural representation in TS and Python
export type Dim =
  | { kind: "int"; value: number }
  | { kind: "sym"; name: "B" | "T" | string }
  | { kind: "add"; a: Dim; b: Dim }
  | { kind: "mul"; a: Dim; b: Dim }
  | { kind: "floordiv"; a: Dim; b: Dim };

export const DimSchema: z.ZodType<Dim> = z.lazy(() =>
  z.discriminatedUnion("kind", [
    z.object({ kind: z.literal("int"), value: z.number().int() }),
    z.object({ kind: z.literal("sym"), name: z.string().min(1) }),
    z.object({ kind: z.literal("add"), a: DimSchema, b: DimSchema }),
    z.object({ kind: z.literal("mul"), a: DimSchema, b: DimSchema }),
    z.object({ kind: z.literal("floordiv"), a: DimSchema, b: DimSchema }),
  ])
);

export const TensorSpecSchema = z.object({
  dtype: z.enum(["float32", "float16", "bfloat16", "int64", "bool"]).default("float32"),
  layout: TensorLayoutSchema,
  dims: z.array(DimSchema),
  family: TensorFamilySchema,
  has_runtime_dim: z.boolean().default(false),
  meta: z.record(z.unknown()).optional(),
});
export type TensorSpec = z.infer<typeof TensorSpecSchema>;

export const ParamDefSchema = z.object({
  name: z.string(),
  label: z.string(),
  type: z.enum(["int", "float", "bool", "enum", "int_pair", "int_list", "string"]),
  default: z.unknown(),
  min: z.number().optional(),
  max: z.number().optional(),
  choices: z.array(z.union([z.string(), z.number()])).optional(),
  affects_shape: z.boolean(),
  derived_from: z.string().optional(),
  doc: z.string(),
});
export type ParamDef = z.infer<typeof ParamDefSchema>;

export const PortDefSchema = z.object({
  id: z.string(),
  name: z.string(),
  layouts: z.array(TensorLayoutSchema),
  optional: z.boolean().default(false),
});
export type PortDef = z.infer<typeof PortDefSchema>;

export const LayerDescriptorSchema = z.object({
  id: z.string(),
  name: z.string(),
  category: LayerCategorySchema,
  version: z.string(),
  phase: z.enum(["P1", "P8"]).default("P1"),
  tasks: z.array(z.enum(["vision", "text", "tabular", "audio"])),
  is_terminal: z.boolean().default(false),
  pytorch_class: z.string(),
  ports: z.object({
    inputs: z.array(PortDefSchema),
    outputs: z.array(PortDefSchema),
  }),
  params: z.array(ParamDefSchema),
  rule: z.object({
    kind: z.string(),
    config: z.record(z.unknown()).default({}),
  }),
  docs: z.object({
    summary: z.string(),
    formula: z.string(),
    tip: z.string().optional(),
  }),
  derivation_template: z.string(),
});
export type LayerDescriptor = z.infer<typeof LayerDescriptorSchema>;

export const GraphNodeSchema = z.object({
  id: z.string(),
  label: z.string().optional(),
  catalog_id: z.string(),
  catalog_version: z.string().default("1.0.0"),
  arch_params: z.record(z.unknown()).default({}),
  train_attrs: z.record(z.unknown()).default({}),
  derived_params: z.array(z.string()).default([]),
  locked_by: z.string().nullable().default(null),
  frozen: z.boolean().default(false),
  pinned_shape: z.array(z.union([z.number().int(), z.string()])).nullable().default(null),
  provenance: z.record(z.unknown()).optional(),
  position: z.object({
    x: z.number(),
    y: z.number(),
    z: z.number().optional(),
  }),
  notes: z.string().default(""),
});
export type GraphNode = z.infer<typeof GraphNodeSchema>;

export const GraphEdgeSchema = z.object({
  id: z.string(),
  from_node: z.string(),
  from_port: z.string(),
  to_node: z.string(),
  to_port: z.string(),
});
export type GraphEdge = z.infer<typeof GraphEdgeSchema>;

export const GraphFrameSchema = z.object({
  id: z.string(),
  title: z.string(),
  node_ids: z.array(z.string()),
  collapsed: z.boolean().default(false),
  color: z.string().optional(),
});
export type GraphFrame = z.infer<typeof GraphFrameSchema>;

export const GraphDocumentSchema = z.object({
  nodes: z.array(GraphNodeSchema),
  edges: z.array(GraphEdgeSchema),
  frames: z.array(GraphFrameSchema).default([]),
  viewport: z
    .object({
      x: z.number(),
      y: z.number(),
      zoom: z.number(),
    })
    .optional(),
});
export type GraphDocument = z.infer<typeof GraphDocumentSchema>;

export const DatasetDraftSchema = z.object({
  dataset_id: z.string(),
  name: z.string().min(1),
  modality: ModalitySchema,
  task: TaskKindSchema,
  input_layout: TensorLayoutSchema,
  input_shape: z.array(z.union([z.number().int(), z.string()])),
  num_classes: z.number().int().min(1).default(10),
  class_names: z.array(z.string()).default([]),
  split_strategy: z.enum(["stratified", "grouped", "temporal", "random", "preserve_source"]).default("stratified"),
  split_ratios: z.tuple([z.number(), z.number(), z.number()]).default([0.7, 0.15, 0.15]),
  is_provisional: z.boolean().default(true),
});
export type DatasetDraft = z.infer<typeof DatasetDraftSchema>;

export const TaskCardSchema = z.object({
  task: TaskKindSchema,
  modality: ModalitySchema,
  required_head: z.string(),
  num_classes: z.number().int().min(1),
  losses: z.array(z.string()),
  metrics: z.array(z.string()),
  locked_input_shape: z.array(z.union([z.number().int(), z.string()])),
  locked_input_layout: TensorLayoutSchema,
});
export type TaskCard = z.infer<typeof TaskCardSchema>;

export const ProjectFileSchema = z.object({
  schema_version: z.literal(1),
  id: z.string(),
  name: z.string().min(1),
  catalog_version: z.string().default("1.0.0"),
  dataset_draft: DatasetDraftSchema.nullable().default(null),
  task_card: TaskCardSchema.nullable().default(null),
  graph: GraphDocumentSchema,
  created_at: z.string(),
  updated_at: z.string(),
});
export type ProjectFile = z.infer<typeof ProjectFileSchema>;

export const ValidationIssueSchema = z.object({
  code: ErrorCodeSchema,
  severity: z.enum(["error", "warning"]),
  node_id: z.string().nullable(),
  edge_id: z.string().nullable().default(null),
  rule: z.string(),
  message: z.string(),
  fixes: z.array(z.string()).default([]),
});
export type ValidationIssue = z.infer<typeof ValidationIssueSchema>;

export const NodeEvalResultSchema = z.object({
  node_id: z.string(),
  status: z.enum(["valid", "warning", "error"]),
  inputs: z.record(TensorSpecSchema),
  outputs: z.record(TensorSpecSchema),
  derived_params: z.record(z.unknown()).default({}),
  locked_params: z.record(z.string()).default({}),
  derivation: z.string(),
  params_count: z.number().int().nonnegative(),
  flops_count: z.number().nonnegative(),
  issues: z.array(ValidationIssueSchema).default([]),
});
export type NodeEvalResult = z.infer<typeof NodeEvalResultSchema>;

export const GraphEvalResultSchema = z.object({
  valid: z.boolean(),
  topo_order: z.array(z.string()),
  nodes: z.record(NodeEvalResultSchema),
  edge_specs: z.record(TensorSpecSchema),
  issues: z.array(ValidationIssueSchema),
  total_params: z.number().int().nonnegative(),
  total_flops: z.number().nonnegative(),
  eval_time_ms: z.number().nonnegative(),
  cache_hits: z.number().int().nonnegative().default(0),
});
export type GraphEvalResult = z.infer<typeof GraphEvalResultSchema>;

export const InverseSolveCandidateSchema = z.object({
  params: z.record(z.unknown()),
  distance: z.number(),
  resulting_shape: z.array(DimSchema),
});
export type InverseSolveCandidate = z.infer<typeof InverseSolveCandidateSchema>;

export const InverseSolveResultSchema = z.object({
  status: z.enum(["unique", "ambiguous", "no_solution"]),
  code: ErrorCodeSchema.nullable().default(null),
  candidates: z.array(InverseSolveCandidateSchema),
  nearest_shapes: z.array(z.array(z.number().int())).default([]),
  message: z.string(),
});
export type InverseSolveResult = z.infer<typeof InverseSolveResultSchema>;

export interface SuggestionBudget {
  max_params?: number | null;
  max_flops?: number | null;
  max_vram_mb?: number | null;
}

export interface SuggestionAnchor {
  kind: "node" | "port" | "edge";
  node_id?: string | null;
  port_id?: string | null;
  edge_id?: string | null;
}

export interface GhostWarning {
  pattern: string;
  severity: "low" | "medium" | "high" | "critical";
  message: string;
}

export interface GhostStepSpec {
  catalog_id: string;
  name: string;
  category: LayerCategory;
  arch_params: Record<string, unknown>;
  resulting_shape: string;
  resulting_spec: TensorSpec;
  param_delta: number;
  flops_delta: number;
}

export interface GhostNode {
  ghost_id: string;
  catalog_id: string;
  name: string;
  category: LayerCategory;
  depth: number;
  arch_params: Record<string, unknown>;
  resulting_shape: string;
  resulting_spec: TensorSpec;
  param_delta: number;
  flops_delta: number;
  cumulative_param_delta: number;
  cumulative_flops_delta: number;
  score: number;
  warnings: GhostWarning[];
  hints: string[];
  over_budget: boolean;
  budget_reasons: string[];
  chain: GhostStepSpec[];
  children: GhostNode[];
}

export interface GhostSuggestResponse {
  anchor: SuggestionAnchor;
  profile_id: string;
  elapsed_ms: number;
  base_params: number;
  base_flops: number;
  tree: GhostNode[];
  excluded_count: number;
  deduped_count: number;
}

export interface GhostCommitResponse {
  committed: boolean;
  graph: GraphDocument;
  added_node_ids: string[];
  removed_edge_ids: string[];
  added_edge_ids: string[];
  patch_summary: string[];
  eval: GraphEvalResult | null;
  error?: string | null;
  fix_options: string[];
}

export type FineTunePreset = "full" | "head_only" | "freeze_by_depth" | "lora";

export interface LoRAConfig {
  enabled: boolean;
  rank: number;
  alpha: number;
  dropout: number;
  target_modules: Array<"linear" | "attention">;
  bias: "none" | "lora_only" | "all";
  merge_on_export: boolean;
}

export type ImportFidelityTier = "exact" | "structural" | "best_effort";

export interface WeightMapEntry {
  node_id: string;
  target_attr: string;
  source_keys: string[];
  target_keys: string[];
  params_count: number;
  status: "reused" | "reshaped" | "discarded" | "opaque";
}

export interface HeadAdaptationProposal {
  detected_node_id: string;
  detected_label: string;
  current_catalog_id: string;
  proposed_catalog_id: string;
  before_shape: string;
  after_shape: string;
  reused_params: number;
  discarded_params: number;
  discarded_keys: string[];
  compatible: boolean;
}

export interface RoundTripReport {
  attempted: boolean;
  passed: boolean;
  weights_preserved: boolean;
  max_abs_diff: number | null;
  mean_abs_diff: number | null;
  tolerance: number;
  family: string | null;
  error: string | null;
}

export interface ImportProvenance {
  source_format: "hf_safetensors" | "timm_torchvision" | "onnx" | "keras" | string;
  model_id: string;
  family: string;
  license: string;
  fidelity_tier: ImportFidelityTier;
  roundtrip_claimed: boolean;
  roundtrip_report?: RoundTripReport | null;
  checkpoint_path?: string | null;
  warnings: string[];
  weight_map: WeightMapEntry[];
  imported_at: string;
}

export interface ModelZooEntry {
  model_id: string;
  name: string;
  source_format: "hf_safetensors" | "timm_torchvision" | "onnx" | "keras";
  family: string;
  task: TaskKind;
  fidelity_tier: ImportFidelityTier;
  license: string;
  params_estimate: number;
  input_shape: Array<number | string>;
  input_layout: TensorLayout;
  cached: boolean;
  cache_sha256?: string | null;
  description: string;
}
