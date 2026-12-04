import type {
  DatasetDraft,
  FineTunePreset,
  GhostCommitResponse,
  GhostSuggestResponse,
  GraphDocument,
  HeadAdaptationProposal,
  ImportProvenance,
  InverseSolveResult,
  LayerDescriptor,
  LoRAConfig,
  ModelZooEntry,
  ProjectFile,
  RoundTripReport,
  SuggestionAnchor,
  SuggestionBudget,
  TaskCard,
  WeightMapEntry,
} from "@layerlab/protocol";

export type ZooCatalogModel = ModelZooEntry & {
  category?: string;
  family_group?: string;
  specialty_domain?: string;
  availability?: "direct_download" | "gated_hf" | "architecture_template";
  download_format?: string;
  repo_url?: string | null;
  hf_repo?: string | null;
  weights_url?: string | null;
  size_bytes?: number;
  cached_at?: string | null;
  weight_source?: string | null;
};

export interface CacheEntryRecord {
  model_id: string;
  source_format: string;
  family: string;
  license: string;
  fidelity_tier: string;
  sha256: string;
  size_bytes: number;
  params_count: number;
  cached_at: string;
  weight_source?: string;
  source_url?: string;
}

export interface ProjectSummary {
  id: string;
  name: string;
  current_version_id: string;
  task: string | null;
  modality: string | null;
  created_at: string;
  updated_at: string;
}

export interface ProjectLockInfo {
  project_id: string;
  user_id: string;
  display_name: string;
  lease_expires_at: number;
  heartbeat_at: number;
}

export interface ProjectRecord {
  id: string;
  name: string;
  owner_id: string;
  acl?: Record<string, "owner" | "editor" | "viewer">;
  lock?: ProjectLockInfo | null;
  current_version_id: string;
  has_uncommitted_autosave: boolean;
  dataset_id: string | null;
  dataset_profile: DatasetProfile | null;
  dataset_draft: DatasetDraft | null;
  task_card: TaskCard | null;
  import_provenance?: (ImportProvenance & { weight_key_map?: Record<string, string> }) | null;
  copilot_audit_opt_out?: boolean;
  graph: GraphDocument;
  versions: Array<{
    id: string;
    note: string;
    catalog_version: string;
    created_at: string;
    updated_at: string;
    has_autosave: number;
  }>;
  created_at: string;
  updated_at: string;
}

export interface DatasetProfile {
  dataset_id: string;
  name: string;
  modality: string;
  task: string;
  detected_pattern?: string;
  counts: { total: number; train: number; val: number; test: number };
  classes: { num: number; multilabel: boolean; names: string[]; distribution: Record<string, number> };
  input: { layout: string; shape: Array<number | string>; channels: number };
  stats: Record<string, unknown>;
  quality: {
    corrupt: number;
    corrupt_files: string[];
    duplicates: number;
    near_duplicates?: number;
    leakage: number;
    imbalance_ratio: number;
  };
  splits: { strategy: string; seed: number; ratios: number[] };
  feasibility: Array<{ rule: string; severity: string; message: string; recommendation: string }>;
  preview: Array<{ id: string; rel_path: string; label: string | number; snippet?: string }>;
  snapshot_hash: string;
  status: string;
  is_provisional: boolean;
}

export interface DatasetPreviewItem {
  id: string;
  split: "train" | "val" | "test";
  rel_path: string;
  label: string | number;
  group?: string | null;
  is_duplicate: boolean;
  has_image: boolean;
  media_url?: string | null;
  dims?: string;
  annotations_count?: number;
  has_mask?: boolean;
  snippet?: string;
  features?: number[];
}

export interface DatasetPreviewResponse {
  dataset_id: string;
  name: string;
  modality: string;
  task: string;
  detected_pattern: string;
  feature_names: string[];
  class_names: string[];
  counts: { total: number; train: number; val: number; test: number };
  total_matching: number;
  offset: number;
  limit: number;
  items: DatasetPreviewItem[];
}

export interface PropagationNodeReport {
  node_id: string;
  label: string;
  catalog_id: string;
  attr_name: string;
  forward: {
    out_shape: number[];
    mean: number;
    std: number;
    min: number;
    max: number;
    l2_norm: number;
    zero_fraction: number;
    finite: boolean;
  };
  backward: {
    grad_shape: number[];
    grad_l2_norm: number | null;
    grad_mean: number | null;
    grad_max: number | null;
    param_grad_norm: number | null;
    finite: boolean;
  };
  health: "healthy" | "vanishing" | "exploding" | "dead" | "non_finite" | "frozen";
  feature_grid_b64?: string | null;
  weight_l2?: number | null;
  weight_delta?: number | null;
}

export interface PropagationProbeReport {
  task: string;
  live_training?: boolean;
  epoch?: number;
  step?: number;
  loss_value: number;
  used_real_sample: boolean;
  sample_label: string | number | null;
  sample_rel_path: string | null;
  loaded_pretrained_tensors: number;
  topo_order: string[];
  health_summary: Record<string, number>;
  prediction: {
    task: string;
    predicted_value?: number;
    predicted_class?: string;
    confidence?: number;
    top_probs?: Array<{ label: string; prob: number }>;
    output_shape?: number[];
  };
  saliency_overlay_b64?: string | null;
  gradcam_overlay_b64?: string | null;
  gradcam_node_id?: string | null;
  nodes: PropagationNodeReport[];
}

export interface DatasetRecord {
  id: string;
  name: string;
  modality: string;
  task: string;
  status: string;
  profile: DatasetProfile;
  preprocess: Record<string, unknown>;
  snapshot_hash: string;
  storage_path: string;
  created_at: string;
  updated_at: string;
}

export interface BaselineCandidate {
  template_id: string;
  name: string;
  description: string;
  rationale: string;
  score: number;
  node_count: number;
  total_params: number;
  total_flops: number;
  l1_valid: boolean;
  graph: GraphDocument;
  dataset_draft: DatasetDraft;
}

export type SampleDatasetKind =
  | "vision_shapes"
  | "text_topics"
  | "tabular_synth"
  | "tabular_reg_synth"
  | "det_boxes"
  | "seg_masks"
  | "audio_waves";

export interface EvalReport {
  task_type: "classification" | "regression" | "semantic_segmentation" | "object_detection";
  count: number;
  accuracy?: number;
  top5_accuracy?: number;
  macro_f1?: number;
  micro_f1?: number;
  ece?: number;
  miou?: number;
  dice?: number;
  map_50?: number;
  map_50_95?: number;
  mean_iou?: number;
  rmse?: number;
  mae?: number;
  r2?: number;
  per_class?: Array<{ class_idx: number; class_name: string; precision: number; recall: number; f1: number; iou?: number; ap50?: number; support: number }>;
  confusion_matrix?: number[][];
  class_names?: string[];
  bootstrap_ci: { metric?: string; mean: number; ci_low: number; ci_high: number; resamples: number };
  error_gallery: Array<{
    index: number;
    rel_path: string;
    true_label: string;
    pred_label: string;
    correct: boolean;
    confidence: number;
    snippet: string;
  }>;
}

export interface RunConfig {
  device: string;
  epochs: number;
  batch_size: number;
  optimizer: "adamw" | "adam" | "sgd";
  lr: number;
  scheduler: "cosine" | "linear" | "constant";
  weight_decay: number;
  amp: boolean;
  grad_accum: number;
  early_stop_patience: number;
  seed: number;
  determinism: boolean;
  imbalance_mode: "none" | "class_weights" | "focal" | "label_smoothing";
  loss: string;
  simulate_oom: boolean;
  finetune_preset?: FineTunePreset;
  freeze_depth?: number;
  backbone_lr?: number | null;
  head_lr?: number | null;
  lora?: LoRAConfig | null;
  checkpoint_path?: string | null;
}

export interface RunMetricPoint {
  step: number;
  epoch: number;
  split: string;
  loss: number;
  lr: number;
  throughput: number;
  metrics: { val_loss: number; val_metric: number; val_metric_name: string; eta_sec: number };
  ts: string;
}

export interface RunRecord {
  id: string;
  project_id: string;
  version_id: string;
  dataset_id: string | null;
  snapshot_id: string | null;
  config: RunConfig;
  status: "queued" | "running" | "completed" | "failed" | "cancelled" | "interrupted" | "stale";
  device: string;
  started_at: string | null;
  finished_at: string | null;
  summary: {
    error?: string;
    logs?: string[];
    oom_recoveries?: string[];
    best_val_loss?: number;
    final_batch_size?: number;
    final_grad_accum?: number;
    headline_metric?: number;
    headline_name?: string;
  } | null;
  eval_report: EvalReport | null;
  test_eval_count: number;
  created_at: string;
  metrics_history: RunMetricPoint[];
  corrections: Array<{
    id: string;
    filename: string;
    predicted_label: string;
    corrected_label: string;
    confidence: number;
    notes: string;
    created_at: string;
  }>;
}

export interface TestBenchPrediction {
  filename: string;
  predicted_class: number;
  predicted_label: string;
  predicted_value: number;
  confidence: number;
  probs: number[];
  latency_ms: number;
  snippet: string;
}

export interface TestBenchResponse {
  run_id: string;
  modality: string;
  count: number;
  results: TestBenchPrediction[];
  csv: string;
}

export interface TemplateSummary {
  id: string;
  name: string;
  description: string;
  dataset_draft: DatasetDraft;
  task_card: TaskCard;
  node_count: number;
}

export interface DiagnosticsReport {
  os: string;
  python: string;
  cpu_count: number;
  ram_total_gb: number;
  ram_available_gb: number;
  disk_free_gb: number;
  cuda_detected: boolean;
  gpus: Array<{ index: number; name: string; vram_total_mb: number; vram_free_mb: number; driver: string }>;
  ffmpeg_available: boolean;
  packages: Record<string, string | null>;
  recommended_device: string;
}

export interface L3ValidationReport {
  tier: "L3";
  graph_hash: string;
  passed: boolean;
  runtime: string;
  predicted_params: number;
  actual_params: number;
  total_flops: number;
  duration_ms: number;
  errors: Array<{ node_id: string | null; error: string }>;
}

export type CodegenTarget = "pytorch" | "keras" | "flax";

export interface ValidationLadderReport {
  graph_hash: string;
  target?: CodegenTarget;
  tier_cap?: string;
  target_tier: string;
  highest_passed_tier: string;
  passed: boolean;
  blocked_reason?: string;
  l1: { tier: "L1"; passed: boolean; graph_hash: string; eval: unknown };
  l2: {
    tier: "L2";
    passed: boolean;
    duration_ms: number;
    ast_stats: Record<string, { lines: number; classes: number; functions: number; imports: number }>;
    errors: Array<{ file: string; line: number | null; col: number | null; error: string }>;
  };
  l3: L3ValidationReport | null;
  l4: {
    tier: "L4";
    passed: boolean;
    seed: number;
    batch_size: number;
    output_shapes: number[][];
    shape_diffs: Array<{ node_id: string; predicted_shape: number[] | null; actual_shape: number[]; matched: boolean }>;
    mismatches: Array<{ node_id: string; predicted_shape: number[] | null; actual_shape: number[] }>;
    errors: Array<{ node_id: string | null; error: string }>;
  } | null;
    l5: {
      tier: "L5";
      passed: boolean;
      node_stats: Array<{
        node_id: string;
        dtype: string;
        device: string;
        finite: boolean;
        min: number | null;
        max: number | null;
        mean: number | null;
        std: number | null;
      }>;
      failures: Array<{ node_id: string | null; error: string }>;
    } | null;
    l6?: {
      tier: "L6";
      passed: boolean;
      steps: Array<{ step: number; loss: number }>;
      error: string | null;
    } | null;
  emitted_code: string;
  node_line_spans: Record<
    string,
    { attr_name: string; init_line: number | null; forward_line: number | null; pytorch_class: string; status: string }
  >;
}

export interface CodeEmitResponse {
  target?: CodegenTarget;
  class_name: string;
  code: string;
  preprocess_code: string;
  train_code: string;
  node_line_spans: ValidationLadderReport["node_line_spans"];
  ir: Record<string, unknown>;
}

export type CopilotPreset =
  | "explain_block"
  | "why_invalid"
  | "convert_target"
  | "suggest_next_layers"
  | "draft_training_script";

export interface CopilotCitation {
  source_id: string;
  title: string;
  excerpt: string;
  score: number;
}

export interface CopilotPatchProposal {
  patch: Array<{ op: "add" | "remove" | "replace" | "move"; path: string; value?: unknown; from?: string }>;
  valid: boolean;
  errors: Array<{ code?: string; node_id?: string | null; message: string }>;
  rationale: string;
}

export interface CopilotChatResponse {
  mode: "llm_connected" | "offline_deterministic" | "blocked_injection";
  llm_configured: boolean;
  blocked?: boolean;
  setup_guidance?: string | null;
  reply: string;
  tools_used: Array<{ tool: string; args: Record<string, unknown>; output: unknown }>;
  citations: CopilotCitation[];
  patch_proposal: CopilotPatchProposal | null;
  audit_id: number | null;
}

export interface CopilotAuditRecord {
  id: number;
  user_id: string;
  project_id: string;
  preset: string | null;
  prompt: string;
  response_summary: string;
  tools_used: Array<{ tool: string; args: Record<string, unknown>; output: unknown }>;
  patch: CopilotPatchProposal["patch"] | null;
  accepted: boolean | null;
  created_at: string;
}

export interface UserStorageStats {
  used_bytes: number;
  dataset_bytes: number;
  artifact_bytes: number;
  workspace_bytes: number;
  quota_bytes: number;
}

export interface UserProfile {
  id: string;
  email: string;
  display_name: string;
  role: string;
  quota_bytes: number;
  concurrency_limit: number;
  is_active: boolean;
  created_at: string;
  storage?: UserStorageStats;
  isolation_policy?: string;
}

export interface QueueJobRecord {
  id: string;
  run_id: string;
  project_id: string;
  user_id: string;
  display_name?: string;
  state: string;
  priority: number;
  vram_req_mb: number;
  device: string;
  concurrency_limit?: number;
  enqueued_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface RunComparisonResponse {
  baseline_run_id: string;
  run_count: number;
  config_diffs: Array<{ key: string; values: Record<string, unknown> }>;
  metric_rows: Array<{
    run_id: string;
    project_id: string;
    status: string;
    device: string;
    epochs_logged: number;
    best_val_loss: number | null;
    headline_name: string;
    headline_metric: number | null;
    delta_vs_baseline: number;
    ci_95: [number, number] | null;
    created_at: string;
  }>;
  curves: Array<{
    run_id: string;
    status: string;
    points: Array<{
      epoch: number;
      step: number;
      train_loss: number;
      val_loss: number;
      val_metric: number;
      lr: number;
    }>;
  }>;
}

export interface AuditEntry {
  id: number;
  user_id: string | null;
  action: string;
  target: string;
  ip: string | null;
  ts: string;
  detail: Record<string, unknown>;
}

export interface AdminSettingsRecord {
  llm_endpoint: string;
  llm_model: string;
  llm_api_key_configured: boolean;
  llm_api_key_masked: string | null;
  copilot_context_window?: number;
  copilot_temperature?: number;
  default_quota_bytes: number;
  default_concurrency_limit: number;
  cache_dir: string;
  isolation_policy: string;
}

export interface IsolationHardeningSpec {
  tier: string;
  enforced_controls: string[];
  os_account_template: {
    linux_rootless_podman: string;
    windows_service_sid: string;
    migration_steps: string[];
  };
  residual_risk: string;
}

function getCookie(name: string): string | null {
  const m = document.cookie.match(new RegExp(`(?:^|; )${name}=([^;]*)`));
  return m ? decodeURIComponent(m[1]) : null;
}

let authTokenMemory: string | null = null;
export function setAuthToken(tok: string | null): void {
  authTokenMemory = tok;
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const csrf = getCookie("layerlab_csrf");
  const hdrs: Record<string, string> = {
    "Content-Type": "application/json",
    ...(init?.headers as Record<string, string> | undefined),
  };
  if (authTokenMemory && !hdrs.Authorization) {
    hdrs.Authorization = `Bearer ${authTokenMemory}`;
  }
  if (csrf && !hdrs["X-CSRF-Token"]) {
    hdrs["X-CSRF-Token"] = csrf;
  }
  const res = await fetch(url, {
    ...init,
    credentials: "include",
    headers: hdrs,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => req<{ status: string; version: string; catalog_version: string }>("/api/health"),
  diagnostics: () => req<DiagnosticsReport>("/api/diagnostics"),
  catalog: () => req<{ catalog_version: string; layers: LayerDescriptor[] }>("/api/catalog"),
  templates: () => req<TemplateSummary[]>("/api/templates"),
  listProjects: () => req<ProjectSummary[]>("/api/projects"),
  getProject: (id: string) => req<ProjectRecord>(`/api/projects/${id}`),
  createProject: (body: { name: string; template_id?: string | null; dataset_draft?: DatasetDraft | null }) =>
    req<ProjectRecord>("/api/projects", { method: "POST", body: JSON.stringify(body) }),
  updateProject: (id: string, body: { name?: string; dataset_draft?: DatasetDraft | null }) =>
    req<ProjectRecord>(`/api/projects/${id}`, { method: "PATCH", body: JSON.stringify(body) }),
  deleteProject: (id: string) =>
    req<{ deleted: boolean }>(`/api/projects/${id}`, { method: "DELETE" }),
  autosaveDraft: (versionId: string, body: { graph: GraphDocument; dataset_draft?: DatasetDraft | null }) =>
    req<{ version_id: string; saved_at: string }>(`/api/graphs/${versionId}/draft`, {
      method: "PUT",
      body: JSON.stringify(body),
    }),
  createSnapshot: (projectId: string, body: { note: string; graph: GraphDocument; dataset_draft?: DatasetDraft | null }) =>
    req<ProjectRecord>(`/api/projects/${projectId}/versions`, { method: "POST", body: JSON.stringify(body) }),
  exportProject: (projectId: string) => req<ProjectFile>(`/api/projects/${projectId}/export`),
  importProject: (file: ProjectFile) =>
    req<ProjectRecord>("/api/projects/import", { method: "POST", body: JSON.stringify(file) }),
  deriveTaskCard: (draft: DatasetDraft) =>
    req<{ dataset_draft: DatasetDraft; task_card: TaskCard }>("/api/datasets/draft", {
      method: "POST",
      body: JSON.stringify(draft),
    }),
  validateL1: (body: { project_id?: string; version_id?: string; graph: GraphDocument; task_card: TaskCard | null }) =>
    req<{ tier: "L1"; graph_hash: string; passed: boolean; eval: unknown }>("/api/validate/l1", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  validateL3: (body: { project_id?: string; version_id?: string; graph: GraphDocument; task_card: TaskCard | null; dataset_draft?: DatasetDraft | null }) =>
    req<L3ValidationReport>("/api/validate/l3", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  validateLadder: (body: {
    project_id?: string;
    version_id?: string;
    graph: GraphDocument;
    task_card: TaskCard | null;
    dataset_draft?: DatasetDraft | null;
    max_tier?: "L1" | "L2" | "L3" | "L4" | "L5" | "L6";
    smoke_steps?: number;
    lora_config?: LoRAConfig | null;
    target?: CodegenTarget;
  }) =>
    req<ValidationLadderReport>("/api/validate/ladder", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  emitCode: (body: {
    project_name: string;
    target?: CodegenTarget;
    graph: GraphDocument;
    task_card: TaskCard | null;
    dataset_draft?: DatasetDraft | null;
    lora_config?: LoRAConfig | null;
  }) =>
    req<CodeEmitResponse>("/api/codegen/emit", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  diffCode: (body: {
    previous_code: string;
    target?: CodegenTarget;
    project_name: string;
    graph: GraphDocument;
    task_card: TaskCard | null;
  }) =>
    req<{ target?: CodegenTarget; current_code: string; diff: string }>("/api/codegen/diff", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  exportBundleBlob: async (projectId: string, runId?: string | null): Promise<Blob> => {
    const qs = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
    const res = await fetch(`/api/projects/${projectId}/export-bundle${qs}`, { method: "POST" });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`${res.status}: ${txt}`);
    }
    return await res.blob();
  },
  exportOnnxBlob: async (projectId: string, runId?: string | null): Promise<Blob> => {
    const qs = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
    const res = await fetch(`/api/projects/${projectId}/export-onnx${qs}`, { method: "POST" });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`${res.status}: ${txt}`);
    }
    return await res.blob();
  },
  exportHtmlBlob: async (projectId: string, runId?: string | null): Promise<Blob> => {
    const qs = runId ? `?run_id=${encodeURIComponent(runId)}` : "";
    const res = await fetch(`/api/projects/${projectId}/export-html${qs}`, { method: "POST" });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`${res.status}: ${txt}`);
    }
    return await res.blob();
  },
  solveInverse: (body: {
    layer_kind: "conv2d" | "pool2d" | "conv_transpose2d";
    in_h: number;
    in_w: number;
    target_h: number;
    target_w: number;
    kernel_size: [number, number];
    current_stride: [number, number];
    current_padding: [number, number];
    current_dilation: [number, number];
  }) => req<InverseSolveResult>("/api/solve/inverse", { method: "POST", body: JSON.stringify(body) }),

  // Phase 3: Datasets, Baselines, Training, Eval, Test Bench
  listDatasets: () => req<DatasetRecord[]>("/api/datasets"),
  createSampleDataset: (kind: SampleDatasetKind) =>
    req<DatasetRecord>("/api/datasets/sample", { method: "POST", body: JSON.stringify({ kind }) }),
  uploadDataset: async (formData: FormData): Promise<DatasetRecord> => {
    const res = await fetch("/api/datasets/upload", { method: "POST", body: formData });
    if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
    return (await res.json()) as DatasetRecord;
  },
  ingestLocalDataset: (body: {
    path: string;
    name?: string;
    override_modality?: string | null;
    override_task?: string | null;
    target_image_size?: number;
    max_seq_len?: number;
    window_size?: number;
    window_stride?: number;
    split_strategy?: string;
    split_ratios?: [number, number, number];
    label_column?: string | null;
    text_column?: string | null;
    group_column?: string | null;
  }) => req<DatasetRecord>("/api/datasets/local", { method: "POST", body: JSON.stringify(body) }),
  reprofileDataset: (
    datasetId: string,
    body: {
      dedupe?: boolean;
      dedupe_mode?: "exact" | "phash" | "both" | "group_lock";
      phash_threshold?: number;
      override_modality?: string | null;
      override_task?: string | null;
      split_strategy?: string;
      split_ratios?: [number, number, number];
      seed?: number;
      target_image_size?: number;
      max_seq_len?: number;
      window_size?: number;
      window_stride?: number;
      label_column?: string | null;
      text_column?: string | null;
      group_column?: string | null;
    }
  ) => req<DatasetRecord>(`/api/datasets/${datasetId}/profile`, { method: "POST", body: JSON.stringify(body) }),
  renameDataset: (datasetId: string, name: string) =>
    req<DatasetRecord>(`/api/datasets/${datasetId}`, { method: "PATCH", body: JSON.stringify({ name }) }),
  deleteDataset: (datasetId: string) =>
    req<{ deleted: boolean }>(`/api/datasets/${datasetId}`, { method: "DELETE" }),
  previewDataset: (
    datasetId: string,
    params?: { split?: string; class_filter?: string; quality_filter?: string; offset?: number; limit?: number }
  ) => {
    const sp = new URLSearchParams();
    if (params?.split) sp.set("split", params.split);
    if (params?.class_filter) sp.set("class_filter", params.class_filter);
    if (params?.quality_filter) sp.set("quality_filter", params.quality_filter);
    if (params?.offset !== undefined) sp.set("offset", String(params.offset));
    if (params?.limit !== undefined) sp.set("limit", String(params.limit));
    const qs = sp.toString();
    return req<DatasetPreviewResponse>(`/api/datasets/${datasetId}/preview${qs ? `?${qs}` : ""}`);
  },
  bindDataset: (projectId: string, datasetId: string, allowCrossTask = false) =>
    req<{
      blocked_requires_fork: boolean;
      reason?: string;
      fixes_applied?: Array<{ node_id: string; kind: string; detail: string }>;
      l1_valid?: boolean;
      stale_runs_marked?: boolean;
      project: ProjectRecord;
    }>(`/api/projects/${projectId}/bind-dataset`, {
      method: "POST",
      body: JSON.stringify({ dataset_id: datasetId, allow_cross_task: allowCrossTask }),
    }),
  getBaselines: (projectId: string) => req<BaselineCandidate[]>(`/api/projects/${projectId}/baselines`),
  estimateVram: (body: { graph: GraphDocument; task_card: TaskCard | null; batch_size: number; amp: boolean }) =>
    req<{ estimated_vram_mb: number; device_budget_mb: number; suggested_batch_size: number; over_budget: boolean }>(
      "/api/runs/vram-estimate",
      { method: "POST", body: JSON.stringify(body) }
    ),
  startRun: (projectId: string, config: RunConfig) =>
    req<RunRecord>("/api/runs", { method: "POST", body: JSON.stringify({ project_id: projectId, config }) }),
  listRuns: (projectId: string) => req<RunRecord[]>(`/api/runs?project_id=${encodeURIComponent(projectId)}`),
  getRun: (runId: string) => req<RunRecord>(`/api/runs/${runId}`),
  getRunPropagation: (runId: string) => req<PropagationProbeReport>(`/api/runs/${runId}/propagation`),
  stopRun: (runId: string) => req<RunRecord>(`/api/runs/${runId}/stop`, { method: "POST" }),
  evaluateTest: (runId: string) =>
    req<{ run_id: string; split: string; test_eval_count: number; holdout_locked: boolean; holdout_warning: string | null; report: EvalReport }>(
      `/api/runs/${runId}/evaluate-test`,
      { method: "POST" }
    ),
  predictTestBench: async (runId: string, files: File[]): Promise<TestBenchResponse> => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f, f.name));
    const res = await fetch(`/api/testbench/${runId}/predict`, { method: "POST", body: fd });
    if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
    return (await res.json()) as TestBenchResponse;
  },
  quickTestBench: (runId: string, body: { text?: string; features?: number[] }) =>
    req<TestBenchResponse>(`/api/testbench/${runId}/quick`, { method: "POST", body: JSON.stringify(body) }),
  addCorrection: (
    runId: string,
    body: { filename: string; predicted_label: string; corrected_label: string; confidence: number; notes?: string }
  ) => req(`/api/testbench/${runId}/corrections`, { method: "POST", body: JSON.stringify(body) }),

  // Phase 4: Suggestion Engine & Ghost Tree Commit Protocol (M05)
  getSuggestionProfiles: () => req<{ catalog_version: string; profiles: Record<string, unknown> }>("/api/suggestions/profiles"),
  suggestGhosts: (body: {
    graph: GraphDocument;
    anchor: SuggestionAnchor;
    task_card: TaskCard | null;
    budget?: SuggestionBudget | null;
    max_depth?: number;
    beam_width?: number;
    recent_layer_ids?: string[];
  }) => req<GhostSuggestResponse>("/api/suggestions/ghosts", { method: "POST", body: JSON.stringify(body) }),
  commitGhost: (body: {
    graph: GraphDocument;
    anchor: SuggestionAnchor;
    chain: Array<{ catalog_id: string; arch_params?: Record<string, unknown> }>;
    task_card: TaskCard | null;
    budget?: SuggestionBudget | null;
    expected_out_shape?: string | null;
  }) => req<GhostCommitResponse>("/api/suggestions/commit", { method: "POST", body: JSON.stringify(body) }),

  // Phase 5: M08 Pretrained Import, Zoo Cache, Head Adaptation & Fine-Tuning Presets
  // Phase 5: M08 Pretrained Import, Zoo Cache, Head Adaptation & LoRA Presets
  listZoo: (q = "", offlineOnly = false) =>
    req<{ settings: { offline_mode: boolean; cache_dir: string }; models: ZooCatalogModel[] }>(
      `/api/import/zoo?q=${encodeURIComponent(q)}&offline_only=${offlineOnly}`
    ),
  autoLayoutGraph: (graph: GraphDocument, collapseLarge = true, maxCols = 6) =>
    req<GraphDocument>(`/api/graph/auto-layout?collapse_large=${collapseLarge}&max_cols=${maxCols}`, {
      method: "POST",
      body: JSON.stringify(graph),
    }),
  getCache: () =>
    req<{ settings: { offline_mode: boolean; cache_dir: string }; total_size_bytes?: number; entries: CacheEntryRecord[] }>(
      "/api/import/cache"
    ),
  updateCacheSettings: (offline_mode: boolean) =>
    req<{ offline_mode: boolean; cache_dir: string }>("/api/import/cache/settings", {
      method: "PATCH",
      body: JSON.stringify({ offline_mode }),
    }),
  downloadCacheModel: (modelId: string, opts?: { hf_token?: string; prefer_remote?: boolean; force?: boolean }) =>
    req<{
      downloaded: boolean;
      entry: CacheEntryRecord & { already_cached?: boolean; remote_fallback_reason?: string };
    }>(`/api/import/cache/${encodeURIComponent(modelId)}/download`, {
      method: "POST",
      body: JSON.stringify(opts ?? { prefer_remote: true, force: false }),
    }),
  verifyCache: (modelId: string) =>
    req<{ model_id: string; valid: boolean; expected_sha256?: string; actual_sha256?: string; reason?: string }>(
      `/api/import/cache/${encodeURIComponent(modelId)}/verify`,
      { method: "POST" }
    ),
  pruneCache: (modelId: string) =>
    req<{ deleted: boolean; model_id: string }>(`/api/import/cache/${encodeURIComponent(modelId)}`, { method: "DELETE" }),
  clearAllCache: () =>
    req<{ cleared: boolean; cleared_count: number; freed_bytes: number }>("/api/import/cache", { method: "DELETE" }),
  importZoo: (body: {
    model_id: string;
    offline_mode?: boolean;
    project_name?: string;
    adapt_head?: boolean;
    target_num_classes?: number;
    run_roundtrip?: boolean;
  }) =>
    req<{
      project: ProjectRecord;
      import_report: {
        source_format: string;
        model_id: string;
        family: string;
        license: string;
        fidelity_tier: string;
        roundtrip_claimed: boolean;
        roundtrip_report: RoundTripReport | null;
        head_adaptation?: HeadAdaptationProposal | null;
        warnings: string[];
        opaque_node_ids: string[];
        weight_map: WeightMapEntry[];
      };
    }>("/api/import/zoo", { method: "POST", body: JSON.stringify(body) }),
  importUpload: async (formData: FormData) => {
    const res = await fetch("/api/import/upload", { method: "POST", body: formData });
    if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
    return (await res.json()) as {
      project: ProjectRecord;
      import_report: {
        source_format: string;
        model_id: string;
        family: string;
        license: string;
        fidelity_tier: string;
        roundtrip_claimed: boolean;
        roundtrip_report: RoundTripReport | null;
        warnings: string[];
        opaque_node_ids: string[];
        weight_map: WeightMapEntry[];
      };
    };
  },
  adaptHead: (body: {
    graph: GraphDocument;
    task_card: TaskCard | null;
    target_num_classes?: number;
    weight_map?: WeightMapEntry[];
    apply?: boolean;
  }) =>
    req<{
      detected: boolean;
      error?: string;
      proposal?: HeadAdaptationProposal;
      graph: GraphDocument;
      weight_map: WeightMapEntry[];
    }>("/api/import/head-adapt", { method: "POST", body: JSON.stringify(body) }),
  analyzeEditImpact: (body: {
    graph: GraphDocument;
    node_id: string;
    new_arch_params?: Record<string, unknown>;
    action?: "edit" | "delete";
    weight_map?: WeightMapEntry[];
  }) =>
    req<{
      node_id: string;
      action: string;
      reused_params: number;
      reshaped_params: number;
      discarded_params: number;
      destructive: boolean;
    }>("/api/import/edit-impact", { method: "POST", body: JSON.stringify(body) }),
  applyFinetunePreset: (body: { graph: GraphDocument; preset: FineTunePreset; freeze_depth?: number }) =>
    req<{ preset: FineTunePreset; freeze_depth: number; frozen_nodes: number; trainable_nodes: number; graph: GraphDocument }>(
      "/api/finetune/apply-preset",
      { method: "POST", body: JSON.stringify(body) }
    ),
  listAudit: (params?: { action?: string; user_id?: string; limit?: number }) => {
    const sp = new URLSearchParams();
    if (params?.action) sp.set("action", params.action);
    if (params?.user_id) sp.set("user_id", params.user_id);
    if (params?.limit) sp.set("limit", String(params.limit));
    const qs = sp.toString();
    return req<AuditEntry[]>(`/api/admin/audit${qs ? `?${qs}` : ""}`);
  },
  getAdminSettings: () => req<AdminSettingsRecord>("/api/admin/settings"),
  updateAdminSettings: (body: {
    llm_endpoint?: string;
    llm_model?: string;
    llm_api_key?: string;
    copilot_context_window?: number;
    copilot_temperature?: number;
    default_quota_bytes?: number;
    default_concurrency_limit?: number;
  }) =>
    req<AdminSettingsRecord>("/api/admin/settings", { method: "PATCH", body: JSON.stringify(body) }),
  getIsolationHardening: () => req<IsolationHardeningSpec>("/api/admin/isolation-hardening"),
  copilotTools: () => req<{ tools: Array<{ name: string; description: string }> }>("/api/copilot/tools"),
  copilotTestConnection: (body?: { llm_endpoint?: string; llm_model?: string; llm_api_key?: string }) =>
    req<{ ok: boolean; endpoint?: string; model?: string; status_code?: number; latency_ms?: number; models?: string[]; error?: string }>(
      "/api/copilot/test-connection",
      { method: "POST", body: JSON.stringify(body ?? {}) }
    ),
  copilotChat: (body: {
    project_id?: string | null;
    graph: GraphDocument;
    task_card: TaskCard | null;
    dataset_draft?: DatasetDraft | null;
    prompt: string;
    preset?: CopilotPreset | null;
    selected_node_id?: string | null;
    target?: CodegenTarget;
    offline_only?: boolean;
    pasted_excerpt?: string | null;
  }) => req<CopilotChatResponse>("/api/copilot/chat", { method: "POST", body: JSON.stringify(body) }),
  copilotStream: async (
    body: {
      project_id?: string | null;
      graph: GraphDocument;
      task_card: TaskCard | null;
      dataset_draft?: DatasetDraft | null;
      prompt: string;
      preset?: CopilotPreset | null;
      selected_node_id?: string | null;
      target?: CodegenTarget;
      offline_only?: boolean;
      pasted_excerpt?: string | null;
    },
    signal: AbortSignal,
    onEvent: (ev: { event: string; data: unknown }) => void
  ): Promise<void> => {
    const hdrs: Record<string, string> = { "Content-Type": "application/json" };
    const csrf = getCookie("layerlab_csrf");
    if (csrf) hdrs["X-CSRF-Token"] = csrf;
    if (authTokenMemory) hdrs["Authorization"] = `Bearer ${authTokenMemory}`;
    const res = await fetch("/api/copilot/stream", {
      method: "POST",
      headers: hdrs,
      credentials: "include",
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok || !res.body) {
      throw new Error(`${res.status}: ${await res.text()}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx = buffer.indexOf("\n\n");
      while (idx !== -1) {
        const block = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        let evName = "message";
        let evData = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) evName = line.slice(6).trim();
          else if (line.startsWith("data:")) evData += line.slice(5).trim();
        }
        if (evData) {
          try {
            onEvent({ event: evName, data: JSON.parse(evData) });
          } catch {
            onEvent({ event: evName, data: evData });
          }
        }
        idx = buffer.indexOf("\n\n");
      }
    }
  },
  copilotApplyPatch: (body: {
    project_id?: string | null;
    graph: GraphDocument;
    task_card: TaskCard | null;
    patch: CopilotPatchProposal["patch"];
    audit_id?: number | null;
  }) =>
    req<{ accepted: boolean; graph: GraphDocument; eval: unknown }>("/api/copilot/patch/apply", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  copilotAudit: (projectId?: string) =>
    req<CopilotAuditRecord[]>(`/api/copilot/audit${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`),
  clearCopilotAudit: (projectId?: string) =>
    req<{ deleted: number }>(`/api/copilot/audit${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`, {
      method: "DELETE",
    }),
  setProjectCopilotOptOut: (projectId: string, optOut: boolean) =>
    req<{ project_id: string; copilot_audit_opt_out: boolean }>(`/api/projects/${projectId}/copilot-opt-out`, {
      method: "PATCH",
      body: JSON.stringify({ opt_out: optOut }),
    }),
  runGc: () => req<{ removed: string[]; removed_count: number; reclaimed_bytes: number }>("/api/admin/gc", { method: "POST" }),
  getMe: () => req<UserProfile>("/api/auth/me"),
  loginUser: (body: { email: string; password: string }) =>
    req<{ user: UserProfile; access_token: string; csrf_token: string }>("/api/auth/login", { method: "POST", body: JSON.stringify(body) }),
  registerUser: (body: { email: string; display_name: string; password: string; role?: "admin" | "member" }) =>
    req<{ user: UserProfile; access_token: string; csrf_token: string }>("/api/auth/register", { method: "POST", body: JSON.stringify(body) }),
  logoutUser: () => req<{ logged_out: boolean }>("/api/auth/logout", { method: "POST" }),
  listUsers: () => req<UserProfile[]>("/api/users"),
  updateUser: (userId: string, body: { quota_bytes?: number; concurrency_limit?: number; role?: string; is_active?: boolean }) =>
    req<UserProfile>(`/api/users/${userId}`, { method: "PATCH", body: JSON.stringify(body) }),
  shareProject: (projectId: string, userId: string, role: "owner" | "editor" | "viewer" | null) =>
    req<ProjectRecord>(`/api/projects/${projectId}/share`, { method: "POST", body: JSON.stringify({ user_id: userId, role }) }),
  acquireProjectLock: (projectId: string) =>
    req<{ locked: boolean; lock: ProjectLockInfo }>(`/api/projects/${projectId}/lock/acquire`, { method: "POST" }),
  heartbeatProjectLock: (projectId: string) =>
    req<{ locked: boolean; lock: ProjectLockInfo }>(`/api/projects/${projectId}/lock/heartbeat`, { method: "POST" }),
  releaseProjectLock: (projectId: string) =>
    req<{ released: boolean }>(`/api/projects/${projectId}/lock`, { method: "DELETE" }),
  forkProject: (projectId: string, name?: string) =>
    req<ProjectRecord>(`/api/projects/${projectId}/fork`, { method: "POST", body: JSON.stringify({ name }) }),
  listQueue: () => req<QueueJobRecord[]>("/api/queue"),
  setQueuePriority: (jobId: string, priority: number) =>
    req<QueueJobRecord>(`/api/queue/${jobId}/priority`, { method: "POST", body: JSON.stringify({ priority }) }),
  compareRuns: (runIds: string[]) =>
    req<RunComparisonResponse>("/api/runs/compare", { method: "POST", body: JSON.stringify({ run_ids: runIds }) }),
  exportComparisonUrl: (runIds: string[], format: "markdown" | "json") =>
    `/api/runs/compare/export?run_ids=${encodeURIComponent(runIds.join(","))}&format=${format}`,
  probePropagation: (body: {
    graph: GraphDocument;
    task_card: TaskCard | null;
    project_id?: string;
    dataset_id?: string;
    split?: "train" | "val" | "test";
    sample_index?: number;
    batch_size?: number;
  }) => req<PropagationProbeReport>("/api/probe/propagation", { method: "POST", body: JSON.stringify(body) }),
};
