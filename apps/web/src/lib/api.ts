import type {
  DatasetDraft,
  GraphDocument,
  InverseSolveResult,
  LayerDescriptor,
  ProjectFile,
  TaskCard,
} from "@layerlab/protocol";

export interface ProjectSummary {
  id: string;
  name: string;
  current_version_id: string;
  task: string | null;
  modality: string | null;
  created_at: string;
  updated_at: string;
}

export interface ProjectRecord {
  id: string;
  name: string;
  owner_id: string;
  current_version_id: string;
  has_uncommitted_autosave: boolean;
  dataset_draft: DatasetDraft | null;
  task_card: TaskCard | null;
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

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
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
  validateL3: (body: { project_id?: string; version_id?: string; graph: GraphDocument; task_card: TaskCard | null }) =>
    req<L3ValidationReport>("/api/validate/l3", {
      method: "POST",
      body: JSON.stringify(body),
    }),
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
};
