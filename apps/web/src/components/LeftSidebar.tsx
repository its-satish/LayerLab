import React, { useMemo, useState } from "react";
import type {
  DatasetDraft,
  GraphDocument,
  GraphEvalResult,
  LayerDescriptor,
  Modality,
  TaskCard,
  TaskKind,
  TensorLayout,
} from "@layerlab/protocol";
import { CatalogIndex, formatShape } from "@layerlab/shape-engine";
import { CATEGORY_COLORS } from "../lib/theme";
import type { DatasetRecord, ProjectRecord, ProjectSummary, SampleDatasetKind, TemplateSummary } from "../lib/api";
import { DatasetStudioPanel, type DatasetIngestOptions, type DatasetReprofileOptions } from "./DatasetStudioPanel";
import { AlertCircle, Check, CheckCircle2, Database, Download, FolderKanban, FolderPlus, Layers, Lock, Pencil, Plus, Search, Star, Trash2, Upload, X } from "lucide-react";

export type RailTab = "catalog" | "outline" | "dataset" | "projects";

interface LeftSidebarProps {
  activeTab: RailTab;
  catalog: LayerDescriptor[];
  catalogIndex: CatalogIndex;
  graph: GraphDocument;
  evalResult: GraphEvalResult | null;
  selectedIds: string[];
  onSelect: (ids: string[]) => void;
  onAddLayer: (desc: LayerDescriptor) => void;
  datasetDraft: DatasetDraft | null;
  taskCard: TaskCard | null;
  onSaveDraft: (draft: DatasetDraft) => void;
  datasets: DatasetRecord[];
  datasetLoading: boolean;
  onCreateSampleDataset: (kind: SampleDatasetKind) => Promise<void>;
  onUploadDataset: (name: string, files: FileList, opts: DatasetIngestOptions) => Promise<void>;
  onIngestLocalDataset?: (name: string, path: string, opts: DatasetIngestOptions) => Promise<void>;
  onDedupeDataset: (datasetId: string, mode?: "exact" | "phash" | "both" | "group_lock", phashThreshold?: number) => Promise<void>;
  onReprofileDataset?: (datasetId: string, opts: DatasetReprofileOptions) => Promise<void>;
  onPreviewDataset?: (dataset: DatasetRecord) => void;
  onBindDataset: (datasetId: string) => Promise<void>;
  onRenameDataset?: (datasetId: string, name: string) => Promise<void>;
  onDeleteDataset?: (datasetId: string) => Promise<void>;
  onOpenBaselines: () => void;
  projects: ProjectSummary[];
  activeProject: ProjectRecord | null;
  templates: TemplateSummary[];
  onSwitchProject: (id: string) => void;
  onCreateProject: (name: string, templateId: string | null) => void;
  onRenameProject?: (id: string, name: string) => Promise<void>;
  onDeleteProject?: (id: string) => Promise<void>;
  onExportLayerLab: () => void;
  onImportLayerLab: (file: File) => void;
  searchInputRef: React.RefObject<HTMLInputElement | null>;
  onClosePanel?: () => void;
}

const TASK_OPTIONS: Array<{ task: TaskKind; modality: Modality; layout: TensorLayout; defaultShape: Array<number | string> }> = [
  { task: "image_classification", modality: "image", layout: "NCHW", defaultShape: ["B", 3, 224, 224] },
  { task: "text_classification", modality: "text", layout: "BTD", defaultShape: ["B", 128] },
  { task: "tabular_classification", modality: "tabular", layout: "BD", defaultShape: ["B", 32] },
  { task: "tabular_regression", modality: "tabular", layout: "BD", defaultShape: ["B", 16] },
  { task: "object_detection", modality: "image", layout: "NCHW", defaultShape: ["B", 3, 512, 512] },
  { task: "semantic_segmentation", modality: "image", layout: "NCHW", defaultShape: ["B", 3, 256, 256] },
  { task: "audio_classification", modality: "audio", layout: "BCL", defaultShape: ["B", 1, 16000] },
];

export const LeftSidebar: React.FC<LeftSidebarProps> = ({
  activeTab,
  catalogIndex,
  graph,
  evalResult,
  selectedIds,
  onSelect,
  onAddLayer,
  datasetDraft,
  taskCard,
  onSaveDraft,
  datasets,
  datasetLoading,
  onCreateSampleDataset,
  onUploadDataset,
  onIngestLocalDataset,
  onDedupeDataset,
  onReprofileDataset,
  onPreviewDataset,
  onBindDataset,
  onRenameDataset,
  onDeleteDataset,
  onOpenBaselines,
  projects,
  activeProject,
  templates,
  onSwitchProject,
  onCreateProject,
  onRenameProject,
  onDeleteProject,
  onExportLayerLab,
  onImportLayerLab,
  searchInputRef,
  onClosePanel,
}) => {
  const [query, setQuery] = useState("");
  const [taskFilter, setTaskFilter] = useState<"all" | "vision" | "text" | "tabular" | "audio">("all");
  const [showAllCompat, setShowAllCompat] = useState(true);
  const [favorites, setFavorites] = useState<Set<string>>(() => new Set(["conv2d", "linear", "multihead_attention", "residual_add"]));
  const [newProjName, setNewProjName] = useState("");
  const [newProjTpl, setNewProjTpl] = useState("resnet_block");
  const [datasetMode, setDatasetMode] = useState<"studio" | "draft">("studio");
  const [editingProjId, setEditingProjId] = useState<string | null>(null);
  const [editingProjName, setEditingProjName] = useState("");
  const [confirmDeleteProjId, setConfirmDeleteProjId] = useState<string | null>(null);
  const [busyProjId, setBusyProjId] = useState<string | null>(null);
  const [hoveredDescId, setHoveredDescId] = useState<string | null>(null);
  const hoverTimerRef = React.useRef<number | null>(null);

  React.useEffect(() => {
    return () => {
      if (hoverTimerRef.current !== null) {
        window.clearTimeout(hoverTimerRef.current);
      }
    };
  }, []);

  // Local Dataset Draft form state
  const [draftForm, setDraftForm] = useState<DatasetDraft>(() =>
    datasetDraft ?? {
      dataset_id: "ds_draft_custom",
      name: "Untitled Dataset Draft",
      modality: "image",
      task: "image_classification",
      input_layout: "NCHW",
      input_shape: ["B", 3, 224, 224],
      num_classes: 10,
      class_names: [],
      split_strategy: "stratified",
      split_ratios: [0.7, 0.15, 0.15],
      is_provisional: true,
    }
  );

  React.useEffect(() => {
    if (datasetDraft) setDraftForm(datasetDraft);
  }, [datasetDraft]);

  const selectedNodeId = selectedIds[0];
  const upstreamSpec = useMemo(() => {
    if (!selectedNodeId || !evalResult) return null;
    const nr = evalResult.nodes[selectedNodeId];
    return nr ? Object.values(nr.outputs)[0] ?? null : null;
  }, [selectedNodeId, evalResult]);

  const filteredLayers = useMemo(() => {
    const matches = catalogIndex.search(query, taskFilter);
    return matches
      .map((layer) => ({
        layer,
        compat: catalogIndex.checkCompatibility(layer, upstreamSpec, taskCard),
      }))
      .filter((item) => showAllCompat || item.compat.compatible)
      .sort((a, b) => {
        const af = favorites.has(a.layer.id) ? 0 : 1;
        const bf = favorites.has(b.layer.id) ? 0 : 1;
        if (af !== bf) return af - bf;
        if (a.compat.compatible !== b.compat.compatible) return a.compat.compatible ? -1 : 1;
        return 0;
      });
  }, [catalogIndex, query, taskFilter, upstreamSpec, taskCard, showAllCompat, favorites]);

  const topoNodes = useMemo(() => {
    const map = new Map(graph.nodes.map((n) => [n.id, n]));
    const order = evalResult?.topo_order ?? graph.nodes.map((n) => n.id);
    return order.map((id) => map.get(id)).filter(Boolean);
  }, [graph.nodes, evalResult]);

  if (activeTab === "catalog") {
    return (
      <aside className="left-panel" aria-label="Layer Catalog">
        <div className="panel-header">
          <span>Catalog ({filteredLayers.length})</span>
          <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="badge mono">v{catalogIndex.version}</span>
            {onClosePanel && (
              <button className="btn btn-ghost" style={{ height: 22, padding: "0 4px" }} onClick={onClosePanel} aria-label="Collapse sidebar">
                <X size={13} />
              </button>
            )}
          </div>
        </div>
        <div style={{ padding: "10px 10px 8px", borderBottom: "1px solid var(--border)", display: "grid", gap: 8 }}>
          <div style={{ position: "relative" }}>
            <Search size={13} style={{ position: "absolute", left: 9, top: 9, color: "var(--text-lo)" }} />
            <input
              ref={searchInputRef}
              className="input-field"
              style={{ paddingLeft: 28 }}
              placeholder={`Search ${catalogIndex.layers.length} layers... (/)`}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Search layer catalog"
            />
          </div>
          <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
            {(["all", "vision", "text", "tabular", "audio"] as const).map((t) => (
              <button
                key={t}
                className={`btn ${taskFilter === t ? "btn-primary" : ""}`}
                style={{ height: 24, padding: "0 8px", fontSize: 11, textTransform: "capitalize" }}
                onClick={() => setTaskFilter(t)}
              >
                {t}
              </button>
            ))}
          </div>
          <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, color: "var(--text-mid)", cursor: "pointer" }}>
            <input type="checkbox" checked={showAllCompat} onChange={(e) => setShowAllCompat(e.target.checked)} />
            Show incompatible layers with math reasons
          </label>
        </div>

        <div className="panel-scroll" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          {filteredLayers.map(({ layer, compat }) => {
            const accent = CATEGORY_COLORS[layer.category];
            const isFav = favorites.has(layer.id);
            return (
              <div
                key={layer.id}
                draggable={compat.compatible}
                onMouseEnter={() => {
                  if (hoverTimerRef.current !== null) {
                    window.clearTimeout(hoverTimerRef.current);
                  }
                  setHoveredDescId(null);
                  hoverTimerRef.current = window.setTimeout(() => {
                    setHoveredDescId(layer.id);
                    hoverTimerRef.current = null;
                  }, 1050);
                }}
                onMouseLeave={() => {
                  if (hoverTimerRef.current !== null) {
                    window.clearTimeout(hoverTimerRef.current);
                    hoverTimerRef.current = null;
                  }
                  setHoveredDescId((cur) => (cur === layer.id ? null : cur));
                }}
                onDragStart={(e) => {
                  if (!compat.compatible) {
                    e.preventDefault();
                    return;
                  }
                  e.dataTransfer.setData("application/layerlab-layer", layer.id);
                  e.dataTransfer.setData("text/plain", layer.id);
                  e.dataTransfer.effectAllowed = "copy";
                }}
                style={{
                  border: "1px solid var(--border)",
                  borderLeft: `3px solid ${compat.compatible ? accent : "var(--border)"}`,
                  borderRadius: 8,
                  padding: "7px 9px",
                  background: compat.compatible ? "var(--elevated)" : "var(--bg)",
                  opacity: compat.compatible ? 1 : 0.52,
                  cursor: compat.compatible ? "grab" : "not-allowed",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                  <div style={{ fontWeight: 600, fontSize: 12, display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                    <span>{layer.name}</span>
                    {layer.phase === "P8" && <span className="badge" style={{ fontSize: 9 }}>P8</span>}
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
                    <button
                      className="btn-ghost"
                      style={{ border: "none", padding: 2, background: "transparent" }}
                      onClick={() => {
                        const next = new Set(favorites);
                        if (isFav) next.delete(layer.id);
                        else next.add(layer.id);
                        setFavorites(next);
                      }}
                      title="Toggle favorite"
                      aria-label={`Toggle favorite for ${layer.name}`}
                    >
                      <Star size={12} fill={isFav ? "var(--warn)" : "none"} color={isFav ? "var(--warn)" : "var(--text-lo)"} />
                    </button>
                    <button
                      className="btn"
                      style={{ height: 22, width: 22, padding: 0, justifyContent: "center" }}
                      disabled={!compat.compatible}
                      onClick={() => onAddLayer(layer)}
                      title={compat.compatible ? "Insert onto canvas" : compat.reason}
                      aria-label={compat.compatible ? `Insert ${layer.name}` : compat.reason}
                    >
                      <Plus size={12} />
                    </button>
                  </div>
                </div>
                {hoveredDescId === layer.id && (
                  <div style={{ fontSize: 11, color: "var(--text-mid)", marginTop: 4 }}>
                    {compat.compatible ? layer.docs.summary : <span style={{ color: "var(--error)" }}>{compat.code}: {compat.reason}</span>}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </aside>
    );
  }

  if (activeTab === "outline") {
    return (
      <aside className="left-panel" aria-label="Structural Outline">
        <div className="panel-header">
          <span>Structural Outline</span>
          <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="badge mono">{topoNodes.length} nodes</span>
            {onClosePanel && (
              <button className="btn btn-ghost" style={{ height: 22, padding: "0 4px" }} onClick={onClosePanel} aria-label="Collapse sidebar">
                <X size={13} />
              </button>
            )}
          </div>
        </div>
        <div className="panel-scroll" role="tree" aria-label="Graph topological outline">
          {topoNodes.map((n, idx) => {
            if (!n) return null;
            const desc = catalogIndex.get(n.catalog_id);
            const nr = evalResult?.nodes[n.id];
            const outSpec = nr ? Object.values(nr.outputs)[0] : undefined;
            const isSel = selectedIds.includes(n.id);
            return (
              <button
                key={n.id}
                role="treeitem"
                aria-selected={isSel}
                aria-label={`${idx + 1}. ${n.label || desc?.name || n.catalog_id}, output ${outSpec ? formatShape(outSpec.dims) : "unconnected"}, status ${nr?.status ?? "valid"}`}
                onClick={() => onSelect([n.id])}
                onKeyDown={(e) => {
                  const prevNode = topoNodes[idx - 1];
                  const nextNode = topoNodes[idx + 1];
                  if (e.key === "ArrowDown" && nextNode) {
                    e.preventDefault();
                    onSelect([nextNode.id]);
                    (e.currentTarget.nextElementSibling as HTMLElement | null)?.focus();
                  } else if (e.key === "ArrowUp" && prevNode) {
                    e.preventDefault();
                    onSelect([prevNode.id]);
                    (e.currentTarget.previousElementSibling as HTMLElement | null)?.focus();
                  }
                }}
                style={{
                  width: "100%",
                  textAlign: "left",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  padding: "7px 8px",
                  marginBottom: 4,
                  borderRadius: 6,
                  border: `1px solid ${isSel ? "var(--primary)" : "var(--border-subtle)"}`,
                  background: isSel ? "var(--primary-glow)" : "var(--elevated)",
                }}
              >
                <div style={{ minWidth: 0 }}>
                  <div style={{ fontSize: 12, fontWeight: 600, display: "flex", alignItems: "center", gap: 6 }}>
                    <span className="mono" style={{ color: "var(--text-lo)", fontSize: 10 }}>{idx + 1}.</span>
                    <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {n.label || desc?.name || n.catalog_id}
                    </span>
                  </div>
                  <div className="mono" style={{ fontSize: 10.5, color: "var(--cyan)", marginTop: 2 }}>
                    {outSpec ? formatShape(outSpec.dims) : "unconnected"}
                  </div>
                </div>
                <span style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 10 }} className="mono">
                  {nr?.status === "error" ? (
                    <>
                      <AlertCircle size={13} color="var(--error)" /> ERR
                    </>
                  ) : (
                    <>
                      <CheckCircle2 size={13} color="var(--success)" /> OK
                    </>
                  )}
                </span>
              </button>
            );
          })}
        </div>
      </aside>
    );
  }

  if (activeTab === "dataset") {
    const isBound = Boolean(activeProject?.dataset_id);
    return (
      <aside className="left-panel" aria-label="Dataset Studio and Draft">
        <div className="panel-header">
          <span>Dataset Studio & Task Card</span>
          <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <span className="badge" style={{ color: isBound ? "var(--success)" : "var(--warn)" }}>
              {isBound ? "Bound" : "Provisional"}
            </span>
            {onClosePanel && (
              <button className="btn btn-ghost" style={{ height: 22, padding: "0 4px" }} onClick={onClosePanel} aria-label="Collapse sidebar">
                <X size={13} />
              </button>
            )}
          </div>
        </div>
        <div style={{ padding: "8px 10px", borderBottom: "1px solid var(--border)", minWidth: 0 }}>
          <div className="segmented" style={{ width: "100%", maxWidth: "100%", display: "flex" }}>
            <button
              style={{ flex: 1, minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", padding: "3px 6px", fontSize: 11 }}
              className={datasetMode === "studio" ? "active" : ""}
              onClick={() => setDatasetMode("studio")}
            >
              Studio & Upload
            </button>
            <button
              style={{ flex: 1, minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", padding: "3px 6px", fontSize: 11 }}
              className={datasetMode === "draft" ? "active" : ""}
              onClick={() => setDatasetMode("draft")}
            >
              Draft Contract
            </button>
          </div>
        </div>
        <div className="panel-scroll" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {datasetMode === "studio" ? (
            <DatasetStudioPanel
              datasets={datasets}
              activeProject={activeProject}
              loading={datasetLoading}
              onCreateSample={onCreateSampleDataset}
              onUploadFiles={onUploadDataset}
              onIngestLocalPath={onIngestLocalDataset}
              onDedupe={onDedupeDataset}
              onReprofile={onReprofileDataset}
              onPreviewDataset={onPreviewDataset}
              onBindToProject={onBindDataset}
              onRenameDataset={onRenameDataset}
              onDeleteDataset={onDeleteDataset}
              onOpenBaselines={onOpenBaselines}
            />
          ) : (
            <>
              <div style={{ fontSize: 11.5, color: "var(--text-mid)" }}>
                Soft gate (`FR-M10-10`): declare modality, task, input spec, and classes to lock your Input and Head before binding files.
              </div>

          <label style={{ display: "grid", gap: 4, fontSize: 11.5 }}>
            <span style={{ color: "var(--text-mid)" }}>Draft Name</span>
            <input
              className="input-field"
              value={draftForm.name}
              onChange={(e) => setDraftForm({ ...draftForm, name: e.target.value })}
            />
          </label>

          <label style={{ display: "grid", gap: 4, fontSize: 11.5 }}>
            <span style={{ color: "var(--text-mid)" }}>Task & Modality</span>
            <select
              className="input-field"
              value={draftForm.task}
              onChange={(e) => {
                const opt = TASK_OPTIONS.find((o) => o.task === e.target.value)!;
                setDraftForm({
                  ...draftForm,
                  task: opt.task,
                  modality: opt.modality,
                  input_layout: opt.layout,
                  input_shape: opt.defaultShape,
                });
              }}
            >
              {TASK_OPTIONS.map((o) => (
                <option key={o.task} value={o.task}>
                  {o.task} ({o.modality})
                </option>
              ))}
            </select>
          </label>

          <label style={{ display: "grid", gap: 4, fontSize: 11.5 }}>
            <span style={{ color: "var(--text-mid)" }}>Input Shape ({draftForm.input_layout})</span>
            <input
              className="input-field mono"
              value={draftForm.input_shape.join(", ")}
              onChange={(e) => {
                const parsed = e.target.value
                  .split(",")
                  .map((s) => s.trim())
                  .filter(Boolean)
                  .map((s) => (/^\d+$/.test(s) ? parseInt(s, 10) : s));
                if (parsed.length > 0) setDraftForm({ ...draftForm, input_shape: parsed });
              }}
            />
          </label>

          <label style={{ display: "grid", gap: 4, fontSize: 11.5 }}>
            <span style={{ color: "var(--text-mid)" }}>Classes / Targets</span>
            <input
              type="number"
              min={1}
              className="input-field mono"
              value={draftForm.num_classes}
              onChange={(e) => setDraftForm({ ...draftForm, num_classes: Math.max(1, parseInt(e.target.value || "1", 10)) })}
            />
          </label>

          <button className="btn btn-primary" onClick={() => onSaveDraft(draftForm)}>
            <Database size={13} /> Lock Task Card & Sync
          </button>

          {taskCard && (
            <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 6 }}>
              <div style={{ fontWeight: 600, fontSize: 12, display: "flex", alignItems: "center", gap: 6 }}>
                <Lock size={12} color="var(--primary)" /> Active Task Card
              </div>
              <div className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
                Head: <span style={{ color: "var(--text-hi)" }}>{taskCard.required_head}</span>
              </div>
              <div className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
                Input: <span style={{ color: "var(--cyan)" }}>{taskCard.locked_input_layout} ({taskCard.locked_input_shape.join("×")})</span>
              </div>
              <div className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
                Classes: <span style={{ color: "var(--text-hi)" }}>{taskCard.num_classes}</span>
              </div>
              <div style={{ fontSize: 11, color: "var(--text-lo)" }}>
                Losses: {taskCard.losses.join(", ")}
              </div>
              <div style={{ fontSize: 11, color: "var(--text-lo)" }}>
                Metrics: {taskCard.metrics.join(", ")}
              </div>
            </div>
          )}
            </>
          )}
        </div>
      </aside>
    );
  }

  return (
    <aside className="left-panel" aria-label="Projects and .layerlab">
      <div className="panel-header">
        <span>Projects & Snapshots</span>
        {onClosePanel && (
          <button className="btn btn-ghost" style={{ height: 22, padding: "0 4px" }} onClick={onClosePanel} aria-label="Collapse sidebar">
            <X size={13} />
          </button>
        )}
      </div>
      <div className="panel-scroll" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div style={{ display: "grid", gap: 6, padding: 10, background: "var(--elevated)", borderRadius: 8, border: "1px solid var(--border)" }}>
          <div style={{ fontWeight: 600, fontSize: 12 }}>New Project</div>
          <input
            className="input-field"
            placeholder="Project name..."
            value={newProjName}
            onChange={(e) => setNewProjName(e.target.value)}
          />
          <select className="input-field" value={newProjTpl} onChange={(e) => setNewProjTpl(e.target.value)}>
            {templates.map((t) => (
              <option key={t.id} value={t.id}>
                Template: {t.name}
              </option>
            ))}
            <option value="">Blank Project</option>
          </select>
          <button
            className="btn btn-primary"
            onClick={() => {
              onCreateProject(newProjName.trim() || "New Architecture", newProjTpl || null);
              setNewProjName("");
            }}
          >
            <FolderPlus size={13} /> Create Project
          </button>
        </div>

        <div style={{ display: "flex", gap: 6 }}>
          <button className="btn" style={{ flex: 1 }} onClick={onExportLayerLab}>
            <Download size={13} /> Export .layerlab
          </button>
          <label className="btn" style={{ flex: 1, cursor: "pointer", justifyContent: "center" }}>
            <Upload size={13} /> Import
            <input
              type="file"
              accept=".json,.layerlab.json"
              style={{ display: "none" }}
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onImportLayerLab(f);
                e.target.value = "";
              }}
            />
          </label>
        </div>

        <div style={{ fontWeight: 600, fontSize: 11, color: "var(--text-lo)", textTransform: "uppercase" }}>
          Workspace Projects
        </div>
        <div style={{ display: "grid", gap: 5 }}>
          {projects.map((p) => {
            const active = activeProject?.id === p.id;
            const isEditing = editingProjId === p.id;
            const isConfirmDelete = confirmDeleteProjId === p.id;
            const isBusy = busyProjId === p.id;
            const submitRename = async () => {
              const trimmed = editingProjName.trim();
              if (!trimmed || !onRenameProject || isBusy) {
                setEditingProjId(null);
                return;
              }
              setBusyProjId(p.id);
              try {
                await onRenameProject(p.id, trimmed);
                setEditingProjId(null);
              } finally {
                setBusyProjId(null);
              }
            };
            const submitDelete = async () => {
              if (!onDeleteProject || isBusy) return;
              setBusyProjId(p.id);
              try {
                await onDeleteProject(p.id);
                setConfirmDeleteProjId(null);
              } finally {
                setBusyProjId(null);
              }
            };
            return (
              <div
                key={p.id}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                  padding: "7px 8px 7px 10px",
                  borderRadius: 7,
                  border: `1px solid ${active ? "var(--primary)" : "var(--border)"}`,
                  background: active ? "var(--primary-glow)" : "var(--elevated)",
                  opacity: isBusy ? 0.6 : 1,
                }}
              >
                {isEditing ? (
                  <div style={{ display: "flex", alignItems: "center", gap: 4, flex: 1, minWidth: 0 }}>
                    <input
                      className="input-field"
                      value={editingProjName}
                      autoFocus
                      disabled={isBusy}
                      aria-label={`Rename ${p.name}`}
                      style={{ flex: 1, minWidth: 0, height: 26, fontSize: 12, padding: "2px 6px" }}
                      onChange={(e) => setEditingProjName(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") void submitRename();
                        if (e.key === "Escape") setEditingProjId(null);
                      }}
                    />
                    <button
                      type="button"
                      className="btn btn-ghost"
                      title="Save name"
                      aria-label="Save project name"
                      disabled={isBusy || !editingProjName.trim()}
                      onClick={() => void submitRename()}
                      style={{ color: "var(--success)", width: 24, height: 24, padding: 0, justifyContent: "center" }}
                    >
                      <Check size={13} />
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost"
                      title="Cancel rename"
                      aria-label="Cancel rename"
                      disabled={isBusy}
                      onClick={() => setEditingProjId(null)}
                      style={{ width: 24, height: 24, padding: 0, justifyContent: "center" }}
                    >
                      <X size={13} />
                    </button>
                  </div>
                ) : (
                  <>
                    <button
                      type="button"
                      onClick={() => onSwitchProject(p.id)}
                      style={{
                        flex: 1,
                        minWidth: 0,
                        textAlign: "left",
                        background: "transparent",
                        border: "none",
                        padding: 0,
                        color: "inherit",
                        cursor: "pointer",
                      }}
                    >
                      <div style={{ fontWeight: 600, fontSize: 12, display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                        <FolderKanban size={12} color={active ? "var(--primary)" : "var(--text-lo)"} style={{ flexShrink: 0 }} />
                        <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{p.name}</span>
                      </div>
                      <div className="mono" style={{ fontSize: 10.5, color: "var(--text-lo)", marginTop: 2, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {p.task ?? "Draftless"}
                      </div>
                    </button>

                    <div style={{ display: "flex", alignItems: "center", gap: 2, flexShrink: 0 }}>
                      {isConfirmDelete ? (
                        <>
                          <button
                            type="button"
                            className="btn"
                            disabled={isBusy}
                            onClick={() => void submitDelete()}
                            aria-label={`Confirm delete ${p.name}`}
                            style={{
                              height: 22,
                              padding: "0 6px",
                              fontSize: 10.5,
                              color: "#fff",
                              background: "var(--error)",
                              borderColor: "var(--error)",
                            }}
                          >
                            Delete
                          </button>
                          <button
                            type="button"
                            className="btn btn-ghost"
                            title="Cancel delete"
                            aria-label="Cancel delete"
                            disabled={isBusy}
                            onClick={() => setConfirmDeleteProjId(null)}
                            style={{ width: 22, height: 22, padding: 0, justifyContent: "center" }}
                          >
                            <X size={12} />
                          </button>
                        </>
                      ) : (
                        <>
                          {onRenameProject && (
                            <button
                              type="button"
                              className="btn btn-ghost"
                              title="Rename project"
                              aria-label={`Rename project ${p.name}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                setConfirmDeleteProjId(null);
                                setEditingProjId(p.id);
                                setEditingProjName(p.name);
                              }}
                              style={{ width: 24, height: 24, padding: 0, justifyContent: "center" }}
                            >
                              <Pencil size={12} />
                            </button>
                          )}
                          {onDeleteProject && (
                            <button
                              type="button"
                              className="btn btn-ghost"
                              title="Delete project"
                              aria-label={`Delete project ${p.name}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                setEditingProjId(null);
                                setConfirmDeleteProjId(p.id);
                              }}
                              style={{ width: 24, height: 24, padding: 0, justifyContent: "center", color: "var(--error)" }}
                            >
                              <Trash2 size={12} />
                            </button>
                          )}
                        </>
                      )}
                    </div>
                  </>
                )}
              </div>
            );
          })}
        </div>

        {activeProject && (
          <>
            <div style={{ fontWeight: 600, fontSize: 11, color: "var(--text-lo)", textTransform: "uppercase", marginTop: 4 }}>
              Version Snapshots ({activeProject.versions.length})
            </div>
            <div style={{ display: "grid", gap: 4 }}>
              {activeProject.versions.map((v) => (
                <div key={v.id} style={{ padding: "6px 8px", borderRadius: 6, background: "var(--bg)", border: "1px solid var(--border-subtle)" }}>
                  <div style={{ fontSize: 11.5, fontWeight: 500 }}>{v.note}</div>
                  <div className="mono" style={{ fontSize: 10, color: "var(--text-lo)" }}>
                    {v.id} · {new Date(v.created_at).toLocaleTimeString()}
                  </div>
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </aside>
  );
};
