import React, { useEffect, useState } from "react";
import type { DatasetRecord, ProjectRecord, SampleDatasetKind } from "../lib/api";
import { AlertTriangle, Check, CheckCircle2, Database, Eye, FolderOpen, Pencil, RefreshCw, Sliders, Sparkles, Trash2, Upload, Wand2, X } from "lucide-react";

export interface DatasetIngestOptions {
  targetSize: number;
  maxSeq: number;
  strategy: string;
  splitRatios: [number, number, number];
  overrideModality?: string | null;
  overrideTask?: string | null;
  labelColumn?: string | null;
  groupColumn?: string | null;
  windowSize?: number;
  windowStride?: number;
}

export interface DatasetReprofileOptions extends DatasetIngestOptions {
  dedupe: boolean;
  dedupeMode: "exact" | "phash" | "both" | "group_lock";
  phashThreshold: number;
}

interface DatasetStudioPanelProps {
  datasets: DatasetRecord[];
  activeProject: ProjectRecord | null;
  loading: boolean;
  onCreateSample: (kind: SampleDatasetKind) => Promise<void>;
  onUploadFiles: (name: string, files: FileList, opts: DatasetIngestOptions) => Promise<void>;
  onIngestLocalPath?: (name: string, path: string, opts: DatasetIngestOptions) => Promise<void>;
  onDedupe: (datasetId: string, mode?: "exact" | "phash" | "both" | "group_lock", phashThreshold?: number) => Promise<void>;
  onReprofile?: (datasetId: string, opts: DatasetReprofileOptions) => Promise<void>;
  onPreviewDataset?: (dataset: DatasetRecord) => void;
  onBindToProject: (datasetId: string) => Promise<void>;
  onRenameDataset?: (datasetId: string, name: string) => Promise<void>;
  onDeleteDataset?: (datasetId: string) => Promise<void>;
  onOpenBaselines: () => void;
}

export const DatasetStudioPanel: React.FC<DatasetStudioPanelProps> = ({
  datasets,
  activeProject,
  loading,
  onCreateSample,
  onUploadFiles,
  onIngestLocalPath,
  onDedupe,
  onReprofile,
  onPreviewDataset,
  onBindToProject,
  onRenameDataset,
  onDeleteDataset,
  onOpenBaselines,
}) => {
  const projectImgSize = (() => {
    const s = activeProject?.dataset_draft?.input_shape;
    const h = Array.isArray(s) && s.length === 4 ? Number(s[2]) : NaN;
    return Number.isFinite(h) && h >= 16 && h <= 512 ? h : 48;
  })();

  const [selectedId, setSelectedId] = useState<string | null>(activeProject?.dataset_id ?? datasets[0]?.id ?? null);
  const [uploadName, setUploadName] = useState("My Custom Dataset");
  const [localPath, setLocalPath] = useState("");
  const [targetSize, setTargetSize] = useState(projectImgSize);
  const [maxSeq, setMaxSeq] = useState(64);
  const [strategy, setStrategy] = useState("stratified");
  const [trainPct, setTrainPct] = useState(70);
  const [valPct, setValPct] = useState(15);
  const [testPct, setTestPct] = useState(15);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [overrideModality, setOverrideModality] = useState("");
  const [overrideTask, setOverrideTask] = useState("");
  const [labelCol, setLabelCol] = useState("");
  const [groupCol, setGroupCol] = useState("");
  const [windowSize, setWindowSize] = useState(32);
  const [windowStride, setWindowStride] = useState(8);
  const [dedupeMode, setDedupeMode] = useState<"exact" | "phash" | "both" | "group_lock">("both");
  const [phashThreshold, setPhashThreshold] = useState(4);
  const [editingDsId, setEditingDsId] = useState<string | null>(null);
  const [editingDsName, setEditingDsName] = useState("");
  const [confirmDeleteDsId, setConfirmDeleteDsId] = useState<string | null>(null);
  const [busyDsId, setBusyDsId] = useState<string | null>(null);

  useEffect(() => {
    setTargetSize(projectImgSize);
  }, [activeProject?.id, projectImgSize]);

  const ratioSum = trainPct + valPct + testPct;
  const currentIngestOpts: DatasetIngestOptions = {
    targetSize,
    maxSeq,
    strategy,
    splitRatios: [Math.max(1, trainPct), Math.max(0, valPct), Math.max(0, testPct)],
    overrideModality: overrideModality || null,
    overrideTask: overrideTask || null,
    labelColumn: labelCol.trim() || null,
    groupColumn: groupCol.trim() || null,
    windowSize,
    windowStride,
  };

  const activeDs =
    datasets.find((d) => d.id === selectedId) ??
    datasets.find((d) => d.id === activeProject?.dataset_id) ??
    datasets[0] ??
    null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10, minWidth: 0, maxWidth: "100%" }}>
      <div style={{ padding: 9, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "flex", flexDirection: "column", gap: 6, minWidth: 0 }}>
        <div style={{ fontWeight: 600, fontSize: 11.5, display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <Sparkles size={12} color="var(--primary)" style={{ flexShrink: 0 }} /> Bundled Sample Datasets
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(84px, 1fr))", gap: 5, minWidth: 0 }}>
          <button className="btn" style={{ fontSize: 11, whiteSpace: "normal", height: "auto", minHeight: 28, padding: "4px 6px", justifyContent: "center" }} disabled={loading} onClick={() => onCreateSample("vision_shapes")}>
            Vision Shapes
          </button>
          <button className="btn" style={{ fontSize: 11, whiteSpace: "normal", height: "auto", minHeight: 28, padding: "4px 6px", justifyContent: "center" }} disabled={loading} onClick={() => onCreateSample("text_topics")}>
            Text Topics
          </button>
          <button className="btn" style={{ fontSize: 11, whiteSpace: "normal", height: "auto", minHeight: 28, padding: "4px 6px", justifyContent: "center" }} disabled={loading} onClick={() => onCreateSample("tabular_synth")}>
            Tabular 3-Cls
          </button>
          <button className="btn" style={{ fontSize: 11, whiteSpace: "normal", height: "auto", minHeight: 28, padding: "4px 6px", justifyContent: "center" }} disabled={loading} onClick={() => onCreateSample("tabular_reg_synth")}>
            Tabular Reg
          </button>
          <button className="btn" style={{ fontSize: 11, whiteSpace: "normal", height: "auto", minHeight: 28, padding: "4px 6px", justifyContent: "center" }} disabled={loading} onClick={() => onCreateSample("det_boxes")}>
            Det Boxes
          </button>
          <button className="btn" style={{ fontSize: 11, whiteSpace: "normal", height: "auto", minHeight: 28, padding: "4px 6px", justifyContent: "center" }} disabled={loading} onClick={() => onCreateSample("seg_masks")}>
            Seg Masks
          </button>
          <button className="btn" style={{ fontSize: 11, whiteSpace: "normal", height: "auto", minHeight: 28, padding: "4px 6px", justifyContent: "center" }} disabled={loading} onClick={() => onCreateSample("audio_waves")}>
            Audio WAV
          </button>
        </div>
      </div>

      <div style={{ padding: 9, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "flex", flexDirection: "column", gap: 6, minWidth: 0 }}>
        <div style={{ fontWeight: 600, fontSize: 11.5, display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <Upload size={12} color="var(--cyan)" style={{ flexShrink: 0 }} /> <span>Upload Dataset (ZIP, Images, WAV, YOLO/COCO/VOC, CSV)</span>
        </div>
        <input
          className="input-field"
          value={uploadName}
          onChange={(e) => setUploadName(e.target.value)}
          placeholder="Dataset name..."
        />
        <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)", gap: 6, minWidth: 0 }}>
          <label style={{ fontSize: 10.5, color: "var(--text-lo)", display: "grid", gap: 2, minWidth: 0 }}>
            Image Size
            <input
              type="number"
              className="input-field mono"
              value={targetSize}
              min={16}
              max={512}
              onChange={(e) => setTargetSize(parseInt(e.target.value || "48", 10))}
            />
          </label>
          <label style={{ fontSize: 10.5, color: "var(--text-lo)", display: "grid", gap: 2, minWidth: 0 }}>
            Max Seq Len
            <input
              type="number"
              className="input-field mono"
              value={maxSeq}
              min={8}
              max={512}
              onChange={(e) => setMaxSeq(parseInt(e.target.value || "64", 10))}
            />
          </label>
        </div>
        <label style={{ fontSize: 10.5, color: "var(--text-lo)", display: "grid", gap: 2, minWidth: 0 }}>
          Split Strategy
          <select className="input-field" value={strategy} onChange={(e) => setStrategy(e.target.value)}>
            <option value="stratified">Stratified (preserve class %)</option>
            <option value="grouped">Grouped (patient / ID lock)</option>
            <option value="temporal">Temporal (time-ordered)</option>
            <option value="random">Random shuffle</option>
            <option value="preserve_source">Preserve source train/val/test folders</option>
          </select>
        </label>

        <div style={{ display: "grid", gap: 4, minWidth: 0 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 4, fontSize: 10.5, color: "var(--text-lo)" }}>
            <span>Train / Val / Test % (sum: {ratioSum}%)</span>
            <span style={{ display: "inline-flex", flexWrap: "wrap", gap: 4 }}>
              {[
                [70, 15, 15],
                [80, 10, 10],
                [80, 20, 0],
              ].map(([a, b, c]) => (
                <button
                  key={`${a}/${b}/${c}`}
                  type="button"
                  className="btn"
                  style={{ height: 18, padding: "0 5px", fontSize: 9.5 }}
                  onClick={() => {
                    setTrainPct(a);
                    setValPct(b);
                    setTestPct(c);
                  }}
                >
                  {a}/{b}/{c}
                </button>
              ))}
            </span>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr) minmax(0, 1fr)", gap: 5, minWidth: 0 }}>
            <input
              type="number"
              className="input-field mono"
              min={1}
              max={100}
              value={trainPct}
              title="Train %"
              onChange={(e) => setTrainPct(Math.max(1, parseInt(e.target.value || "70", 10)))}
            />
            <input
              type="number"
              className="input-field mono"
              min={0}
              max={99}
              value={valPct}
              title="Val %"
              onChange={(e) => setValPct(Math.max(0, parseInt(e.target.value || "15", 10)))}
            />
            <input
              type="number"
              className="input-field mono"
              min={0}
              max={99}
              value={testPct}
              title="Test %"
              onChange={(e) => setTestPct(Math.max(0, parseInt(e.target.value || "15", 10)))}
            />
          </div>
        </div>

        <button
          type="button"
          className="btn btn-ghost"
          style={{ justifyContent: "flex-start", height: "auto", minHeight: 22, fontSize: 10.5, padding: "2px 4px", whiteSpace: "normal", textAlign: "left" }}
          onClick={() => setShowAdvanced((s) => !s)}
        >
          <Sliders size={11} style={{ flexShrink: 0 }} /> {showAdvanced ? "Hide Pattern / Column Options" : "Pattern, Columns & Time-Series Options"}
        </button>

        {showAdvanced && (
          <div style={{ display: "grid", gap: 5, padding: 7, borderRadius: 6, background: "var(--bg)", border: "1px solid var(--border-subtle)", minWidth: 0 }}>
            <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)", gap: 5, minWidth: 0 }}>
              <select className="input-field" style={{ fontSize: 10.5 }} value={overrideModality} onChange={(e) => setOverrideModality(e.target.value)}>
                <option value="">Modality: Auto-detect</option>
                <option value="image">Image</option>
                <option value="text">Text</option>
                <option value="tabular">Tabular / Time-Series</option>
                <option value="audio">Audio</option>
                <option value="multimodal">Multimodal</option>
              </select>
              <select className="input-field" style={{ fontSize: 10.5 }} value={overrideTask} onChange={(e) => setOverrideTask(e.target.value)}>
                <option value="">Task: Auto-detect</option>
                <option value="image_classification">Image Cls</option>
                <option value="semantic_segmentation">Segmentation</option>
                <option value="object_detection">Detection</option>
                <option value="tabular_classification">Tabular Cls</option>
                <option value="tabular_regression">Tabular Reg</option>
                <option value="time_series_classification">Time-Series Cls</option>
                <option value="time_series_regression">Time-Series Reg</option>
                <option value="text_classification">Text Cls</option>
                <option value="audio_classification">Audio Cls</option>
                <option value="multimodal_classification">Multimodal Cls</option>
              </select>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)", gap: 5, minWidth: 0 }}>
              <input className="input-field" style={{ fontSize: 10.5 }} placeholder="Label column (opt)" value={labelCol} onChange={(e) => setLabelCol(e.target.value)} />
              <input className="input-field" style={{ fontSize: 10.5 }} placeholder="Group/Patient col (opt)" value={groupCol} onChange={(e) => setGroupCol(e.target.value)} />
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)", gap: 5, minWidth: 0 }}>
              <label style={{ fontSize: 10, color: "var(--text-lo)", display: "grid", gap: 2, minWidth: 0 }}>
                TS Window
                <input type="number" className="input-field mono" min={4} max={512} value={windowSize} onChange={(e) => setWindowSize(parseInt(e.target.value || "32", 10))} />
              </label>
              <label style={{ fontSize: 10, color: "var(--text-lo)", display: "grid", gap: 2, minWidth: 0 }}>
                TS Stride
                <input type="number" className="input-field mono" min={1} max={256} value={windowStride} onChange={(e) => setWindowStride(parseInt(e.target.value || "8", 10))} />
              </label>
            </div>
          </div>
        )}

        <label className="btn btn-primary" style={{ justifyContent: "center", cursor: "pointer", whiteSpace: "normal", height: "auto", minHeight: 29, padding: "5px 8px", textAlign: "center" }}>
          <Upload size={12} style={{ flexShrink: 0 }} /> {loading ? "Ingesting..." : "Choose Archive or Files (<= 2 GiB)"}
          <input
            type="file"
            multiple
            accept=".zip,.png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,.wav,.flac,.ogg,.mp3,.csv,.tsv,.jsonl,.txt,.json,.xml,.yaml,.yml"
            style={{ display: "none" }}
            disabled={loading}
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                void onUploadFiles(uploadName || "Uploaded Dataset", e.target.files, currentIngestOpts);
                e.target.value = "";
              }
            }}
          />
        </label>

        {onIngestLocalPath && (
          <div style={{ display: "grid", gap: 5, paddingTop: 6, borderTop: "1px solid var(--border-subtle)", minWidth: 0 }}>
            <div style={{ fontSize: 10.5, color: "var(--text-lo)", display: "flex", alignItems: "flex-start", gap: 4 }}>
              <FolderOpen size={11} style={{ flexShrink: 0, marginTop: 2 }} /> <span>Or load large local folder / .zip path directly (no copy for folders)</span>
            </div>
            <input
              className="input-field mono"
              style={{ fontSize: 11 }}
              value={localPath}
              onChange={(e) => setLocalPath(e.target.value)}
              placeholder="e.g. F:\Datasets\DDR  or  F:\Datasets\ddr.zip"
              disabled={loading}
            />
            <button
              className="btn"
              style={{ justifyContent: "center", whiteSpace: "normal", height: "auto", minHeight: 28, padding: "4px 8px", textAlign: "center" }}
              disabled={loading || !localPath.trim()}
              onClick={() => void onIngestLocalPath(uploadName || "Local Dataset", localPath.trim(), currentIngestOpts)}
            >
              <FolderOpen size={12} style={{ flexShrink: 0 }} /> {loading ? "Indexing..." : "Load Local Folder / ZIP"}
            </button>
          </div>
        )}
      </div>

      {datasets.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 5, minWidth: 0, maxWidth: "100%" }}>
          <div style={{ fontSize: 10.5, fontWeight: 600, color: "var(--text-lo)", textTransform: "uppercase" }}>
            Profiled Datasets ({datasets.length})
          </div>
          {datasets.map((d) => {
            const isBound = activeProject?.dataset_id === d.id;
            const isSel = activeDs?.id === d.id;
            const isEditing = editingDsId === d.id;
            const isConfirmDelete = confirmDeleteDsId === d.id;
            const isBusy = busyDsId === d.id;

            const submitRename = async () => {
              const trimmed = editingDsName.trim();
              if (!trimmed || !onRenameDataset) {
                setEditingDsId(null);
                return;
              }
              setBusyDsId(d.id);
              try {
                await onRenameDataset(d.id, trimmed);
                setEditingDsId(null);
              } finally {
                setBusyDsId(null);
              }
            };

            const submitDelete = async () => {
              if (!onDeleteDataset) return;
              setBusyDsId(d.id);
              try {
                await onDeleteDataset(d.id);
                setConfirmDeleteDsId(null);
                if (selectedId === d.id) setSelectedId(null);
              } finally {
                setBusyDsId(null);
              }
            };

            return (
              <div
                key={d.id}
                style={{
                  width: "100%",
                  minWidth: 0,
                  maxWidth: "100%",
                  overflow: "hidden",
                  padding: "7px 8px 7px 9px",
                  borderRadius: 7,
                  border: `1px solid ${isSel ? "var(--primary)" : "var(--border)"}`,
                  background: isSel ? "var(--primary-glow)" : "var(--elevated)",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: 6,
                  opacity: isBusy ? 0.6 : 1,
                }}
              >
                {isEditing ? (
                  <div style={{ display: "flex", alignItems: "center", gap: 4, flex: 1, minWidth: 0 }}>
                    <input
                      className="input-field"
                      value={editingDsName}
                      autoFocus
                      disabled={isBusy}
                      aria-label={`Rename ${d.name}`}
                      style={{ flex: 1, minWidth: 0, height: 26, fontSize: 12, padding: "2px 6px" }}
                      onChange={(e) => setEditingDsName(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") void submitRename();
                        if (e.key === "Escape") setEditingDsId(null);
                      }}
                    />
                    <button
                      type="button"
                      className="btn btn-ghost"
                      title="Save name"
                      aria-label="Save dataset name"
                      disabled={isBusy || !editingDsName.trim()}
                      onClick={() => void submitRename()}
                      style={{ color: "var(--success)", width: 24, height: 24, padding: 0, justifyContent: "center" }}
                    >
                      <Check size={13} />
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost"
                      title="Cancel rename"
                      aria-label="Cancel dataset rename"
                      disabled={isBusy}
                      onClick={() => setEditingDsId(null)}
                      style={{ width: 24, height: 24, padding: 0, justifyContent: "center" }}
                    >
                      <X size={13} />
                    </button>
                  </div>
                ) : (
                  <>
                    <button
                      type="button"
                      onClick={() => setSelectedId(d.id)}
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
                      <div style={{ fontWeight: 600, fontSize: 11.5, display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                        <Database size={12} color={isSel ? "var(--cyan)" : "var(--text-lo)"} style={{ flexShrink: 0 }} />
                        <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{d.name}</span>
                      </div>
                      <div className="mono" style={{ fontSize: 10, color: "var(--text-lo)", marginTop: 2, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {d.modality} · {d.profile.counts.total} items · {d.profile.classes.num} cls
                      </div>
                    </button>

                    <div style={{ display: "flex", alignItems: "center", gap: 3, flexShrink: 0 }}>
                      {isBound && !isConfirmDelete && (
                        <span className="badge" style={{ flexShrink: 0, color: "var(--success)", borderColor: "var(--success)", fontSize: 9.5 }}>
                          Bound
                        </span>
                      )}
                      {isConfirmDelete ? (
                        <>
                          <button
                            type="button"
                            className="btn"
                            disabled={isBusy}
                            onClick={() => void submitDelete()}
                            aria-label={`Confirm delete ${d.name}`}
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
                            aria-label="Cancel dataset delete"
                            disabled={isBusy}
                            onClick={() => setConfirmDeleteDsId(null)}
                            style={{ width: 22, height: 22, padding: 0, justifyContent: "center" }}
                          >
                            <X size={12} />
                          </button>
                        </>
                      ) : (
                        <>
                          {onRenameDataset && (
                            <button
                              type="button"
                              className="btn btn-ghost"
                              title="Rename dataset"
                              aria-label={`Rename dataset ${d.name}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                setConfirmDeleteDsId(null);
                                setEditingDsId(d.id);
                                setEditingDsName(d.name);
                              }}
                              style={{ width: 24, height: 24, padding: 0, justifyContent: "center" }}
                            >
                              <Pencil size={12} />
                            </button>
                          )}
                          {onDeleteDataset && (
                            <button
                              type="button"
                              className="btn btn-ghost"
                              title="Delete dataset"
                              aria-label={`Delete dataset ${d.name}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                setEditingDsId(null);
                                setConfirmDeleteDsId(d.id);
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
      )}

      {activeDs && (
        <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "flex", flexDirection: "column", gap: 7, minWidth: 0, maxWidth: "100%" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 4, minWidth: 0 }}>
            <span style={{ fontWeight: 600, fontSize: 12 }}>Dataset Profile</span>
            <span
              className="badge mono"
              style={{
                fontSize: 9.5,
                maxWidth: "100%",
                overflow: "hidden",
                textOverflow: "ellipsis",
                color: activeDs.profile.quality.leakage > 0 ? "var(--error)" : "var(--success)",
                borderColor: activeDs.profile.quality.leakage > 0 ? "var(--error)" : "var(--success)",
              }}
            >
              {activeDs.profile.status}
            </span>
          </div>

          <div className="mono" style={{ fontSize: 10.5, color: "var(--text-mid)", display: "grid", gap: 2, minWidth: 0, overflowWrap: "anywhere" }}>
            {activeDs.profile.detected_pattern && (
              <div style={{ color: "var(--cyan)" }}>Pattern: {activeDs.profile.detected_pattern}</div>
            )}
            <div>Splits: {activeDs.profile.counts.train}/{activeDs.profile.counts.val}/{activeDs.profile.counts.test} ({activeDs.profile.splits.strategy})</div>
            <div>Input: {activeDs.profile.input.layout} [{activeDs.profile.input.shape.join("×")}]</div>
            <div>Imbalance: {activeDs.profile.quality.imbalance_ratio}× · Corrupt: {activeDs.profile.quality.corrupt}</div>
            <div>
              Exact Dups: {activeDs.profile.quality.duplicates} · Near Dups: {activeDs.profile.quality.near_duplicates ?? 0} · Leakage: {activeDs.profile.quality.leakage}
            </div>
            <div style={{ color: "var(--text-lo)", wordBreak: "break-all" }}>{activeDs.snapshot_hash}</div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 5, padding: 6, borderRadius: 6, background: "var(--bg)", border: "1px solid var(--border-subtle)", minWidth: 0 }}>
            <div style={{ display: "flex", gap: 4, alignItems: "center", minWidth: 0 }}>
              <select
                className="input-field"
                style={{ flex: 1, minWidth: 0, width: "100%", height: 24, fontSize: 10.5, padding: "0 6px" }}
                value={dedupeMode}
                onChange={(e) => setDedupeMode(e.target.value as "exact" | "phash" | "both" | "group_lock")}
              >
                <option value="exact">Dedupe: Exact SHA-256</option>
                <option value="phash">Dedupe: Perceptual dHash</option>
                <option value="both">Dedupe: Exact + Perceptual</option>
                <option value="group_lock">Group-Lock Leakage (No Delete)</option>
              </select>
              {(dedupeMode === "phash" || dedupeMode === "both") && (
                <input
                  type="number"
                  className="input-field mono"
                  style={{ width: 44, flexShrink: 0, height: 24, fontSize: 10.5, padding: "0 4px" }}
                  min={0}
                  max={24}
                  value={phashThreshold}
                  title="Perceptual Hamming distance threshold (0-24)"
                  onChange={(e) => setPhashThreshold(parseInt(e.target.value || "4", 10))}
                />
              )}
            </div>
            <div style={{ display: "flex", gap: 5, flexWrap: "wrap", minWidth: 0 }}>
              <button
                className="btn"
                style={{
                  flex: "1 1 110px",
                  minWidth: 0,
                  height: "auto",
                  minHeight: 24,
                  padding: "3px 7px",
                  fontSize: 10.5,
                  justifyContent: "center",
                  whiteSpace: "normal",
                  borderColor: activeDs.profile.quality.leakage > 0 ? "var(--error)" : "var(--border)",
                  color: activeDs.profile.quality.leakage > 0 ? "var(--error)" : undefined,
                }}
                disabled={loading}
                onClick={() => onDedupe(activeDs.id, dedupeMode, phashThreshold)}
              >
                <Trash2 size={11} style={{ flexShrink: 0 }} /> Dedupe ({activeDs.profile.quality.leakage > 0 ? `Leak: ${activeDs.profile.quality.leakage}` : "Clean"})
              </button>
              {onReprofile && (
                <button
                  className="btn"
                  style={{ flex: "1 1 72px", minWidth: 0, height: "auto", minHeight: 24, padding: "3px 7px", fontSize: 10.5, justifyContent: "center" }}
                  disabled={loading}
                  onClick={() =>
                    void onReprofile(activeDs.id, {
                      ...currentIngestOpts,
                      dedupe: false,
                      dedupeMode,
                      phashThreshold,
                    })
                  }
                  title="Apply current Train/Val/Test % and strategy to this dataset"
                >
                  <RefreshCw size={11} style={{ flexShrink: 0 }} /> Re-split
                </button>
              )}
              {onPreviewDataset && (
                <button
                  className="btn"
                  style={{ flex: "1 1 72px", minWidth: 0, height: "auto", minHeight: 24, padding: "3px 7px", fontSize: 10.5, justifyContent: "center", color: "var(--cyan)", borderColor: "var(--cyan)" }}
                  onClick={() => onPreviewDataset(activeDs)}
                >
                  <Eye size={11} style={{ flexShrink: 0 }} /> Preview
                </button>
              )}
            </div>
          </div>

          {activeDs.profile.feasibility.slice(0, 3).map((f, i) => (
            <div
              key={i}
              style={{
                fontSize: 10.5,
                padding: "5px 7px",
                borderRadius: 6,
                background: f.severity === "error" ? "rgba(255,92,92,0.1)" : "rgba(255,197,61,0.1)",
                border: `1px solid ${f.severity === "error" ? "var(--error)" : "var(--warn)"}`,
                display: "flex",
                gap: 5,
                alignItems: "flex-start",
                minWidth: 0,
              }}
            >
              <AlertTriangle size={12} color={f.severity === "error" ? "var(--error)" : "var(--warn)"} style={{ flexShrink: 0, marginTop: 2 }} />
              <span style={{ minWidth: 0, overflowWrap: "anywhere" }}>
                <strong>{f.rule}:</strong> {f.message}
              </span>
            </div>
          ))}

          {activeDs.profile.quality.leakage > 0 ? (
            <div style={{ fontSize: 10.5, color: "var(--error)", overflowWrap: "anywhere" }}>
              Resolve {activeDs.profile.quality.leakage} cross-split duplicate(s) with <strong>Dedupe</strong> above to unlock binding.
            </div>
          ) : activeProject?.dataset_id !== activeDs.id ? (
            <div style={{ fontSize: 10.5, color: "var(--cyan)", overflowWrap: "anywhere" }}>
              Dataset ready — click <strong>Bind to Project</strong> below to attach it.
            </div>
          ) : null}

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", minWidth: 0 }}>
            <button
              className="btn btn-primary"
              style={{ flex: "1 1 110px", minWidth: 0, height: "auto", minHeight: 29, padding: "5px 8px", justifyContent: "center", whiteSpace: "normal" }}
              disabled={loading || activeDs.profile.quality.leakage > 0}
              title={activeDs.profile.quality.leakage > 0 ? "Run Dedupe above to clear cross-split leakage first" : "Bind this dataset to the active project"}
              onClick={() => onBindToProject(activeDs.id)}
            >
              {activeProject?.dataset_id === activeDs.id ? <CheckCircle2 size={12} style={{ flexShrink: 0 }} /> : <Database size={12} style={{ flexShrink: 0 }} />}
              {activeProject?.dataset_id === activeDs.id ? "Re-sync Dataset" : "Bind to Project"}
            </button>
            <button
              className="btn"
              style={{ flex: "1 1 84px", minWidth: 0, height: "auto", minHeight: 29, padding: "5px 8px", justifyContent: "center" }}
              onClick={onOpenBaselines}
              title="Open Ranked Baselines (M05)"
            >
              <Wand2 size={12} color="var(--cyan)" style={{ flexShrink: 0 }} /> Baselines
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
