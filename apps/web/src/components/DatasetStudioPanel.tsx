import React, { useEffect, useState } from "react";
import type { DatasetRecord, ProjectRecord } from "../lib/api";
import { AlertTriangle, CheckCircle2, Database, FolderOpen, Sparkles, Trash2, Upload, Wand2 } from "lucide-react";

interface DatasetStudioPanelProps {
  datasets: DatasetRecord[];
  activeProject: ProjectRecord | null;
  loading: boolean;
  onCreateSample: (kind: "vision_shapes" | "text_topics" | "tabular_synth" | "tabular_reg_synth") => Promise<void>;
  onUploadFiles: (name: string, files: FileList, opts: { targetSize: number; maxSeq: number; strategy: string }) => Promise<void>;
  onIngestLocalPath?: (name: string, path: string, opts: { targetSize: number; maxSeq: number; strategy: string }) => Promise<void>;
  onDedupe: (datasetId: string) => Promise<void>;
  onBindToProject: (datasetId: string) => Promise<void>;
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
  onBindToProject,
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

  useEffect(() => {
    setTargetSize(projectImgSize);
  }, [activeProject?.id, projectImgSize]);

  const activeDs =
    datasets.find((d) => d.id === selectedId) ??
    datasets.find((d) => d.id === activeProject?.dataset_id) ??
    datasets[0] ??
    null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div style={{ padding: 9, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 6 }}>
        <div style={{ fontWeight: 600, fontSize: 11.5, display: "flex", alignItems: "center", gap: 6 }}>
          <Sparkles size={12} color="var(--primary)" /> Bundled Sample Datasets
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5 }}>
          <button className="btn" style={{ fontSize: 11 }} disabled={loading} onClick={() => onCreateSample("vision_shapes")}>
            Vision Shapes
          </button>
          <button className="btn" style={{ fontSize: 11 }} disabled={loading} onClick={() => onCreateSample("text_topics")}>
            Text Topics
          </button>
          <button className="btn" style={{ fontSize: 11 }} disabled={loading} onClick={() => onCreateSample("tabular_synth")}>
            Tabular 3-Cls
          </button>
          <button className="btn" style={{ fontSize: 11 }} disabled={loading} onClick={() => onCreateSample("tabular_reg_synth")}>
            Tabular Reg
          </button>
        </div>
      </div>

      <div style={{ padding: 9, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 6 }}>
        <div style={{ fontWeight: 600, fontSize: 11.5, display: "flex", alignItems: "center", gap: 6 }}>
          <Upload size={12} color="var(--cyan)" /> Upload Dataset (ZIP, Images, CSV, JSONL)
        </div>
        <input
          className="input-field"
          value={uploadName}
          onChange={(e) => setUploadName(e.target.value)}
          placeholder="Dataset name..."
        />
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
          <label style={{ fontSize: 10.5, color: "var(--text-lo)", display: "grid", gap: 2 }}>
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
          <label style={{ fontSize: 10.5, color: "var(--text-lo)", display: "grid", gap: 2 }}>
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
        <label style={{ fontSize: 10.5, color: "var(--text-lo)", display: "grid", gap: 2 }}>
          Split Strategy
          <select className="input-field" value={strategy} onChange={(e) => setStrategy(e.target.value)}>
            <option value="stratified">Stratified (70/15/15)</option>
            <option value="random">Random (70/15/15)</option>
            <option value="temporal">Temporal (ordered)</option>
          </select>
        </label>
        <label className="btn btn-primary" style={{ justifyContent: "center", cursor: "pointer" }}>
          <Upload size={12} /> {loading ? "Ingesting..." : "Choose Archive or Files (<= 2 GiB)"}
          <input
            type="file"
            multiple
            accept=".zip,.png,.jpg,.jpeg,.webp,.bmp,.csv,.tsv,.jsonl,.txt"
            style={{ display: "none" }}
            disabled={loading}
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                void onUploadFiles(uploadName || "Uploaded Dataset", e.target.files, { targetSize, maxSeq, strategy });
                e.target.value = "";
              }
            }}
          />
        </label>

        {onIngestLocalPath && (
          <div style={{ display: "grid", gap: 5, paddingTop: 6, borderTop: "1px solid var(--border-subtle)" }}>
            <div style={{ fontSize: 10.5, color: "var(--text-lo)", display: "flex", alignItems: "center", gap: 4 }}>
              <FolderOpen size={11} /> Or load large local folder / .zip path directly (no copy for folders)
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
              style={{ justifyContent: "center" }}
              disabled={loading || !localPath.trim()}
              onClick={() => void onIngestLocalPath(uploadName || "Local Dataset", localPath.trim(), { targetSize, maxSeq, strategy })}
            >
              <FolderOpen size={12} /> {loading ? "Indexing..." : "Load Local Folder / ZIP"}
            </button>
          </div>
        )}
      </div>

      {datasets.length > 0 && (
        <div style={{ display: "grid", gap: 5 }}>
          <div style={{ fontSize: 10.5, fontWeight: 600, color: "var(--text-lo)", textTransform: "uppercase" }}>
            Profiled Datasets ({datasets.length})
          </div>
          {datasets.map((d) => {
            const isBound = activeProject?.dataset_id === d.id;
            const isSel = activeDs?.id === d.id;
            return (
              <button
                key={d.id}
                onClick={() => setSelectedId(d.id)}
                style={{
                  textAlign: "left",
                  padding: "7px 9px",
                  borderRadius: 7,
                  border: `1px solid ${isSel ? "var(--primary)" : "var(--border)"}`,
                  background: isSel ? "var(--primary-glow)" : "var(--elevated)",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: 6,
                }}
              >
                <div style={{ minWidth: 0 }}>
                  <div style={{ fontWeight: 600, fontSize: 11.5, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {d.name}
                  </div>
                  <div className="mono" style={{ fontSize: 10, color: "var(--text-lo)" }}>
                    {d.modality} · {d.profile.counts.total} items · {d.profile.classes.num} cls
                  </div>
                </div>
                {isBound && (
                  <span className="badge" style={{ color: "var(--success)", borderColor: "var(--success)", fontSize: 9.5 }}>
                    Bound
                  </span>
                )}
              </button>
            );
          })}
        </div>
      )}

      {activeDs && (
        <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 7 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontWeight: 600, fontSize: 12 }}>Dataset Profile</span>
            <span
              className="badge mono"
              style={{
                fontSize: 9.5,
                color: activeDs.profile.quality.leakage > 0 ? "var(--error)" : "var(--success)",
                borderColor: activeDs.profile.quality.leakage > 0 ? "var(--error)" : "var(--success)",
              }}
            >
              {activeDs.profile.status}
            </span>
          </div>

          <div className="mono" style={{ fontSize: 10.5, color: "var(--text-mid)", display: "grid", gap: 2 }}>
            <div>Splits: {activeDs.profile.counts.train}/{activeDs.profile.counts.val}/{activeDs.profile.counts.test}</div>
            <div>Input: {activeDs.profile.input.layout} [{activeDs.profile.input.shape.join("×")}]</div>
            <div>Imbalance: {activeDs.profile.quality.imbalance_ratio}× · Corrupt: {activeDs.profile.quality.corrupt}</div>
            <div>Duplicates: {activeDs.profile.quality.duplicates} · Leakage: {activeDs.profile.quality.leakage}</div>
            <div style={{ color: "var(--text-lo)" }}>{activeDs.snapshot_hash}</div>
          </div>

          {activeDs.profile.quality.leakage > 0 && (
            <button className="btn" style={{ borderColor: "var(--error)", color: "var(--error)" }} onClick={() => onDedupe(activeDs.id)}>
              <Trash2 size={12} /> Dedupe Leakage ({activeDs.profile.quality.leakage})
            </button>
          )}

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
              }}
            >
              <AlertTriangle size={12} color={f.severity === "error" ? "var(--error)" : "var(--warn)"} style={{ flexShrink: 0, marginTop: 2 }} />
              <span>
                <strong>{f.rule}:</strong> {f.message}
              </span>
            </div>
          ))}

          <div style={{ display: "flex", gap: 6 }}>
            <button
              className="btn btn-primary"
              style={{ flex: 1 }}
              disabled={loading || activeDs.profile.quality.leakage > 0}
              onClick={() => onBindToProject(activeDs.id)}
            >
              {activeProject?.dataset_id === activeDs.id ? <CheckCircle2 size={12} /> : <Database size={12} />}
              {activeProject?.dataset_id === activeDs.id ? "Re-sync Dataset" : "Bind to Project"}
            </button>
            <button className="btn" onClick={onOpenBaselines} title="Open Ranked Baselines (M05)">
              <Wand2 size={12} color="var(--cyan)" /> Baselines
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
