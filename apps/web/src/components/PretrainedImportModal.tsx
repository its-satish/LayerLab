import React, { useEffect, useState } from "react";
import type { ModelZooEntry, RoundTripReport } from "@layerlab/protocol";
import { api, type ProjectRecord } from "../lib/api";
import { formatCompactNumber } from "../lib/theme";
import { AlertTriangle, CheckCircle2, Database, Download, HardDrive, Lock, ShieldCheck, Trash2, Upload, WifiOff, X } from "lucide-react";

interface PretrainedImportModalProps {
  open: boolean;
  onClose: () => void;
  onImportedProject: (project: ProjectRecord, summary: string) => void;
}

export const PretrainedImportModal: React.FC<PretrainedImportModalProps> = ({ open, onClose, onImportedProject }) => {
  const [tab, setTab] = useState<"zoo" | "upload" | "cache">("zoo");
  const [query, setQuery] = useState("");
  const [offlineMode, setOfflineMode] = useState(true);
  const [models, setModels] = useState<ModelZooEntry[]>([]);
  const [cacheEntries, setCacheEntries] = useState<
    Array<{ model_id: string; source_format: string; family: string; license: string; fidelity_tier: string; sha256: string; size_bytes: number; params_count: number; cached_at: string }>
  >([]);
  const [adaptHead, setAdaptHead] = useState(true);
  const [targetClasses, setTargetClasses] = useState(10);
  const [runRoundtrip, setRunRoundtrip] = useState(true);
  const [uploadName, setUploadName] = useState("Imported Checkpoint");
  const [uploadFormat, setUploadFormat] = useState<"auto" | "hf_safetensors" | "pytorch" | "onnx" | "keras">("auto");
  const [uploadFiles, setUploadFiles] = useState<File[]>([]);
  const [hfToken, setHfToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lastReport, setLastReport] = useState<{
    model_id: string;
    fidelity: string;
    license: string;
    roundtrip: RoundTripReport | null;
    warnings: string[];
  } | null>(null);

  const refreshZooAndCache = async (qStr = query) => {
    try {
      const [zooRes, cacheRes] = await Promise.all([api.listZoo(qStr, false), api.getCache()]);
      setOfflineMode(zooRes.settings.offline_mode);
      setModels(zooRes.models);
      setCacheEntries(cacheRes.entries);
    } catch (e) {
      setErrorMsg(String(e));
    }
  };

  useEffect(() => {
    if (open) {
      setErrorMsg(null);
      void refreshZooAndCache();
    }
  }, [open]);

  if (!open) return null;

  const fidelityBadge = (tier: string) => {
    const color = tier === "exact" ? "var(--success)" : tier === "structural" ? "var(--cyan)" : "var(--warn)";
    return (
      <span className="badge mono" style={{ fontSize: 10, color, borderColor: color }}>
        {tier.toUpperCase()}
      </span>
    );
  };

  const handleZooImport = async (m: ModelZooEntry) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await api.importZoo({
        model_id: m.model_id,
        offline_mode: offlineMode,
        adapt_head: adaptHead,
        target_num_classes: targetClasses,
        run_roundtrip: runRoundtrip,
      });
      setLastReport({
        model_id: res.import_report.model_id,
        fidelity: res.import_report.fidelity_tier,
        license: res.import_report.license,
        roundtrip: res.import_report.roundtrip_report,
        warnings: res.import_report.warnings,
      });
      const rt = res.import_report.roundtrip_report;
      const rtText = rt?.passed ? `Round-trip verified (max_diff=${rt.max_abs_diff?.toExponential(2)})` : "Topology imported";
      onImportedProject(res.project, `Imported ${m.name} [${m.license}] · ${rtText}`);
      await refreshZooAndCache();
      onClose();
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleUploadImport = async () => {
    if (uploadFiles.length === 0) {
      setErrorMsg("Select one or more checkpoint/model files (.safetensors, config.json, .onnx, .keras)");
      return;
    }
    setBusy(true);
    setErrorMsg(null);
    try {
      const fd = new FormData();
      uploadFiles.forEach((f) => fd.append("files", f, f.name));
      fd.append("project_name", uploadName || "Uploaded Model");
      if (uploadFormat !== "auto") fd.append("source_format", uploadFormat);
      const res = await api.importUpload(fd);
      setLastReport({
        model_id: res.import_report.model_id,
        fidelity: res.import_report.fidelity_tier,
        license: res.import_report.license,
        roundtrip: res.import_report.roundtrip_report,
        warnings: res.import_report.warnings,
      });
      onImportedProject(
        res.project,
        `Imported ${res.import_report.model_id} (${res.import_report.source_format}, fidelity=${res.import_report.fidelity_tier})`
      );
      onClose();
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 80,
        background: "rgba(5, 8, 16, 0.72)",
        backdropFilter: "blur(6px)",
        display: "grid",
        placeItems: "center",
        padding: 16,
      }}
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-label="Pretrained Model Import & Cache Manager"
        style={{
          width: "min(860px, 96vw)",
          maxHeight: "88vh",
          background: "var(--surface)",
          border: "1px solid var(--border)",
          borderRadius: 12,
          display: "flex",
          flexDirection: "column",
          overflow: "hidden",
          boxShadow: "0 20px 60px rgba(0,0,0,0.45)",
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="panel-header" style={{ padding: "10px 14px" }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 8, fontSize: 13 }}>
            <Download size={15} color="var(--primary)" /> Pretrained Import (M08) & Local Cache
          </span>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <label
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: 5,
                fontSize: 11,
                color: offlineMode ? "var(--success)" : "var(--text-mid)",
                cursor: "pointer",
              }}
              title="Strict offline mode serves cached models with zero network calls"
            >
              <input
                type="checkbox"
                checked={offlineMode}
                onChange={async (e) => {
                  const next = e.target.checked;
                  setOfflineMode(next);
                  await api.updateCacheSettings(next);
                }}
              />
              <WifiOff size={12} /> Offline Mode
            </label>
            <button className="btn btn-ghost" style={{ height: 26, padding: "0 6px" }} onClick={onClose} aria-label="Close import modal">
              <X size={14} />
            </button>
          </div>
        </div>

        <div style={{ padding: "8px 14px", borderBottom: "1px solid var(--border-subtle)", display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <div className="segmented">
            <button className={tab === "zoo" ? "active" : ""} onClick={() => setTab("zoo")}>
              <Database size={12} /> Model Zoo
            </button>
            <button className={tab === "upload" ? "active" : ""} onClick={() => setTab("upload")}>
              <Upload size={12} /> Local File / ONNX / Keras
            </button>
            <button className={tab === "cache" ? "active" : ""} onClick={() => setTab("cache")}>
              <HardDrive size={12} /> Cache ({cacheEntries.length})
            </button>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 10, fontSize: 11.5 }}>
            <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
              <input type="checkbox" checked={adaptHead} onChange={(e) => setAdaptHead(e.target.checked)} />
              Adapt Head
            </label>
            {adaptHead && (
              <label style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                Classes:
                <input
                  type="number"
                  min={1}
                  max={10000}
                  className="input-field mono"
                  style={{ width: 64, height: 24, padding: "0 6px" }}
                  value={targetClasses}
                  onChange={(e) => setTargetClasses(Math.max(1, parseInt(e.target.value || "10", 10)))}
                />
              </label>
            )}
            <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
              <input type="checkbox" checked={runRoundtrip} onChange={(e) => setRunRoundtrip(e.target.checked)} />
              Prove Round-Trip (≤1e-4)
            </label>
          </div>
        </div>

        {errorMsg && (
          <div style={{ margin: "10px 14px 0", padding: "8px 10px", borderRadius: 8, background: "rgba(255,92,92,0.12)", border: "1px solid var(--error)", color: "var(--error)", fontSize: 11.5, display: "flex", gap: 6, alignItems: "center" }}>
            <AlertTriangle size={14} /> {errorMsg}
          </div>
        )}

        <div className="panel-scroll" style={{ padding: 14, display: "grid", gap: 10, maxHeight: "62vh" }}>
          {tab === "zoo" && (
            <>
              <div style={{ display: "flex", gap: 8 }}>
                <input
                  className="input-field"
                  placeholder="Search models (resnet50, vit, bert, mlp)..."
                  value={query}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    void refreshZooAndCache(e.target.value);
                  }}
                />
                <input
                  type="password"
                  className="input-field"
                  style={{ maxWidth: 210 }}
                  placeholder="Optional HF Token (session)"
                  value={hfToken}
                  onChange={(e) => setHfToken(e.target.value)}
                />
              </div>

              <div style={{ display: "grid", gap: 8 }}>
                {models.map((m) => (
                  <div
                    key={m.model_id}
                    style={{
                      padding: 10,
                      borderRadius: 8,
                      background: "var(--elevated)",
                      border: "1px solid var(--border)",
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 12,
                    }}
                  >
                    <div style={{ display: "grid", gap: 3 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                        <span style={{ fontWeight: 600, fontSize: 12.5 }}>{m.name}</span>
                        {fidelityBadge(m.fidelity_tier)}
                        <span className="badge mono" style={{ fontSize: 10 }}>{m.license}</span>
                        <span className="badge mono" style={{ fontSize: 10 }}>{formatCompactNumber(m.params_estimate)} params</span>
                        {m.cached && (
                          <span className="badge" style={{ fontSize: 10, color: "var(--cyan)" }}>
                            <ShieldCheck size={10} /> Cached
                          </span>
                        )}
                      </div>
                      <div style={{ fontSize: 11.5, color: "var(--text-mid)" }}>{m.description}</div>
                      <div className="mono" style={{ fontSize: 10.5, color: "var(--text-lo)" }}>
                        {m.model_id} · {m.input_layout} {JSON.stringify(m.input_shape)}
                      </div>
                    </div>
                    <button className="btn btn-primary" disabled={busy} onClick={() => handleZooImport(m)}>
                      <Download size={12} /> {busy ? "Importing..." : "Import"}
                    </button>
                  </div>
                ))}
              </div>
            </>
          )}

          {tab === "upload" && (
            <div style={{ display: "grid", gap: 10, padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)" }}>
              <div style={{ fontSize: 12, color: "var(--text-mid)" }}>
                Secure sandboxed parser: safetensors / HF sharded index, PyTorch <code className="mono">weights_only=True</code>, size-limited ONNX protobuf, or sandboxed Keras <code className="mono">.keras</code> archive. Raw pickle & path traversal files are rejected.
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 180px", gap: 8 }}>
                <label style={{ fontSize: 11, color: "var(--text-lo)", display: "grid", gap: 3 }}>
                  Project Name
                  <input className="input-field" value={uploadName} onChange={(e) => setUploadName(e.target.value)} />
                </label>
                <label style={{ fontSize: 11, color: "var(--text-lo)", display: "grid", gap: 3 }}>
                  Format
                  <select className="input-field" value={uploadFormat} onChange={(e) => setUploadFormat(e.target.value as typeof uploadFormat)}>
                    <option value="auto">Auto-detect</option>
                    <option value="pytorch">PyTorch (.pt / .pth)</option>
                    <option value="hf_safetensors">HF config + safetensors</option>
                    <option value="onnx">ONNX (.onnx)</option>
                    <option value="keras">Keras (.keras)</option>
                  </select>
                </label>
              </div>
              <input
                type="file"
                multiple
                accept=".json,.safetensors,.onnx,.keras,.pt,.pth"
                onChange={(e) => setUploadFiles(Array.from(e.target.files ?? []))}
              />
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontSize: 11, color: "var(--text-lo)" }}>
                  <Lock size={11} /> No pickle deserialization · Unknown ONNX/Keras ops become Opaque Custom Modules
                </span>
                <button className="btn btn-primary" disabled={busy} onClick={handleUploadImport}>
                  <Upload size={12} /> {busy ? "Parsing..." : "Import Files"}
                </button>
              </div>
            </div>
          )}

          {tab === "cache" && (
            <div style={{ display: "grid", gap: 8 }}>
              {cacheEntries.length > 0 && (
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "4px 2px" }}>
                  <span className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
                    {cacheEntries.length} cached model(s) · {(cacheEntries.reduce((a, b) => a + b.size_bytes, 0) / (1024 * 1024)).toFixed(2)} MiB
                  </span>
                  <button
                    className="btn"
                    style={{ height: 24, fontSize: 11, color: "var(--error)", borderColor: "var(--error)" }}
                    onClick={async () => {
                      await api.clearAllCache();
                      await refreshZooAndCache();
                    }}
                  >
                    <Trash2 size={11} /> Clear All Cache
                  </button>
                </div>
              )}
              {cacheEntries.length === 0 ? (
                <div style={{ fontSize: 12, color: "var(--text-lo)", padding: 12 }}>
                  Local model cache is empty. Import a model from the Model Zoo tab to materialize verified local weights.
                </div>
              ) : (
                cacheEntries.map((c) => (
                  <div
                    key={c.model_id}
                    style={{
                      padding: 9,
                      borderRadius: 8,
                      background: "var(--elevated)",
                      border: "1px solid var(--border)",
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 10,
                    }}
                  >
                    <div>
                      <div className="mono" style={{ fontWeight: 600, fontSize: 12 }}>{c.model_id}</div>
                      <div className="mono" style={{ fontSize: 10.5, color: "var(--text-lo)" }}>
                        {(c.size_bytes / (1024 * 1024)).toFixed(2)} MiB · sha256={c.sha256.slice(0, 12)}... · {c.license}
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button
                        className="btn"
                        style={{ height: 24, fontSize: 11 }}
                        onClick={async () => {
                          const v = await api.verifyCache(c.model_id);
                          setErrorMsg(v.valid ? null : v.reason || "Hash mismatch");
                          if (v.valid) {
                            setLastReport({ model_id: c.model_id, fidelity: c.fidelity_tier, license: c.license, roundtrip: null, warnings: [`SHA-256 verified (${c.sha256.slice(0, 12)}...)`] });
                          }
                        }}
                      >
                        <CheckCircle2 size={11} /> Verify Hash
                      </button>
                      <button
                        className="btn"
                        style={{ height: 24, fontSize: 11, color: "var(--error)" }}
                        onClick={async () => {
                          await api.pruneCache(c.model_id);
                          await refreshZooAndCache();
                        }}
                      >
                        <Trash2 size={11} /> Prune
                      </button>
                    </div>
                  </div>
                ))
              )}
            </div>
          )}

          {lastReport && (
            <div style={{ padding: 10, borderRadius: 8, background: "var(--bg)", border: "1px solid var(--border-subtle)", fontSize: 11.5 }}>
              <div style={{ fontWeight: 600 }}>Last Import Status: {lastReport.model_id} ({lastReport.license})</div>
              {lastReport.roundtrip && (
                <div className="mono" style={{ color: lastReport.roundtrip.passed ? "var(--success)" : "var(--error)", marginTop: 3 }}>
                  Round-Trip: {lastReport.roundtrip.passed ? "PASSED" : "FAILED"} (max_abs_diff={lastReport.roundtrip.max_abs_diff?.toExponential(2) ?? "N/A"})
                </div>
              )}
              {lastReport.warnings.map((w, i) => (
                <div key={i} style={{ color: "var(--warn)", marginTop: 2 }}>{w}</div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
