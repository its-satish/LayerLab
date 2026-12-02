import React, { useCallback, useEffect, useMemo, useState } from "react";
import { api, type BaselineCandidate, type ProjectRecord, type ZooCatalogModel } from "../lib/api";
import { formatCompactNumber } from "../lib/theme";
import { Check, CheckCircle2, Database, Download, ExternalLink, HardDrive, KeyRound, Trash2, Wand2, X } from "lucide-react";

interface BaselinesModalProps {
  open: boolean;
  candidates: BaselineCandidate[];
  loading: boolean;
  activeTask?: string | null;
  targetNumClasses?: number;
  onClose: () => void;
  onApplyBaseline: (candidate: BaselineCandidate) => Promise<void>;
  onImportedProject: (project: ProjectRecord, summary: string) => Promise<void>;
}

const CATEGORIES: Array<{ id: string; label: string }> = [
  { id: "all", label: "All" },
  { id: "classification", label: "Classification" },
  { id: "segmentation", label: "Segmentation" },
  { id: "object_detection", label: "Detection" },
  { id: "regression_timeseries", label: "Time-Series & Tabular" },
  { id: "anomaly_detection", label: "Anomaly" },
  { id: "medical", label: "Medical" },
];

const formatBytes = (bytes: number): string => {
  if (!bytes || bytes <= 0) return "0 B";
  const mib = bytes / (1024 * 1024);
  if (mib >= 1) return `${mib.toFixed(1)} MiB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KiB`;
};

export const BaselinesModal: React.FC<BaselinesModalProps> = ({
  open,
  candidates,
  loading,
  activeTask,
  targetNumClasses = 10,
  onClose,
  onApplyBaseline,
  onImportedProject,
}) => {
  const [tab, setTab] = useState<"starter" | "pretrained">("starter");
  const [category, setCategory] = useState<string>("all");
  const [availabilityFilter, setAvailabilityFilter] = useState<string>("all");
  const [zooModels, setZooModels] = useState<ZooCatalogModel[]>([]);
  const [cacheTotalBytes, setCacheTotalBytes] = useState(0);
  const [cacheCount, setCacheCount] = useState(0);
  const [query, setQuery] = useState("");
  const [taskOnly, setTaskOnly] = useState(false);
  const [hfToken, setHfToken] = useState("");
  const [busyId, setBusyId] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<{ kind: "info" | "error"; text: string } | null>(null);

  const refreshZooAndCache = useCallback(async (qStr = "") => {
    try {
      const [zooRes, cacheRes] = await Promise.all([api.listZoo(qStr, false), api.getCache()]);
      setZooModels(zooRes.models);
      setCacheCount(cacheRes.entries.length);
      setCacheTotalBytes(
        cacheRes.total_size_bytes ?? cacheRes.entries.reduce((acc, e) => acc + (e.size_bytes || 0), 0)
      );
    } catch (err) {
      setStatusMsg({ kind: "error", text: err instanceof Error ? err.message : String(err) });
    }
  }, []);

  useEffect(() => {
    if (open) {
      setStatusMsg(null);
      void refreshZooAndCache("");
    }
  }, [open, refreshZooAndCache]);

  const categoryCounts = useMemo(() => {
    const counts: Record<string, number> = { all: zooModels.length };
    for (const m of zooModels) {
      const cat = m.category || "classification";
      counts[cat] = (counts[cat] || 0) + 1;
    }
    return counts;
  }, [zooModels]);

  const visibleZoo = useMemo(() => {
    const q = query.trim().toLowerCase();
    return zooModels.filter((m) => {
      if (category !== "all" && (m.category || "classification") !== category) return false;
      if (availabilityFilter === "cached" && !m.cached) return false;
      if (availabilityFilter === "direct" && m.availability !== "direct_download") return false;
      if (availabilityFilter === "gated" && m.availability !== "gated_hf") return false;
      if (taskOnly && activeTask && m.task !== activeTask) return false;
      if (!q) return true;
      return (
        m.name.toLowerCase().includes(q) ||
        m.model_id.toLowerCase().includes(q) ||
        (m.family_group || "").toLowerCase().includes(q) ||
        (m.specialty_domain || "").toLowerCase().includes(q) ||
        m.family.toLowerCase().includes(q) ||
        m.task.toLowerCase().includes(q)
      );
    });
  }, [zooModels, category, availabilityFilter, taskOnly, activeTask, query]);

  if (!open) return null;

  const handleDownloadOnly = async (m: ZooCatalogModel) => {
    setBusyId(m.model_id);
    setStatusMsg(null);
    try {
      const res = await api.downloadCacheModel(m.model_id, {
        hf_token: hfToken.trim() || undefined,
        prefer_remote: true,
        force: false,
      });
      const sizeStr = formatBytes(res.entry.size_bytes);
      const srcLabel = res.entry.weight_source === "remote_hub" ? "downloaded from Hub" : "stored in local cache";
      setStatusMsg({
        kind: "info",
        text: `${m.name} weights ${srcLabel} (${sizeStr}, sha256:${res.entry.sha256.slice(0, 10)}).`,
      });
      await refreshZooAndCache();
    } catch (err) {
      setStatusMsg({ kind: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusyId(null);
    }
  };

  const handleDownloadAndUse = async (m: ZooCatalogModel) => {
    setBusyId(m.model_id);
    setStatusMsg(null);
    try {
      const isTemplateOnly = m.availability === "architecture_template";
      if (!isTemplateOnly && !m.cached) {
        await api.downloadCacheModel(m.model_id, {
          hf_token: hfToken.trim() || undefined,
          prefer_remote: true,
          force: false,
        });
      }
      const res = await api.importZoo({
        model_id: m.model_id,
        offline_mode: true,
        adapt_head: true,
        target_num_classes: Math.max(2, targetNumClasses),
        run_roundtrip: m.fidelity_tier === "exact",
      });
      const rt = res.import_report.roundtrip_report;
      const summary = rt?.passed
        ? `Loaded ${m.name} from local cache (round-trip max_diff=${rt.max_abs_diff?.toExponential(2)})`
        : isTemplateOnly
          ? `Loaded ${m.name} architecture starter`
          : `Loaded ${m.name} with cached weights`;
      await onImportedProject(res.project, summary);
      await refreshZooAndCache();
      onClose();
    } catch (err) {
      setStatusMsg({ kind: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusyId(null);
    }
  };

  const handleDeleteWeights = async (m: ZooCatalogModel) => {
    setBusyId(m.model_id);
    setStatusMsg(null);
    try {
      await api.pruneCache(m.model_id);
      setStatusMsg({ kind: "info", text: `Deleted cached weights for ${m.name}.` });
      await refreshZooAndCache();
    } catch (err) {
      setStatusMsg({ kind: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusyId(null);
    }
  };

  const handleClearAllCache = async () => {
    setBusyId("__clear_all__");
    setStatusMsg(null);
    try {
      const res = await api.clearAllCache();
      setStatusMsg({
        kind: "info",
        text: `Cleared ${res.cleared_count} cached model(s) (${formatBytes(res.freed_bytes)} freed).`,
      });
      await refreshZooAndCache();
    } catch (err) {
      setStatusMsg({ kind: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div
      className="modal-backdrop"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Ranked Baseline Architectures & Pretrained Models"
    >
      <div
        className="modal-card"
        style={{ width: "min(860px, calc(100vw - 24px))", maxHeight: "88vh" }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "12px 14px",
            borderBottom: "1px solid var(--border)",
            gap: 8,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600 }}>
            <Wand2 size={16} color="var(--cyan)" />
            <span>Baselines & Pretrained Weights</span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <span className="badge mono" style={{ fontSize: 10.5 }} title="Stored pretrained weights in local cache">
              <HardDrive size={11} /> Cache: {cacheCount} · {formatBytes(cacheTotalBytes)}
            </span>
            {cacheCount > 0 && (
              <button
                className="btn"
                style={{ height: 24, padding: "0 8px", fontSize: 11, color: "var(--error)", borderColor: "var(--error)" }}
                disabled={busyId !== null}
                onClick={handleClearAllCache}
                title="Delete all stored model weights from local cache"
              >
                <Trash2 size={11} /> Clear Cache
              </button>
            )}
            <button className="btn btn-ghost" onClick={onClose} aria-label="Close Baselines">
              <X size={15} />
            </button>
          </div>
        </div>

        <div
          style={{
            display: "grid",
            gap: 8,
            padding: "8px 14px",
            borderBottom: "1px solid var(--border-subtle)",
            background: "var(--surface)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
            <div className="segmented">
              <button className={tab === "starter" ? "active" : ""} onClick={() => setTab("starter")}>
                <Wand2 size={12} /> Starter Architectures ({candidates.length})
              </button>
              <button className={tab === "pretrained" ? "active" : ""} onClick={() => setTab("pretrained")}>
                <Download size={12} /> Pretrained & Catalog ({zooModels.length})
              </button>
            </div>
            {tab === "pretrained" && (
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <input
                  className="input-field"
                  style={{ width: 175, height: 26, fontSize: 11.5 }}
                  placeholder="Search model or family..."
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
                <select
                  className="input-field"
                  style={{ width: 128, height: 26, fontSize: 11 }}
                  value={availabilityFilter}
                  onChange={(e) => setAvailabilityFilter(e.target.value)}
                  aria-label="Filter by weight availability"
                >
                  <option value="all">All Sources</option>
                  <option value="direct">Direct Download</option>
                  <option value="gated">Gated (HF Token)</option>
                  <option value="cached">Cached Locally</option>
                </select>
                <label
                  style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
                  title="Optional HuggingFace token for gated models (UNI, CONCH, Prov-GigaPath, Virchow)"
                >
                  <KeyRound size={11} color="var(--warn)" />
                  <input
                    type="password"
                    className="input-field"
                    style={{ width: 130, height: 26, fontSize: 11 }}
                    placeholder="HF Token (gated)"
                    value={hfToken}
                    onChange={(e) => setHfToken(e.target.value)}
                  />
                </label>
                {activeTask && (
                  <label style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11, color: "var(--text-mid)", cursor: "pointer" }}>
                    <input type="checkbox" checked={taskOnly} onChange={(e) => setTaskOnly(e.target.checked)} />
                    Match task
                  </label>
                )}
              </div>
            )}
          </div>

          {tab === "pretrained" && (
            <div style={{ display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap" }}>
              {CATEGORIES.map((c) => {
                const active = category === c.id;
                const count = categoryCounts[c.id] ?? 0;
                return (
                  <button
                    key={c.id}
                    className={`btn ${active ? "btn-primary" : ""}`}
                    style={{ height: 23, padding: "0 8px", fontSize: 11 }}
                    onClick={() => setCategory(c.id)}
                  >
                    {c.label} ({count})
                  </button>
                );
              })}
            </div>
          )}
        </div>

        {statusMsg && (
          <div
            style={{
              margin: "10px 14px 0",
              padding: "7px 10px",
              borderRadius: 8,
              fontSize: 11.5,
              border: `1px solid ${statusMsg.kind === "error" ? "var(--error)" : "var(--success)"}`,
              background: statusMsg.kind === "error" ? "rgba(255,92,92,0.1)" : "rgba(61,220,151,0.1)",
              color: statusMsg.kind === "error" ? "var(--error)" : "var(--success)",
            }}
          >
            {statusMsg.text}
          </div>
        )}

        <div style={{ padding: 14, display: "grid", gap: 10, maxHeight: "62vh", overflow: "auto" }}>
          {tab === "starter" ? (
            loading ? (
              <div style={{ color: "var(--text-mid)", fontSize: 12 }}>Evaluating ranked templates for your Task Card...</div>
            ) : candidates.length === 0 ? (
              <div style={{ color: "var(--text-lo)", fontSize: 12 }}>
                No matching templates found for this task card yet. Build directly from the layer catalog or pick a Pretrained Model.
              </div>
            ) : (
              candidates.map((c, idx) => (
                <div
                  key={c.template_id}
                  style={{
                    padding: 12,
                    borderRadius: 10,
                    border: `1px solid ${idx === 0 ? "var(--primary)" : "var(--border)"}`,
                    background: "var(--elevated)",
                    display: "grid",
                    gap: 6,
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span className="badge mono" style={{ color: "var(--primary)", borderColor: "var(--primary)" }}>
                        #{idx + 1} · {c.score}
                      </span>
                      <span style={{ fontWeight: 600, fontSize: 13 }}>{c.name}</span>
                    </div>
                    <button
                      className="btn btn-primary"
                      onClick={async () => {
                        await onApplyBaseline(c);
                        onClose();
                      }}
                    >
                      <Check size={13} /> Accept Baseline
                    </button>
                  </div>
                  <div style={{ fontSize: 12, color: "var(--text-mid)" }}>{c.rationale}</div>
                  <div className="mono" style={{ fontSize: 11, color: "var(--cyan)" }}>
                    {c.node_count} nodes · {formatCompactNumber(c.total_params)} params · {formatCompactNumber(c.total_flops)} FLOPs · L1 Valid
                  </div>
                </div>
              ))
            )
          ) : visibleZoo.length === 0 ? (
            <div style={{ color: "var(--text-lo)", fontSize: 12 }}>No models match your current filter.</div>
          ) : (
            visibleZoo.map((m) => {
              const isBusy = busyId === m.model_id;
              const isTemplateOnly = m.availability === "architecture_template";
              const isGated = m.availability === "gated_hf";
              return (
                <div
                  key={m.model_id}
                  style={{
                    padding: 12,
                    borderRadius: 10,
                    border: `1px solid ${m.cached ? "var(--cyan)" : "var(--border)"}`,
                    background: "var(--elevated)",
                    display: "grid",
                    gap: 6,
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                      <span style={{ fontWeight: 600, fontSize: 13 }}>{m.name}</span>
                      {m.specialty_domain && m.specialty_domain !== "General" && (
                        <span className="badge" style={{ fontSize: 10, color: "var(--cyan)" }}>
                          {m.specialty_domain}
                        </span>
                      )}
                      <span className="badge mono" style={{ fontSize: 10 }}>{m.license}</span>
                      <span className="badge mono" style={{ fontSize: 10 }}>{formatCompactNumber(m.params_estimate)} params</span>
                      {m.cached ? (
                        <span className="badge mono" style={{ fontSize: 10, color: "var(--success)", borderColor: "var(--success)" }}>
                          <CheckCircle2 size={10} /> Cached · {formatBytes(m.size_bytes ?? 0)}
                        </span>
                      ) : isTemplateOnly ? (
                        <span className="badge mono" style={{ fontSize: 10, color: "var(--text-mid)" }}>
                          Arch Starter
                        </span>
                      ) : isGated ? (
                        <span className="badge mono" style={{ fontSize: 10, color: "var(--warn)", borderColor: "var(--warn)" }}>
                          HF Token Required
                        </span>
                      ) : (
                        <span className="badge mono" style={{ fontSize: 10, color: "var(--primary)" }}>
                          Direct ({m.download_format || "safetensors"})
                        </span>
                      )}
                    </div>

                    <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                      {m.repo_url && (
                        <a
                          href={m.repo_url}
                          target="_blank"
                          rel="noreferrer"
                          className="btn btn-ghost"
                          style={{ height: 26, padding: "0 6px", fontSize: 11 }}
                          title={`Open ${m.hf_repo || m.repo_url}`}
                        >
                          <ExternalLink size={12} />
                        </a>
                      )}
                      {!isTemplateOnly && !m.cached && (
                        <button
                          className="btn"
                          style={{ height: 26, fontSize: 11 }}
                          disabled={busyId !== null}
                          onClick={() => handleDownloadOnly(m)}
                          title="Download & store pretrained weights in local cache"
                        >
                          <Download size={12} /> {isBusy ? "Downloading..." : "Download Weights"}
                        </button>
                      )}
                      <button
                        className="btn btn-primary"
                        style={{ height: 26, fontSize: 11 }}
                        disabled={busyId !== null}
                        onClick={() => handleDownloadAndUse(m)}
                        title={
                          isTemplateOnly
                            ? "Load LayerLab structural architecture graph"
                            : m.cached
                              ? "Load cached pretrained model into project"
                              : "Download weights & load model into project"
                        }
                      >
                        <Database size={12} />{" "}
                        {isBusy ? "Working..." : isTemplateOnly ? "Use Architecture" : m.cached ? "Use Model" : "Download & Use"}
                      </button>
                      {m.cached && (
                        <button
                          className="btn"
                          style={{ height: 26, padding: "0 8px", fontSize: 11, color: "var(--error)", borderColor: "var(--error)" }}
                          disabled={busyId !== null}
                          onClick={() => handleDeleteWeights(m)}
                          title="Delete stored weights for this model"
                        >
                          <Trash2 size={12} /> Delete
                        </button>
                      )}
                    </div>
                  </div>

                  <div style={{ fontSize: 11.5, color: "var(--text-mid)" }}>{m.description}</div>
                  <div className="mono" style={{ fontSize: 10.5, color: "var(--text-lo)" }}>
                    {m.model_id}
                    {m.hf_repo ? ` · hf://${m.hf_repo}` : ""} · {m.input_layout} {JSON.stringify(m.input_shape)}
                    {m.cache_sha256 ? ` · sha256:${m.cache_sha256.slice(0, 10)}` : ""}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
};
