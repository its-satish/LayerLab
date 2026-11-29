import React, { useEffect, useState } from "react";
import type { ProjectRecord, RunConfig, RunRecord } from "../lib/api";
import { api } from "../lib/api";
import { Activity, AlertTriangle, Play, Square, Zap } from "lucide-react";

interface TrainingPanelProps {
  project: ProjectRecord | null;
  runs: RunRecord[];
  selectedRunId: string | null;
  onSelectRun: (runId: string) => void;
  onStartRun: (config: RunConfig) => Promise<void>;
  onStopRun: (runId: string) => Promise<void>;
}

const DEFAULT_CFG: RunConfig = {
  device: "auto",
  epochs: 3,
  batch_size: 16,
  optimizer: "adamw",
  lr: 0.004,
  scheduler: "cosine",
  weight_decay: 0.01,
  amp: false,
  grad_accum: 1,
  early_stop_patience: 5,
  seed: 42,
  determinism: true,
  imbalance_mode: "none",
  loss: "cross_entropy",
  simulate_oom: false,
};

export const TrainingPanel: React.FC<TrainingPanelProps> = ({
  project,
  runs,
  selectedRunId,
  onSelectRun,
  onStartRun,
  onStopRun,
}) => {
  const [cfg, setCfg] = useState<RunConfig>(DEFAULT_CFG);
  const [vramInfo, setVramInfo] = useState<{ estimated_vram_mb: number; suggested_batch_size: number; over_budget: boolean } | null>(null);
  const [starting, setStarting] = useState(false);

  const activeRun = runs.find((r) => r.id === selectedRunId) ?? runs[0] ?? null;
  const isRunning = activeRun?.status === "running" || activeRun?.status === "queued";

  useEffect(() => {
    if (!project) return;
    let alive = true;
    api
      .estimateVram({
        graph: project.graph,
        task_card: project.task_card,
        batch_size: cfg.batch_size,
        amp: cfg.amp,
      })
      .then((res) => alive && setVramInfo(res))
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [project, cfg.batch_size, cfg.amp]);

  const points = activeRun?.metrics_history ?? [];
  const maxLoss = Math.max(0.1, ...points.flatMap((p) => [p.loss, p.metrics.val_loss]));

  const buildPolyline = (vals: number[]) => {
    if (vals.length === 0) return "";
    if (vals.length === 1) return `0,50 280,50`;
    return vals
      .map((v, i) => {
        const x = (i / (vals.length - 1)) * 280;
        const y = 78 - Math.min(1, v / maxLoss) * 70;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 12 }}>
      {/* Run Config */}
      <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 8 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span style={{ fontWeight: 600, fontSize: 12, display: "flex", alignItems: "center", gap: 6 }}>
            <Activity size={13} color="var(--primary)" /> Training Runner (M11)
          </span>
          {vramInfo && (
            <span className="badge mono" style={{ fontSize: 10, color: vramInfo.over_budget ? "var(--warn)" : "var(--cyan)" }}>
              Est: {vramInfo.estimated_vram_mb.toFixed(0)} MiB
            </span>
          )}
        </div>

        {!project?.dataset_id && (
          <div style={{ fontSize: 11, color: "var(--warn)", padding: "5px 8px", borderRadius: 6, border: "1px solid var(--warn)", background: "rgba(255,197,61,0.08)" }}>
            Provisional Dataset Draft active. Bind a profiled dataset in the Datasets tab before running training.
          </div>
        )}

        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 6 }}>
          <label style={{ fontSize: 10.5, color: "var(--text-lo)", display: "grid", gap: 2 }}>
            Epochs
            <input
              type="number"
              className="input-field mono"
              min={1}
              max={100}
              value={cfg.epochs}
              onChange={(e) => setCfg({ ...cfg, epochs: Math.max(1, parseInt(e.target.value || "1", 10)) })}
            />
          </label>
          <label style={{ fontSize: 10.5, color: "var(--text-lo)", display: "grid", gap: 2 }}>
            Batch Size
            <input
              type="number"
              className="input-field mono"
              min={1}
              max={256}
              value={cfg.batch_size}
              onChange={(e) => setCfg({ ...cfg, batch_size: Math.max(1, parseInt(e.target.value || "16", 10)) })}
            />
          </label>
          <label style={{ fontSize: 10.5, color: "var(--text-lo)", display: "grid", gap: 2 }}>
            LR
            <input
              type="number"
              step="0.0005"
              className="input-field mono"
              value={cfg.lr}
              onChange={(e) => setCfg({ ...cfg, lr: parseFloat(e.target.value || "0.003") })}
            />
          </label>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 6 }}>
          <label style={{ fontSize: 10.5, color: "var(--text-lo)", display: "grid", gap: 2 }}>
            Optimizer
            <select className="input-field" value={cfg.optimizer} onChange={(e) => setCfg({ ...cfg, optimizer: e.target.value as RunConfig["optimizer"] })}>
              <option value="adamw">AdamW</option>
              <option value="adam">Adam</option>
              <option value="sgd">SGD</option>
            </select>
          </label>
          <label style={{ fontSize: 10.5, color: "var(--text-lo)", display: "grid", gap: 2 }}>
            Imbalance
            <select
              className="input-field"
              value={cfg.imbalance_mode}
              onChange={(e) => setCfg({ ...cfg, imbalance_mode: e.target.value as RunConfig["imbalance_mode"] })}
            >
              <option value="none">Standard</option>
              <option value="class_weights">Class Weights</option>
              <option value="focal">Focal Loss</option>
              <option value="label_smoothing">Smoothing 0.1</option>
            </select>
          </label>
          <label style={{ fontSize: 10.5, color: "var(--text-lo)", display: "grid", gap: 2 }}>
            Seed
            <input
              type="number"
              className="input-field mono"
              value={cfg.seed}
              onChange={(e) => setCfg({ ...cfg, seed: parseInt(e.target.value || "42", 10) })}
            />
          </label>
        </div>

        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap", fontSize: 11 }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
            <input type="checkbox" checked={cfg.determinism} onChange={(e) => setCfg({ ...cfg, determinism: e.target.checked })} />
            Deterministic Seed
          </label>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }} title="Test PRD T12 automatic batch-halving OOM ladder">
            <input type="checkbox" checked={cfg.simulate_oom} onChange={(e) => setCfg({ ...cfg, simulate_oom: e.target.checked })} />
            Simulate OOM Ladder
          </label>
          {isRunning && activeRun ? (
            <button className="btn" style={{ borderColor: "var(--error)", color: "var(--error)" }} onClick={() => onStopRun(activeRun.id)}>
              <Square size={11} /> Stop Run
            </button>
          ) : (
            <button
              className="btn btn-primary"
              disabled={starting || !project?.dataset_id}
              onClick={async () => {
                setStarting(true);
                try {
                  await onStartRun(cfg);
                } finally {
                  setStarting(false);
                }
              }}
            >
              <Play size={11} /> {starting ? "Launching..." : "Start Training"}
            </button>
          )}
        </div>
      </div>

      {/* Live Metrics & Curves */}
      <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 6, alignContent: "start" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span style={{ fontWeight: 600, fontSize: 12 }}>Live Curves & OOM Monitor</span>
          {activeRun && (
            <span
              className="badge mono"
              style={{
                fontSize: 10,
                color:
                  activeRun.status === "completed"
                    ? "var(--success)"
                    : activeRun.status === "failed" || activeRun.status === "stale"
                    ? "var(--error)"
                    : "var(--cyan)",
              }}
            >
              {activeRun.id} · {activeRun.status}
            </span>
          )}
        </div>

        {activeRun?.summary?.oom_recoveries && activeRun.summary.oom_recoveries.length > 0 && (
          <div style={{ fontSize: 11, padding: "4px 8px", borderRadius: 6, background: "rgba(255,197,61,0.1)", border: "1px solid var(--warn)", display: "flex", gap: 6, alignItems: "center" }}>
            <Zap size={12} color="var(--warn)" />
            <span>{activeRun.summary.oom_recoveries[0]}</span>
          </div>
        )}

        {activeRun?.summary?.error && (
          <div style={{ fontSize: 11, color: "var(--error)", display: "flex", gap: 6, alignItems: "center" }}>
            <AlertTriangle size={12} /> {activeRun.summary.error}
          </div>
        )}

        {points.length > 0 ? (
          <>
            <svg viewBox="0 0 280 86" style={{ width: "100%", height: 86, background: "var(--surface)", borderRadius: 6, border: "1px solid var(--border-subtle)" }}>
              <polyline fill="none" stroke="var(--primary)" strokeWidth="2" points={buildPolyline(points.map((p) => p.loss))} />
              <polyline fill="none" stroke="var(--cyan)" strokeWidth="2" strokeDasharray="4 2" points={buildPolyline(points.map((p) => p.metrics.val_loss))} />
            </svg>
            <div className="mono" style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5, color: "var(--text-mid)" }}>
              <span>Ep {points[points.length - 1].epoch} · train_loss={points[points.length - 1].loss.toFixed(4)}</span>
              <span>val_loss={points[points.length - 1].metrics.val_loss.toFixed(4)}</span>
              <span style={{ color: "var(--success)" }}>
                {points[points.length - 1].metrics.val_metric_name}={points[points.length - 1].metrics.val_metric.toFixed(4)}
              </span>
            </div>
          </>
        ) : (
          <div style={{ fontSize: 11.5, color: "var(--text-lo)", padding: "14px 0" }}>
            Emitted `model.py` + `preprocess.py` execute inside an isolated subprocess and save checkpoints via safetensors.
          </div>
        )}
      </div>

      {/* Experiment Registry Comparison */}
      <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 6, alignContent: "start" }}>
        <div style={{ fontWeight: 600, fontSize: 12 }}>Experiment Registry ({runs.length})</div>
        {runs.length === 0 ? (
          <div style={{ fontSize: 11.5, color: "var(--text-lo)" }}>No runs recorded for this project yet.</div>
        ) : (
          <div style={{ display: "grid", gap: 4, maxHeight: 130, overflow: "auto" }}>
            {runs.map((r) => (
              <button
                key={r.id}
                onClick={() => onSelectRun(r.id)}
                style={{
                  textAlign: "left",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  padding: "5px 8px",
                  borderRadius: 6,
                  border: `1px solid ${activeRun?.id === r.id ? "var(--primary)" : "var(--border-subtle)"}`,
                  background: activeRun?.id === r.id ? "var(--primary-glow)" : "var(--surface)",
                  fontSize: 11,
                }}
              >
                <span className="mono">{r.id} ({r.status})</span>
                <span className="mono" style={{ color: "var(--cyan)" }}>
                  {r.summary?.headline_metric !== undefined ? `${r.summary.headline_name}=${r.summary.headline_metric.toFixed(3)}` : "—"}
                </span>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
