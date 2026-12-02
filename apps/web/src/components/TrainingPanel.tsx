import React, { useEffect, useState } from "react";
import type { FineTunePreset, LoRAConfig } from "@layerlab/protocol";
import type { ProjectRecord, RunComparisonResponse, RunConfig, RunRecord } from "../lib/api";
import { api } from "../lib/api";
import { Activity, AlertTriangle, Download, GitCompare, Layers, Play, Sparkles, Square, Zap } from "lucide-react";

interface TrainingPanelProps {
  project: ProjectRecord | null;
  runs: RunRecord[];
  selectedRunId: string | null;
  loraConfig: LoRAConfig;
  onChangeLoraConfig: (cfg: LoRAConfig) => void;
  onApplyPresetToGraph: (preset: FineTunePreset, freezeDepth: number) => Promise<void>;
  onSelectRun: (runId: string) => void;
  onStartRun: (config: RunConfig) => Promise<void>;
  onStopRun: (runId: string) => Promise<void>;
}

const DEFAULT_LORA: LoRAConfig = {
  enabled: false,
  rank: 8,
  alpha: 16,
  dropout: 0.05,
  target_modules: ["linear", "attention"],
  bias: "none",
  merge_on_export: true,
};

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
  finetune_preset: "full",
  freeze_depth: 2,
  backbone_lr: null,
  head_lr: null,
  lora: DEFAULT_LORA,
};

export const TrainingPanel: React.FC<TrainingPanelProps> = ({
  project,
  runs,
  selectedRunId,
  loraConfig,
  onChangeLoraConfig,
  onApplyPresetToGraph,
  onSelectRun,
  onStartRun,
  onStopRun,
}) => {
  const [cfg, setCfg] = useState<RunConfig>(DEFAULT_CFG);
  const [vramInfo, setVramInfo] = useState<{ estimated_vram_mb: number; suggested_batch_size: number; over_budget: boolean } | null>(null);
  const [starting, setStarting] = useState(false);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [compareData, setCompareData] = useState<RunComparisonResponse | null>(null);
  const [comparing, setComparing] = useState(false);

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

        {/* Phase 5: Fine-Tune Presets (§16.3) & LoRA Controls (§16.4) */}
        <div style={{ display: "grid", gap: 6, padding: 7, borderRadius: 6, background: "var(--surface)", border: "1px solid var(--border-subtle)" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
            <span style={{ fontSize: 10.5, fontWeight: 600, color: "var(--text-mid)", display: "inline-flex", alignItems: "center", gap: 4 }}>
              <Layers size={11} color="var(--cyan)" /> Fine-Tune Preset
            </span>
            <button
              className="btn"
              style={{ height: 20, padding: "0 6px", fontSize: 10 }}
              onClick={() => void onApplyPresetToGraph(cfg.finetune_preset ?? "full", cfg.freeze_depth ?? 2)}
              title="Apply freeze masks to graph nodes"
            >
              Sync Graph Freeze
            </button>
          </div>
          <div className="segmented" style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 2 }}>
            {(
              [
                { id: "full", label: "Full", lr: 0.0001 },
                { id: "head_only", label: "Head-Only", lr: 0.001 },
                { id: "freeze_by_depth", label: "Freeze-N", lr: 0.0003 },
                { id: "lora", label: "LoRA", lr: 0.001 },
              ] as const
            ).map((p) => {
              const active = (cfg.finetune_preset ?? "full") === p.id;
              return (
                <button
                  key={p.id}
                  className={active ? "active" : ""}
                  style={{ fontSize: 10.5, padding: "3px 4px" }}
                  onClick={() => {
                    const nextLora: LoRAConfig = { ...loraConfig, enabled: p.id === "lora" };
                    onChangeLoraConfig(nextLora);
                    setCfg({
                      ...cfg,
                      finetune_preset: p.id,
                      lr: p.lr,
                      backbone_lr: p.id === "freeze_by_depth" ? 0.0001 : null,
                      head_lr: p.id === "freeze_by_depth" ? 0.001 : null,
                      lora: nextLora,
                    });
                    void onApplyPresetToGraph(p.id, cfg.freeze_depth ?? 2);
                  }}
                >
                  {p.label}
                </button>
              );
            })}
          </div>

          {cfg.finetune_preset === "freeze_by_depth" && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 5 }}>
              <label style={{ fontSize: 10, color: "var(--text-lo)", display: "grid", gap: 2 }}>
                Freeze Blocks
                <input
                  type="number"
                  min={0}
                  max={64}
                  className="input-field mono"
                  style={{ height: 24, fontSize: 10.5 }}
                  value={cfg.freeze_depth ?? 2}
                  onChange={(e) => setCfg({ ...cfg, freeze_depth: Math.max(0, parseInt(e.target.value || "0", 10)) })}
                />
              </label>
              <label style={{ fontSize: 10, color: "var(--text-lo)", display: "grid", gap: 2 }}>
                Backbone LR
                <input
                  type="number"
                  step="0.0001"
                  className="input-field mono"
                  style={{ height: 24, fontSize: 10.5 }}
                  value={cfg.backbone_lr ?? 0.0001}
                  onChange={(e) => setCfg({ ...cfg, backbone_lr: parseFloat(e.target.value || "0.0001") })}
                />
              </label>
              <label style={{ fontSize: 10, color: "var(--text-lo)", display: "grid", gap: 2 }}>
                Head LR
                <input
                  type="number"
                  step="0.0005"
                  className="input-field mono"
                  style={{ height: 24, fontSize: 10.5 }}
                  value={cfg.head_lr ?? 0.001}
                  onChange={(e) => setCfg({ ...cfg, head_lr: parseFloat(e.target.value || "0.001") })}
                />
              </label>
            </div>
          )}

          {(cfg.finetune_preset === "lora" || loraConfig.enabled) && (
            <div style={{ display: "grid", gap: 5, borderTop: "1px solid var(--border-subtle)", paddingTop: 5 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 10.5 }}>
                <span style={{ color: "var(--primary)", fontWeight: 600, display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <Sparkles size={11} /> LoRA PEFT (§16.4)
                </span>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={loraConfig.merge_on_export}
                    onChange={(e) => {
                      const nl = { ...loraConfig, merge_on_export: e.target.checked };
                      onChangeLoraConfig(nl);
                      setCfg({ ...cfg, lora: nl });
                    }}
                  />
                  Merge on Export
                </label>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 5 }}>
                <label style={{ fontSize: 10, color: "var(--text-lo)", display: "grid", gap: 2 }}>
                  Rank (r)
                  <input
                    type="number"
                    min={1}
                    max={128}
                    className="input-field mono"
                    style={{ height: 24, fontSize: 10.5 }}
                    value={loraConfig.rank}
                    onChange={(e) => {
                      const nl = { ...loraConfig, enabled: true, rank: Math.max(1, parseInt(e.target.value || "8", 10)) };
                      onChangeLoraConfig(nl);
                      setCfg({ ...cfg, lora: nl });
                    }}
                  />
                </label>
                <label style={{ fontSize: 10, color: "var(--text-lo)", display: "grid", gap: 2 }}>
                  Alpha
                  <input
                    type="number"
                    min={1}
                    max={256}
                    className="input-field mono"
                    style={{ height: 24, fontSize: 10.5 }}
                    value={loraConfig.alpha}
                    onChange={(e) => {
                      const nl = { ...loraConfig, enabled: true, alpha: Math.max(1, parseFloat(e.target.value || "16")) };
                      onChangeLoraConfig(nl);
                      setCfg({ ...cfg, lora: nl });
                    }}
                  />
                </label>
                <label style={{ fontSize: 10, color: "var(--text-lo)", display: "grid", gap: 2 }}>
                  Dropout
                  <input
                    type="number"
                    step="0.01"
                    min={0}
                    max={0.5}
                    className="input-field mono"
                    style={{ height: 24, fontSize: 10.5 }}
                    value={loraConfig.dropout}
                    onChange={(e) => {
                      const nl = { ...loraConfig, enabled: true, dropout: Math.max(0, parseFloat(e.target.value || "0.05")) };
                      onChangeLoraConfig(nl);
                      setCfg({ ...cfg, lora: nl });
                    }}
                  />
                </label>
                <label style={{ fontSize: 10, color: "var(--text-lo)", display: "grid", gap: 2 }}>
                  Bias
                  <select
                    className="input-field"
                    style={{ height: 24, fontSize: 10 }}
                    value={loraConfig.bias}
                    onChange={(e) => {
                      const nl = { ...loraConfig, enabled: true, bias: e.target.value as LoRAConfig["bias"] };
                      onChangeLoraConfig(nl);
                      setCfg({ ...cfg, lora: nl });
                    }}
                  >
                    <option value="none">none</option>
                    <option value="lora_only">lora_only</option>
                    <option value="all">all</option>
                  </select>
                </label>
              </div>
              <div style={{ display: "flex", gap: 10, fontSize: 10.5, color: "var(--text-mid)" }}>
                <span>Targets:</span>
                {(["linear", "attention"] as const).map((t) => (
                  <label key={t} style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={loraConfig.target_modules.includes(t)}
                      onChange={(e) => {
                        const nextTargets = e.target.checked
                          ? Array.from(new Set([...loraConfig.target_modules, t]))
                          : loraConfig.target_modules.filter((x) => x !== t);
                        const nl = { ...loraConfig, enabled: true, target_modules: nextTargets };
                        onChangeLoraConfig(nl);
                        setCfg({ ...cfg, lora: nl });
                      }}
                    />
                    {t}
                  </label>
                ))}
              </div>
            </div>
          )}
        </div>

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
                  await onStartRun({ ...cfg, lora: loraConfig.enabled ? loraConfig : null });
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

      {/* Experiment Registry & Multi-Run Comparison (FR-M11-13 / §16.9) */}
      <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 6, alignContent: "start" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <span style={{ fontWeight: 600, fontSize: 12 }}>Experiment Registry ({runs.length})</span>
          <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
            <button
              className="btn btn-primary"
              style={{ height: 22, fontSize: 10.5, padding: "0 7px" }}
              disabled={comparing || (compareIds.length === 0 && runs.length < 1)}
              onClick={async () => {
                const targetIds = compareIds.length > 0 ? compareIds : runs.slice(0, 4).map((r) => r.id);
                if (targetIds.length === 0) return;
                setComparing(true);
                try {
                  setCompareData(await api.compareRuns(targetIds));
                } finally {
                  setComparing(false);
                }
              }}
            >
              <GitCompare size={11} /> {comparing ? "..." : compareIds.length > 0 ? `Compare (${compareIds.length})` : "Compare All"}
            </button>
            {compareData && (
              <>
                <a className="btn" style={{ height: 22, fontSize: 10, padding: "0 6px", textDecoration: "none" }} href={api.exportComparisonUrl(compareData.metric_rows.map((m) => m.run_id), "markdown")} target="_blank" rel="noreferrer">
                  <Download size={10} /> MD
                </a>
                <a className="btn" style={{ height: 22, fontSize: 10, padding: "0 6px", textDecoration: "none" }} href={api.exportComparisonUrl(compareData.metric_rows.map((m) => m.run_id), "json")} target="_blank" rel="noreferrer">
                  <Download size={10} /> JSON
                </a>
              </>
            )}
          </div>
        </div>
        {runs.length === 0 ? (
          <div style={{ fontSize: 11.5, color: "var(--text-lo)" }}>No runs recorded for this project yet.</div>
        ) : (
          <div style={{ display: "grid", gap: 4, maxHeight: 130, overflow: "auto" }}>
            {runs.map((r) => {
              const checked = compareIds.includes(r.id);
              return (
                <div
                  key={r.id}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 6,
                    padding: "4px 7px",
                    borderRadius: 6,
                    border: `1px solid ${activeRun?.id === r.id ? "var(--primary)" : "var(--border-subtle)"}`,
                    background: activeRun?.id === r.id ? "var(--primary-glow)" : "var(--surface)",
                    fontSize: 11,
                  }}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    title="Include in comparison"
                    onChange={(e) =>
                      setCompareIds((prev) => (e.target.checked ? [...prev, r.id] : prev.filter((id) => id !== r.id)))
                    }
                  />
                  <button
                    onClick={() => onSelectRun(r.id)}
                    style={{
                      flex: 1,
                      minWidth: 0,
                      textAlign: "left",
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      background: "transparent",
                      border: "none",
                      padding: 0,
                      color: "inherit",
                      cursor: "pointer",
                    }}
                  >
                    <span className="mono">{r.id} ({r.status})</span>
                    <span className="mono" style={{ color: "var(--cyan)" }}>
                      {r.summary?.headline_metric !== undefined ? `${r.summary.headline_name}=${r.summary.headline_metric.toFixed(3)}` : "—"}
                    </span>
                  </button>
                </div>
              );
            })}
          </div>
        )}

        {compareData && (
          <div style={{ display: "grid", gap: 6, paddingTop: 6, borderTop: "1px solid var(--border-subtle)" }}>
            <svg viewBox="0 0 280 72" style={{ width: "100%", height: 72, background: "var(--surface)", borderRadius: 6, border: "1px solid var(--border-subtle)" }}>
              {compareData.curves.map((c, idx) => {
                const cols = ["var(--cyan)", "var(--primary)", "var(--success)", "var(--warn)"];
                const vals = c.points.map((p) => p.val_loss);
                if (vals.length === 0) return null;
                const localMax = Math.max(0.1, ...compareData.curves.flatMap((cc) => cc.points.map((pp) => pp.val_loss)));
                const poly =
                  vals.length === 1
                    ? `0,40 280,40`
                    : vals
                        .map((v, i) => `${((i / (vals.length - 1)) * 280).toFixed(1)},${(66 - Math.min(1, v / localMax) * 58).toFixed(1)}`)
                        .join(" ");
                return <polyline key={c.run_id} fill="none" stroke={cols[idx % cols.length]} strokeWidth="2" points={poly} />;
              })}
            </svg>
            <div style={{ overflowX: "auto" }}>
              <table className="mono" style={{ width: "100%", borderCollapse: "collapse", fontSize: 10 }}>
                <thead>
                  <tr style={{ color: "var(--text-lo)", textAlign: "left", borderBottom: "1px solid var(--border-subtle)" }}>
                    <th style={{ padding: "3px 4px" }}>Run</th>
                    <th style={{ padding: "3px 4px" }}>ValLoss</th>
                    <th style={{ padding: "3px 4px" }}>Metric</th>
                    <th style={{ padding: "3px 4px" }}>Δ</th>
                  </tr>
                </thead>
                <tbody>
                  {compareData.metric_rows.map((m) => (
                    <tr key={m.run_id} style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                      <td style={{ padding: "3px 4px" }}>{m.run_id.slice(0, 10)}</td>
                      <td style={{ padding: "3px 4px" }}>{m.best_val_loss !== null ? m.best_val_loss.toFixed(4) : "—"}</td>
                      <td style={{ padding: "3px 4px", color: "var(--cyan)" }}>{m.headline_metric !== null ? m.headline_metric.toFixed(4) : "—"}</td>
                      <td style={{ padding: "3px 4px", color: m.delta_vs_baseline >= 0 ? "var(--success)" : "var(--error)" }}>
                        {m.delta_vs_baseline >= 0 ? "+" : ""}
                        {m.delta_vs_baseline.toFixed(4)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {compareData.config_diffs.length > 0 && (
              <div className="mono" style={{ fontSize: 10, color: "var(--text-mid)" }}>
                Config diffs: {compareData.config_diffs.map((d) => d.key).join(", ")}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
