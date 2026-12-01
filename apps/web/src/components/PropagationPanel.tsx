import React from "react";
import type { PropagationProbeReport } from "../lib/api";
import { Activity, AlertTriangle, ArrowLeft, ArrowRight, CheckCircle2, Flame, Pause, Play, Sparkles } from "lucide-react";

interface PropagationPanelProps {
  report: PropagationProbeReport | null;
  loading: boolean;
  error: string | null;
  propPhase: "idle" | "forward" | "backward";
  activeNodeId: string | null;
  selectedNodeId: string | null;
  split: "train" | "val" | "test";
  sampleIndex: number;
  onChangeSplit: (s: "train" | "val" | "test") => void;
  onChangeSampleIndex: (idx: number) => void;
  onRunProbe: () => Promise<void>;
  onPlayAnimation: (mode: "forward" | "backward" | "cycle") => void;
  onStopAnimation: () => void;
  onSelectNode: (nodeId: string) => void;
  liveFlowOnTrain?: boolean;
  onToggleLiveFlowOnTrain?: (next: boolean) => void;
}

const HEALTH_COLOR: Record<string, string> = {
  healthy: "var(--success)",
  frozen: "var(--text-lo)",
  vanishing: "var(--warn)",
  dead: "var(--warn)",
  exploding: "var(--error)",
  non_finite: "var(--error)",
};

export const PropagationPanel: React.FC<PropagationPanelProps> = ({
  report,
  loading,
  error,
  propPhase,
  activeNodeId,
  selectedNodeId,
  split,
  sampleIndex,
  onChangeSplit,
  onChangeSampleIndex,
  onRunProbe,
  onPlayAnimation,
  onStopAnimation,
  onSelectNode,
  liveFlowOnTrain = true,
  onToggleLiveFlowOnTrain,
}) => {
  const focusNode =
    report?.nodes.find((n) => n.node_id === (selectedNodeId || activeNodeId)) ??
    report?.nodes.find((n) => Boolean(n.feature_grid_b64)) ??
    report?.nodes[0] ??
    null;

  return (
    <div style={{ display: "grid", gap: 10 }}>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          gap: 6,
          alignItems: "center",
          justifyContent: "space-between",
          padding: "7px 10px",
          borderRadius: 8,
          background: "var(--elevated)",
          border: "1px solid var(--border)",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <Activity size={14} color="var(--cyan)" />
          <strong style={{ fontSize: 12 }}>Forward &amp; Backward Propagation Inspector</strong>
          <select
            className="input-field"
            style={{ height: 26, fontSize: 11, width: 84, padding: "0 6px" }}
            value={split}
            onChange={(e) => onChangeSplit(e.target.value as "train" | "val" | "test")}
          >
            <option value="val">Val</option>
            <option value="train">Train</option>
            <option value="test">Test</option>
          </select>
          <label className="mono" style={{ fontSize: 11, color: "var(--text-lo)", display: "inline-flex", alignItems: "center", gap: 4 }}>
            Idx
            <input
              type="number"
              min={0}
              className="input-field mono"
              style={{ width: 58, height: 26, fontSize: 11, padding: "0 6px" }}
              value={sampleIndex}
              onChange={(e) => onChangeSampleIndex(Math.max(0, parseInt(e.target.value || "0", 10)))}
            />
          </label>
          <button className="btn btn-primary" style={{ height: 26, fontSize: 11 }} disabled={loading} onClick={() => void onRunProbe()}>
            <Sparkles size={12} /> {loading ? "Probing..." : "Probe Fwd + Bwd"}
          </button>
          {onToggleLiveFlowOnTrain && (
            <label style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11, color: "var(--text-mid)", cursor: "pointer" }} title="Automatically stream live forward/backward flow, weights & feature maps when Start Training is clicked">
              <input
                type="checkbox"
                checked={liveFlowOnTrain}
                onChange={(e) => onToggleLiveFlowOnTrain(e.target.checked)}
              />
              Live on Train
            </label>
          )}
          {report?.live_training && (
            <span className="badge mono" style={{ fontSize: 10, color: "var(--cyan)", borderColor: "var(--cyan)" }}>
              Live Train Ep {report.epoch ?? 1} · Step {report.step ?? 0}
            </span>
          )}
        </div>

        {report && (
          <div style={{ display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap" }}>
            <button className="btn" style={{ height: 26, fontSize: 11 }} onClick={() => onPlayAnimation("forward")}>
              <ArrowRight size={12} color="var(--cyan)" /> Play Forward
            </button>
            <button className="btn" style={{ height: 26, fontSize: 11 }} onClick={() => onPlayAnimation("backward")}>
              <ArrowLeft size={12} color="var(--primary)" /> Play Backward
            </button>
            <button className="btn" style={{ height: 26, fontSize: 11 }} onClick={() => onPlayAnimation("cycle")}>
              <Play size={12} color="var(--success)" /> Full Cycle
            </button>
            {propPhase !== "idle" && (
              <button className="btn" style={{ height: 26, fontSize: 11 }} onClick={onStopAnimation}>
                <Pause size={12} /> Stop ({propPhase})
              </button>
            )}
          </div>
        )}
      </div>

      {error && (
        <div
          style={{
            padding: "8px 10px",
            borderRadius: 7,
            background: "rgba(255,92,92,0.1)",
            border: "1px solid var(--error)",
            color: "var(--error)",
            fontSize: 11.5,
          }}
        >
          {error}
        </div>
      )}

      {!report && !error && (
        <div style={{ color: "var(--text-lo)", fontSize: 12, padding: 10 }}>
          Click <strong>Probe Fwd + Bwd</strong> to run one real PyTorch forward + backward pass on a sample from your bound dataset (or synthetic batch), measure per-layer activations and gradient L2 norms, inspect Grad-CAM saliency, and animate propagation across the 2D/3D graph.
        </div>
      )}

      {report && (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(175px, 1fr))", gap: 8 }}>
            <div style={{ padding: "8px 10px", borderRadius: 7, background: "var(--elevated)", border: "1px solid var(--border)" }}>
              <div style={{ fontSize: 10, color: "var(--text-lo)", textTransform: "uppercase" }}>Loss / Source</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: 14, color: "var(--cyan)" }}>
                loss = {report.loss_value.toFixed(4)}
              </div>
              <div className="mono" style={{ fontSize: 10.5, color: "var(--text-mid)" }}>
                {report.used_real_sample ? `${report.sample_rel_path?.split("/").pop()} (gt: ${report.sample_label})` : "Synthetic batch"}
              </div>
            </div>

            <div style={{ padding: "8px 10px", borderRadius: 7, background: "var(--elevated)", border: "1px solid var(--border)" }}>
              <div style={{ fontSize: 10, color: "var(--text-lo)", textTransform: "uppercase" }}>Forward Prediction</div>
              <div className="mono" style={{ fontWeight: 700, fontSize: 13 }}>
                {report.prediction.predicted_class ??
                  (report.prediction.predicted_value !== undefined
                    ? `y_hat = ${report.prediction.predicted_value}`
                    : `shape [${report.prediction.output_shape?.join("×") ?? "?"}]`)}
              </div>
              {report.prediction.confidence !== undefined && (
                <div className="mono" style={{ fontSize: 10.5, color: "var(--text-mid)" }}>
                  conf: {(report.prediction.confidence * 100).toFixed(1)}%
                </div>
              )}
            </div>

            <div style={{ padding: "8px 10px", borderRadius: 7, background: "var(--elevated)", border: "1px solid var(--border)" }}>
              <div style={{ fontSize: 10, color: "var(--text-lo)", textTransform: "uppercase" }}>Gradient Health</div>
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginTop: 4 }}>
                {Object.entries(report.health_summary)
                  .filter(([, cnt]) => cnt > 0)
                  .map(([tag, cnt]) => (
                    <span
                      key={tag}
                      className="badge mono"
                      style={{ fontSize: 10, color: HEALTH_COLOR[tag] || "var(--text-mid)", borderColor: HEALTH_COLOR[tag] || "var(--border)" }}
                    >
                      {tag}: {cnt}
                    </span>
                  ))}
              </div>
            </div>
          </div>

          {(report.saliency_overlay_b64 || report.gradcam_overlay_b64 || focusNode?.feature_grid_b64) && (
            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                gap: 12,
                padding: 10,
                borderRadius: 8,
                background: "var(--elevated)",
                border: "1px solid var(--border)",
                alignItems: "center",
              }}
            >
              {report.saliency_overlay_b64 && (
                <div style={{ display: "grid", gap: 4, justifyItems: "center" }}>
                  <img src={report.saliency_overlay_b64} alt="Input Saliency" style={{ width: 112, height: 112, borderRadius: 6, border: "1px solid var(--border)" }} />
                  <span className="mono" style={{ fontSize: 10, color: "var(--text-lo)" }}>
                    Input |dLoss/dX| Saliency
                  </span>
                </div>
              )}
              {report.gradcam_overlay_b64 && (
                <div style={{ display: "grid", gap: 4, justifyItems: "center" }}>
                  <img src={report.gradcam_overlay_b64} alt="Grad-CAM Overlay" style={{ width: 112, height: 112, borderRadius: 6, border: "1px solid var(--border)" }} />
                  <span className="mono" style={{ fontSize: 10, color: "var(--cyan)" }}>
                    <Flame size={10} style={{ verticalAlign: "middle", marginRight: 3 }} />
                    Grad-CAM ({report.gradcam_node_id})
                  </span>
                </div>
              )}
              {focusNode?.feature_grid_b64 && (
                <div style={{ display: "grid", gap: 5, flex: 1, minWidth: 220 }}>
                  <div className="mono" style={{ fontSize: 10.5, color: "var(--text-mid)" }}>
                    Feature Maps: <strong>{focusNode.label}</strong> [{focusNode.forward.out_shape.join("×")}]
                  </div>
                  <img
                    src={focusNode.feature_grid_b64}
                    alt="Layer Feature Maps"
                    style={{ maxWidth: "100%", height: 42, objectFit: "contain", borderRadius: 5, border: "1px solid var(--border)" }}
                  />
                  <div className="mono" style={{ fontSize: 10, color: "var(--text-lo)" }}>
                    Forward mean={focusNode.forward.mean.toFixed(4)} std={focusNode.forward.std.toFixed(4)} · Grad L2=
                    {focusNode.backward.grad_l2_norm !== null ? focusNode.backward.grad_l2_norm.toExponential(2) : "—"}
                  </div>
                </div>
              )}
            </div>
          )}

          <div style={{ overflowX: "auto", borderRadius: 8, border: "1px solid var(--border)" }}>
            <table className="mono" style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
              <thead>
                <tr style={{ textAlign: "left", background: "var(--elevated)", borderBottom: "1px solid var(--border)", color: "var(--text-lo)" }}>
                  <th style={{ padding: "6px 8px" }}>Layer</th>
                  <th style={{ padding: "6px 8px" }}>Fwd Shape</th>
                  <th style={{ padding: "6px 8px" }}>Act Mean ± Std</th>
                  <th style={{ padding: "6px 8px" }}>Dead %</th>
                  <th style={{ padding: "6px 8px" }}>Bwd Grad L2</th>
                  <th style={{ padding: "6px 8px" }}>Param Grad</th>
                  <th style={{ padding: "6px 8px" }}>Weight L2 (ΔW)</th>
                  <th style={{ padding: "6px 8px" }}>Health</th>
                </tr>
              </thead>
              <tbody>
                {report.nodes.map((n) => {
                  const isActivePulse = activeNodeId === n.node_id;
                  const isSel = selectedNodeId === n.node_id;
                  const col = HEALTH_COLOR[n.health] || "var(--text-mid)";
                  return (
                    <tr
                      key={n.node_id}
                      onClick={() => onSelectNode(n.node_id)}
                      style={{
                        cursor: "pointer",
                        borderBottom: "1px solid var(--border-subtle)",
                        background: isActivePulse
                          ? propPhase === "backward"
                            ? "rgba(124,92,255,0.22)"
                            : "rgba(34,211,238,0.20)"
                          : isSel
                            ? "var(--hover)"
                            : undefined,
                      }}
                    >
                      <td style={{ padding: "5px 8px", fontWeight: 600 }}>{n.label}</td>
                      <td style={{ padding: "5px 8px", color: "var(--cyan)" }}>[{n.forward.out_shape.join("×")}]</td>
                      <td style={{ padding: "5px 8px" }}>
                        {n.forward.mean.toFixed(3)} ± {n.forward.std.toFixed(3)}
                      </td>
                      <td style={{ padding: "5px 8px" }}>{(n.forward.zero_fraction * 100).toFixed(1)}%</td>
                      <td style={{ padding: "5px 8px", color: "var(--primary)" }}>
                        {n.backward.grad_l2_norm !== null ? n.backward.grad_l2_norm.toExponential(2) : "—"}
                      </td>
                      <td style={{ padding: "5px 8px" }}>
                        {n.backward.param_grad_norm !== null && n.backward.param_grad_norm !== undefined
                          ? n.backward.param_grad_norm.toExponential(2)
                          : "—"}
                      </td>
                      <td style={{ padding: "5px 8px", color: "var(--text-mid)" }}>
                        {n.weight_l2 !== null && n.weight_l2 !== undefined ? n.weight_l2.toFixed(2) : "—"}
                        {n.weight_delta !== null && n.weight_delta !== undefined ? (
                          <span style={{ color: n.weight_delta > 0 ? "var(--success)" : "var(--text-lo)", marginLeft: 4 }}>
                            (Δ{n.weight_delta.toExponential(1)})
                          </span>
                        ) : null}
                      </td>
                      <td style={{ padding: "5px 8px" }}>
                        <span className="badge" style={{ fontSize: 9.5, color: col, borderColor: col, gap: 3 }}>
                          {n.health === "healthy" ? <CheckCircle2 size={9} /> : <AlertTriangle size={9} />}
                          {n.health}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
};
