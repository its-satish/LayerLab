import React, { useState } from "react";
import type { EvalReport, RunRecord } from "../lib/api";
import { AlertTriangle, Award, ShieldAlert } from "lucide-react";

interface EvaluationPanelProps {
  run: RunRecord | null;
  testReport: { split: string; test_eval_count: number; holdout_warning: string | null; report: EvalReport } | null;
  onEvaluateTestSplit: (runId: string) => Promise<void>;
}

export const EvaluationPanel: React.FC<EvaluationPanelProps> = ({ run, testReport, onEvaluateTestSplit }) => {
  const [evalSource, setEvalSource] = useState<"val" | "test">("val");
  const [onlyErrors, setOnlyErrors] = useState(false);
  const [loadingTest, setLoadingTest] = useState(false);

  const report = evalSource === "test" && testReport ? testReport.report : run?.eval_report ?? null;

  if (!run || !report) {
    return (
      <div style={{ color: "var(--text-lo)", fontSize: 12 }}>
        Complete a training run in the Train tab to inspect confusion matrix, 15-bin ECE, bootstrap 95% CI, and the Error Gallery.
      </div>
    );
  }

  const gallery = onlyErrors ? report.error_gallery.filter((g) => !g.correct) : report.error_gallery;

  return (
    <div style={{ display: "grid", gap: 10 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <Award size={14} color="var(--success)" />
          <span style={{ fontWeight: 600, fontSize: 12 }}>
            Evaluation ({evalSource === "test" ? "Held-out Test Split" : "Validation Split"} · n={report.count})
          </span>
          <div className="segmented">
            <button className={evalSource === "val" ? "active" : ""} onClick={() => setEvalSource("val")}>
              Val
            </button>
            <button className={evalSource === "test" ? "active" : ""} disabled={!testReport} onClick={() => setEvalSource("test")}>
              Test ({run.test_eval_count})
            </button>
          </div>
        </div>

        <button
          className="btn"
          disabled={loadingTest || run.status !== "completed"}
          onClick={async () => {
            setLoadingTest(true);
            try {
              await onEvaluateTestSplit(run.id);
              setEvalSource("test");
            } finally {
              setLoadingTest(false);
            }
          }}
        >
          <ShieldAlert size={12} color="var(--warn)" />
          {loadingTest ? "Evaluating Test..." : `Evaluate Held-Out Test (${run.test_eval_count} uses)`}
        </button>
      </div>

      {(testReport?.holdout_warning || run.test_eval_count > 3) && (
        <div style={{ padding: "6px 10px", borderRadius: 6, background: "rgba(255,92,92,0.1)", border: "1px solid var(--error)", fontSize: 11.5, display: "flex", gap: 8, alignItems: "center" }}>
          <AlertTriangle size={14} color="var(--error)" />
          <span>
            {testReport?.holdout_warning ??
              `Holdout policy warning: test set evaluated ${run.test_eval_count} times (>3 threshold). Manifest recorded reuse.`}
          </span>
        </div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 10 }}>
        {/* Summary Metrics & Bootstrap CI */}
        <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 6, alignContent: "start" }}>
          <div style={{ fontWeight: 600, fontSize: 11.5 }}>Metrics & 1000-Resample Bootstrap 95% CI</div>
          {report.task_type === "semantic_segmentation" ? (
            <div className="mono" style={{ fontSize: 11, display: "grid", gap: 4 }}>
              <div>mIoU: <strong style={{ color: "var(--success)" }}>{((report.miou ?? 0) * 100).toFixed(2)}%</strong></div>
              <div>Dice: <strong style={{ color: "var(--cyan)" }}>{((report.dice ?? report.macro_f1 ?? 0) * 100).toFixed(2)}%</strong> · Pixel Acc: <strong>{((report.accuracy ?? 0) * 100).toFixed(1)}%</strong></div>
              <div style={{ color: "var(--cyan)" }}>
                95% CI ({report.bootstrap_ci.metric}): [{(report.bootstrap_ci.ci_low * 100).toFixed(1)}%, {(report.bootstrap_ci.ci_high * 100).toFixed(1)}%]
              </div>
            </div>
          ) : report.task_type === "object_detection" ? (
            <div className="mono" style={{ fontSize: 11, display: "grid", gap: 4 }}>
              <div>mAP@0.5: <strong style={{ color: "var(--success)" }}>{((report.map_50 ?? 0) * 100).toFixed(2)}%</strong></div>
              <div>mAP@0.5:0.95: <strong style={{ color: "var(--cyan)" }}>{((report.map_50_95 ?? 0) * 100).toFixed(2)}%</strong> · Mean IoU: <strong>{((report.mean_iou ?? 0) * 100).toFixed(1)}%</strong></div>
              <div>Box Cls Acc: <strong>{((report.accuracy ?? 0) * 100).toFixed(1)}%</strong></div>
              <div style={{ color: "var(--cyan)" }}>
                95% CI ({report.bootstrap_ci.metric}): [{(report.bootstrap_ci.ci_low * 100).toFixed(1)}%, {(report.bootstrap_ci.ci_high * 100).toFixed(1)}%]
              </div>
            </div>
          ) : report.task_type === "classification" ? (
            <div className="mono" style={{ fontSize: 11, display: "grid", gap: 4 }}>
              <div>Accuracy: <strong style={{ color: "var(--success)" }}>{((report.accuracy ?? 0) * 100).toFixed(2)}%</strong></div>
              <div>Macro F1: <strong>{(report.macro_f1 ?? 0).toFixed(4)}</strong> · Top-5: <strong>{((report.top5_accuracy ?? 0) * 100).toFixed(1)}%</strong></div>
              <div>ECE (15-bin): <strong>{(report.ece ?? 0).toFixed(4)}</strong></div>
              <div style={{ color: "var(--cyan)" }}>
                95% CI ({report.bootstrap_ci.metric}): [{(report.bootstrap_ci.ci_low * 100).toFixed(1)}%, {(report.bootstrap_ci.ci_high * 100).toFixed(1)}%]
              </div>
            </div>
          ) : (
            <div className="mono" style={{ fontSize: 11, display: "grid", gap: 4 }}>
              <div>RMSE: <strong style={{ color: "var(--cyan)" }}>{(report.rmse ?? 0).toFixed(4)}</strong></div>
              <div>MAE: <strong>{(report.mae ?? 0).toFixed(4)}</strong> · R²: <strong>{(report.r2 ?? 0).toFixed(4)}</strong></div>
              <div style={{ color: "var(--cyan)" }}>
                95% CI (RMSE): [{report.bootstrap_ci.ci_low.toFixed(4)}, {report.bootstrap_ci.ci_high.toFixed(4)}]
              </div>
            </div>
          )}
        </div>

        {/* Per-Class AP (Detection) or Confusion Matrix (Classification / Segmentation) */}
        {report.task_type === "object_detection" && report.per_class && report.per_class.length > 0 && (
          <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", overflow: "auto" }}>
            <div style={{ fontWeight: 600, fontSize: 11.5, marginBottom: 6 }}>Per-Class Detection AP@0.5</div>
            <table className="mono" style={{ borderCollapse: "collapse", fontSize: 10.5, width: "100%" }}>
              <thead>
                <tr>
                  <th style={{ textAlign: "left", padding: 3, color: "var(--text-lo)" }}>Class</th>
                  <th style={{ textAlign: "right", padding: 3, color: "var(--text-lo)" }}>AP50</th>
                  <th style={{ textAlign: "right", padding: 3, color: "var(--text-lo)" }}>Prec</th>
                  <th style={{ textAlign: "right", padding: 3, color: "var(--text-lo)" }}>Rec</th>
                  <th style={{ textAlign: "right", padding: 3, color: "var(--text-lo)" }}>GT</th>
                </tr>
              </thead>
              <tbody>
                {report.per_class.map((pc) => (
                  <tr key={pc.class_idx}>
                    <td style={{ padding: 3, color: "var(--text-mid)" }}>{pc.class_name}</td>
                    <td style={{ textAlign: "right", padding: 3, color: "var(--success)" }}>{((pc.ap50 ?? 0) * 100).toFixed(1)}%</td>
                    <td style={{ textAlign: "right", padding: 3 }}>{(pc.precision * 100).toFixed(1)}%</td>
                    <td style={{ textAlign: "right", padding: 3 }}>{(pc.recall * 100).toFixed(1)}%</td>
                    <td style={{ textAlign: "right", padding: 3, color: "var(--text-lo)" }}>{pc.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {(report.task_type === "classification" || report.task_type === "semantic_segmentation") && report.confusion_matrix && (
          <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", overflow: "auto" }}>
            <div style={{ fontWeight: 600, fontSize: 11.5, marginBottom: 6 }}>Confusion Matrix (rows=true, cols=pred)</div>
            <table className="mono" style={{ borderCollapse: "collapse", fontSize: 10.5, width: "100%" }}>
              <thead>
                <tr>
                  <th style={{ textAlign: "left", padding: 3, color: "var(--text-lo)" }}>Class</th>
                  {(report.class_names ?? []).map((cn, i) => (
                    <th key={i} style={{ textAlign: "center", padding: 3, color: "var(--text-mid)" }}>{cn.slice(0, 6)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {report.confusion_matrix.map((row, rIdx) => (
                  <tr key={rIdx}>
                    <td style={{ padding: 3, color: "var(--text-mid)" }}>{(report.class_names?.[rIdx] ?? `c${rIdx}`).slice(0, 8)}</td>
                    {row.map((val, cIdx) => (
                      <td
                        key={cIdx}
                        style={{
                          textAlign: "center",
                          padding: 3,
                          border: "1px solid var(--border-subtle)",
                          background: rIdx === cIdx && val > 0 ? "rgba(61,220,151,0.16)" : val > 0 ? "rgba(255,92,92,0.12)" : undefined,
                          fontWeight: rIdx === cIdx ? 700 : 400,
                        }}
                      >
                        {val}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* Error Gallery */}
        <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 6, alignContent: "start" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontWeight: 600, fontSize: 11.5 }}>Error Gallery ({gallery.length})</span>
            <label style={{ fontSize: 10.5, display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
              <input type="checkbox" checked={onlyErrors} onChange={(e) => setOnlyErrors(e.target.checked)} />
              Misclassified only
            </label>
          </div>
          <div style={{ display: "grid", gap: 4, maxHeight: 110, overflow: "auto" }}>
            {gallery.slice(0, 12).map((item) => (
              <div
                key={item.index}
                className="mono"
                style={{
                  fontSize: 10.5,
                  padding: "4px 6px",
                  borderRadius: 5,
                  background: "var(--surface)",
                  border: `1px solid ${item.correct ? "var(--border-subtle)" : "var(--error)"}`,
                  display: "flex",
                  justifyContent: "space-between",
                  gap: 6,
                }}
              >
                <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{item.snippet}</span>
                <span style={{ color: item.correct ? "var(--success)" : "var(--error)", flexShrink: 0 }}>
                  {item.true_label}→{item.pred_label} ({item.confidence.toFixed(2)})
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
