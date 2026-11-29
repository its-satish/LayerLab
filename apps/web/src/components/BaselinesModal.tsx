import React from "react";
import type { BaselineCandidate } from "../lib/api";
import { formatCompactNumber } from "../lib/theme";
import { Check, Wand2, X } from "lucide-react";

interface BaselinesModalProps {
  open: boolean;
  candidates: BaselineCandidate[];
  loading: boolean;
  onClose: () => void;
  onApplyBaseline: (candidate: BaselineCandidate) => Promise<void>;
}

export const BaselinesModal: React.FC<BaselinesModalProps> = ({
  open,
  candidates,
  loading,
  onClose,
  onApplyBaseline,
}) => {
  if (!open) return null;

  return (
    <div
      className="palette-backdrop"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Ranked Baseline Architectures"
    >
      <div
        className="palette-dialog"
        style={{ width: 640, maxWidth: "calc(100vw - 24px)" }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "12px 14px",
            borderBottom: "1px solid var(--border)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600 }}>
            <Wand2 size={16} color="var(--cyan)" />
            <span>Ranked Baseline Architectures (FR-M05-08)</span>
          </div>
          <button className="btn btn-ghost" onClick={onClose} aria-label="Close Baselines">
            <X size={15} />
          </button>
        </div>

        <div style={{ padding: 14, display: "grid", gap: 10, maxHeight: "70vh", overflow: "auto" }}>
          {loading ? (
            <div style={{ color: "var(--text-mid)", fontSize: 12 }}>Evaluating ranked templates for your Task Card...</div>
          ) : candidates.length === 0 ? (
            <div style={{ color: "var(--text-lo)", fontSize: 12 }}>
              No matching templates found for this task card yet. Build directly from the layer catalog.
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
          )}
        </div>
      </div>
    </div>
  );
};
