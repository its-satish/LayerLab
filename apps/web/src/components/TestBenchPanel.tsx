import React, { useState } from "react";
import type { RunRecord, TestBenchPrediction, TestBenchResponse } from "../lib/api";
import { api } from "../lib/api";
import { Check, Download, FlaskConical, Send, Upload } from "lucide-react";

interface TestBenchPanelProps {
  runs: RunRecord[];
  selectedRunId: string | null;
  modality: string;
}

export const TestBenchPanel: React.FC<TestBenchPanelProps> = ({ runs, selectedRunId, modality }) => {
  const completedRuns = runs.filter((r) => r.status === "completed" || r.status === "stale");
  const [runId, setRunId] = useState<string>(selectedRunId ?? completedRuns[0]?.id ?? "");
  const effectiveRunId = completedRuns.some((r) => r.id === runId) ? runId : completedRuns[0]?.id ?? "";

  const [quickText, setQuickText] = useState("convolutional kernels extract spatial edges");
  const [quickAudioHz, setQuickAudioHz] = useState("440");
  const [quickFeatures, setQuickFeatures] = useState("1.0, -0.5, 0.4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0");
  const [response, setResponse] = useState<TestBenchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [savedCorrections, setSavedCorrections] = useState<Record<string, string>>({});

  const downloadCsv = () => {
    if (!response) return;
    const blob = new Blob([response.csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `testbench_${response.run_id}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleCorrect = async (row: TestBenchPrediction) => {
    const corrected = window.prompt(`Correct predicted label "${row.predicted_label}" for ${row.filename}:`, row.predicted_label);
    if (!corrected || !effectiveRunId) return;
    await api.addCorrection(effectiveRunId, {
      filename: row.filename,
      predicted_label: row.predicted_label,
      corrected_label: corrected,
      confidence: row.confidence,
    });
    setSavedCorrections((prev) => ({ ...prev, [row.filename]: corrected }));
  };

  if (completedRuns.length === 0) {
    return (
      <div style={{ color: "var(--text-lo)", fontSize: 12 }}>
        Train a model first so Test Bench can execute inference through the exact emitted `model.py` + `preprocess.py` + `safetensors` checkpoint.
      </div>
    );
  }

  return (
    <div style={{ display: "grid", gap: 10 }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <FlaskConical size={14} color="var(--cyan)" />
          <span style={{ fontWeight: 600, fontSize: 12 }}>Test Bench (M12)</span>
          <select className="input-field mono" style={{ width: 170 }} value={effectiveRunId} onChange={(e) => setRunId(e.target.value)}>
            {completedRuns.map((r) => (
              <option key={r.id} value={r.id}>
                {r.id} ({r.status})
              </option>
            ))}
          </select>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <label className="btn btn-primary" style={{ cursor: "pointer" }}>
            <Upload size={12} /> {loading ? "Scoring..." : "Upload Batch (up to 200)"}
            <input
              type="file"
              multiple
              style={{ display: "none" }}
              disabled={loading}
              onChange={async (e) => {
                if (!e.target.files || e.target.files.length === 0 || !effectiveRunId) return;
                setLoading(true);
                setErr(null);
                try {
                  const res = await api.predictTestBench(effectiveRunId, Array.from(e.target.files));
                  setResponse(res);
                } catch (ex) {
                  setErr(ex instanceof Error ? ex.message : String(ex));
                } finally {
                  setLoading(false);
                  e.target.value = "";
                }
              }}
            />
          </label>
          {response && (
            <button className="btn" onClick={downloadCsv}>
              <Download size={12} /> Export CSV
            </button>
          )}
        </div>
      </div>

      {modality !== "image" && (
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <input
            className="input-field mono"
            style={{ flex: 1 }}
            value={modality === "text" ? quickText : modality === "audio" ? quickAudioHz : quickFeatures}
            onChange={(e) =>
              modality === "text"
                ? setQuickText(e.target.value)
                : modality === "audio"
                ? setQuickAudioHz(e.target.value)
                : setQuickFeatures(e.target.value)
            }
            placeholder={
              modality === "text"
                ? "Enter sample text..."
                : modality === "audio"
                ? "Synthetic sine wave frequency in Hz (e.g. 220, 660, 1320)..."
                : "Comma-separated feature numbers..."
            }
          />
          <button
            className="btn"
            disabled={loading}
            onClick={async () => {
              if (!effectiveRunId) return;
              setLoading(true);
              setErr(null);
              try {
                const payload =
                  modality === "text"
                    ? { text: quickText }
                    : modality === "audio"
                    ? { text: quickAudioHz }
                    : {
                        features: quickFeatures
                          .split(",")
                          .map((s) => parseFloat(s.trim()))
                          .filter((n) => !Number.isNaN(n)),
                      };
                const res = await api.quickTestBench(effectiveRunId, payload);
                setResponse(res);
              } catch (ex) {
                setErr(ex instanceof Error ? ex.message : String(ex));
              } finally {
                setLoading(false);
              }
            }}
          >
            <Send size={12} /> {modality === "audio" ? "Test Tone (Hz)" : "Quick Predict"}
          </button>
        </div>
      )}

      {err && (
        <div style={{ fontSize: 11.5, color: "var(--error)", padding: "6px 8px", borderRadius: 6, border: "1px solid var(--error)" }}>
          {err}
        </div>
      )}

      {response && (
        <div style={{ display: "grid", gap: 4, maxHeight: "46vh", overflow: "auto" }}>
          <div
            className="mono"
            style={{
              display: "grid",
              gridTemplateColumns: "1.4fr 1fr 0.7fr 0.6fr auto",
              gap: 8,
              alignItems: "center",
              padding: "2px 8px",
              fontSize: 10,
              fontWeight: 600,
              color: "var(--text-lo)",
              textTransform: "uppercase",
            }}
          >
            <span>File / Input</span>
            <span>Predicted</span>
            <span>Confidence</span>
            <span>Latency</span>
            <span>Feedback</span>
          </div>
          {response.results.map((r, i) => (
            <div
              key={`${r.filename}-${i}`}
              className="mono"
              style={{
                display: "grid",
                gridTemplateColumns: "1.4fr 1fr 0.7fr 0.6fr auto",
                gap: 8,
                alignItems: "center",
                padding: "4px 8px",
                borderRadius: 6,
                background: "var(--elevated)",
                border: "1px solid var(--border-subtle)",
                fontSize: 11,
              }}
            >
              <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={`${r.filename} — ${r.snippet}`}>
                {r.filename}
                {r.snippet && r.snippet !== r.filename ? <span style={{ color: "var(--text-lo)", fontSize: 10 }}> ({r.snippet})</span> : null}
              </span>
              <span style={{ color: "var(--text-hi)", fontWeight: 600 }}>{r.predicted_label}</span>
              <span style={{ color: "var(--cyan)" }}>{(r.confidence * 100).toFixed(1)}%</span>
              <span style={{ color: "var(--text-lo)" }}>{r.latency_ms} ms</span>
              <button
                className="btn"
                style={{ height: 22, fontSize: 10, padding: "0 6px" }}
                title="Override / record the true label for this sample"
                onClick={() => void handleCorrect(r)}
              >
                {savedCorrections[r.filename] ? (
                  <>
                    <Check size={10} color="var(--success)" /> {savedCorrections[r.filename]}
                  </>
                ) : (
                  "Fix Label"
                )}
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
