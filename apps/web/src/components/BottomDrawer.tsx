import React, { useState } from "react";
import type { FineTunePreset, GraphDocument, GraphEvalResult, LoRAConfig } from "@layerlab/protocol";
import type {
  DiagnosticsReport,
  EvalReport,
  L3ValidationReport,
  ProjectRecord,
  PropagationProbeReport,
  RunConfig,
  RunRecord,
  ValidationLadderReport,
} from "../lib/api";
import { CATEGORY_COLORS, EDGE_FAMILY_COLORS, formatCompactNumber } from "../lib/theme";
import { TrainingPanel } from "./TrainingPanel";
import { EvaluationPanel } from "./EvaluationPanel";
import { TestBenchPanel } from "./TestBenchPanel";
import { PropagationPanel } from "./PropagationPanel";
import {
  Activity,
  AlertCircle,
  Award,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  FileCode2,
  FileText,
  Flame,
  FlaskConical,
  Maximize2,
  Minimize2,
  PackageCheck,
  Palette,
  Play,
  ShieldCheck,
  Terminal,
} from "lucide-react";

export type BottomDrawerTab = "validation" | "propflow" | "train" | "eval" | "testbench" | "l4diff" | "diagnostics" | "legend" | "ir";

interface BottomDrawerProps {
  project: ProjectRecord | null;
  graph: GraphDocument;
  evalResult: GraphEvalResult | null;
  l3Report: L3ValidationReport | null;
  ladderReport: ValidationLadderReport | null;
  ladderLoading: boolean;
  exportLoading: boolean;
  diagnostics: DiagnosticsReport | null;
  runs: RunRecord[];
  selectedRunId: string | null;
  loraConfig: LoRAConfig;
  onChangeLoraConfig: (cfg: LoRAConfig) => void;
  onApplyPresetToGraph: (preset: FineTunePreset, freezeDepth: number) => Promise<void>;
  testReport: { split: string; test_eval_count: number; holdout_warning: string | null; report: EvalReport } | null;
  onSelectRun: (runId: string) => void;
  onStartRun: (config: RunConfig) => Promise<void>;
  onStopRun: (runId: string) => Promise<void>;
  onEvaluateTestSplit: (runId: string) => Promise<void>;
  onRunL1Server: () => void;
  onRunLadderServer: (maxTier?: "L5" | "L6") => void;
  onExportBundle: () => void;
  onExportOnnx?: () => void;
  onExportHtml?: () => void;
  onSelectNode: (nodeId: string) => void;
  expanded?: boolean;
  onToggleExpand?: () => void;
  onStartResize?: (e: React.PointerEvent<HTMLDivElement>) => void;
  resizing?: boolean;
  activeTab?: BottomDrawerTab;
  onChangeTab?: (tab: BottomDrawerTab) => void;
  propReport?: PropagationProbeReport | null;
  propLoading?: boolean;
  propError?: string | null;
  propPhase?: "idle" | "forward" | "backward";
  propActiveNodeId?: string | null;
  selectedNodeId?: string | null;
  propSplit?: "train" | "val" | "test";
  propSampleIndex?: number;
  onChangePropSplit?: (s: "train" | "val" | "test") => void;
  onChangePropSampleIndex?: (idx: number) => void;
  onRunPropProbe?: () => Promise<void>;
  onPlayPropAnimation?: (mode: "forward" | "backward" | "cycle") => void;
  onStopPropAnimation?: () => void;
  liveFlowOnTrain?: boolean;
  onToggleLiveFlowOnTrain?: (next: boolean) => void;
}

export const BottomDrawer: React.FC<BottomDrawerProps> = ({
  project,
  graph,
  evalResult,
  l3Report,
  ladderReport,
  ladderLoading,
  exportLoading,
  diagnostics,
  runs,
  selectedRunId,
  loraConfig,
  onChangeLoraConfig,
  onApplyPresetToGraph,
  testReport,
  onSelectRun,
  onStartRun,
  onStopRun,
  onEvaluateTestSplit,
  onRunL1Server,
  onRunLadderServer,
  onExportBundle,
  onExportOnnx,
  onExportHtml,
  onSelectNode,
  expanded = false,
  onToggleExpand,
  onStartResize,
  resizing = false,
  activeTab,
  onChangeTab,
  propReport = null,
  propLoading = false,
  propError = null,
  propPhase = "idle",
  propActiveNodeId = null,
  selectedNodeId = null,
  propSplit = "val",
  propSampleIndex = 0,
  onChangePropSplit,
  onChangePropSampleIndex,
  onRunPropProbe,
  onPlayPropAnimation,
  onStopPropAnimation,
  liveFlowOnTrain = true,
  onToggleLiveFlowOnTrain,
}) => {
  const [internalTab, setInternalTab] = useState<BottomDrawerTab>("validation");
  const tab = activeTab ?? internalTab;
  const setTab = (next: BottomDrawerTab) => {
    setInternalTab(next);
    onChangeTab?.(next);
  };
  const [collapsed, setCollapsed] = useState(false);

  const l1Pass = evalResult?.valid ?? false;
  const l2Pass = ladderReport?.l2.passed ?? null;
  const l3Pass = ladderReport?.l3?.passed ?? l3Report?.passed ?? null;
  const l4Pass = ladderReport?.l4?.passed ?? null;
  const l5Pass = ladderReport?.l5?.passed ?? null;
  const l6Pass = ladderReport?.l6?.passed ?? null;
  const activeRun = runs.find((r) => r.id === selectedRunId) ?? runs[0] ?? null;

  const tierPill = (label: string, pass: boolean | null) => {
    const color = pass === null ? "var(--text-lo)" : pass ? "var(--success)" : "var(--error)";
    return (
      <span
        key={label}
        className="badge mono"
        style={{ borderColor: pass === null ? "var(--border)" : color, color, fontSize: 10.5 }}
      >
        {label} {pass === null ? "·" : pass ? "OK" : "ERR"}
      </span>
    );
  };

  return (
    <section
      className={`bottom-drawer ${expanded && !collapsed ? "expanded" : ""}`}
      style={collapsed ? { height: "auto", minHeight: 0 } : undefined}
      aria-label="Validation and Diagnostics Drawer"
    >
      {onStartResize && !collapsed && (
        <div
          className={`split-handle split-handle-y ${resizing ? "dragging" : ""}`}
          onPointerDown={onStartResize}
          onDoubleClick={onToggleExpand}
          title="Drag to resize bottom panel (double-click to expand/restore)"
          role="separator"
          aria-orientation="horizontal"
          aria-label="Resize bottom drawer"
        />
      )}
      <div className="drawer-toolbar" style={{ borderBottom: collapsed ? "none" : "1px solid var(--border)" }}>
        <div className="drawer-tab-group">
          <button
            className="btn btn-ghost"
            style={{
              height: 26,
              color: tab === "validation" ? "var(--text-hi)" : undefined,
              background: tab === "validation" ? "var(--hover)" : undefined,
            }}
            onClick={() => {
              setTab("validation");
              setCollapsed(false);
            }}
          >
            <ShieldCheck size={13} /> Ladder ({evalResult?.issues.length ?? 0})
          </button>
          <button
            className="btn btn-ghost"
            style={{
              height: 26,
              color: tab === "propflow" ? "var(--text-hi)" : undefined,
              background: tab === "propflow" ? "var(--hover)" : undefined,
            }}
            onClick={() => {
              setTab("propflow");
              setCollapsed(false);
            }}
          >
            <Flame size={13} color="var(--cyan)" /> Prop Flow
          </button>
          <button
            className="btn btn-ghost"
            style={{
              height: 26,
              color: tab === "train" ? "var(--text-hi)" : undefined,
              background: tab === "train" ? "var(--hover)" : undefined,
            }}
            onClick={() => {
              setTab("train");
              setCollapsed(false);
            }}
          >
            <Activity size={13} /> Train ({runs.length})
          </button>
          <button
            className="btn btn-ghost"
            style={{
              height: 26,
              color: tab === "eval" ? "var(--text-hi)" : undefined,
              background: tab === "eval" ? "var(--hover)" : undefined,
            }}
            onClick={() => {
              setTab("eval");
              setCollapsed(false);
            }}
          >
            <Award size={13} /> Eval
          </button>
          <button
            className="btn btn-ghost"
            style={{
              height: 26,
              color: tab === "testbench" ? "var(--text-hi)" : undefined,
              background: tab === "testbench" ? "var(--hover)" : undefined,
            }}
            onClick={() => {
              setTab("testbench");
              setCollapsed(false);
            }}
          >
            <FlaskConical size={13} /> Test Bench
          </button>
          <button
            className="btn btn-ghost"
            style={{
              height: 26,
              color: tab === "l4diff" ? "var(--text-hi)" : undefined,
              background: tab === "l4diff" ? "var(--hover)" : undefined,
            }}
            onClick={() => {
              setTab("l4diff");
              setCollapsed(false);
            }}
          >
            <Play size={13} /> L4/L5 Diff
          </button>
          <button
            className="btn btn-ghost"
            style={{
              height: 26,
              color: tab === "diagnostics" ? "var(--text-hi)" : undefined,
              background: tab === "diagnostics" ? "var(--hover)" : undefined,
            }}
            onClick={() => {
              setTab("diagnostics");
              setCollapsed(false);
            }}
          >
            <Cpu size={13} /> Diagnostics
          </button>
          <button
            className="btn btn-ghost"
            style={{
              height: 26,
              color: tab === "legend" ? "var(--text-hi)" : undefined,
              background: tab === "legend" ? "var(--hover)" : undefined,
            }}
            onClick={() => {
              setTab("legend");
              setCollapsed(false);
            }}
          >
            <Palette size={13} /> Legend
          </button>
          <button
            className="btn btn-ghost"
            style={{
              height: 26,
              color: tab === "ir" ? "var(--text-hi)" : undefined,
              background: tab === "ir" ? "var(--hover)" : undefined,
            }}
            onClick={() => {
              setTab("ir");
              setCollapsed(false);
            }}
          >
            <Terminal size={13} /> IR
          </button>
        </div>

        <div className="drawer-action-group">
          {evalResult && (
            <span className="mono hide-md" style={{ fontSize: 11, color: "var(--text-mid)", marginRight: 4 }}>
              L1: {evalResult.eval_time_ms.toFixed(1)} ms · {formatCompactNumber(evalResult.total_params)} params ·{" "}
              {formatCompactNumber(evalResult.total_flops)} FLOPs
            </span>
          )}
          <div style={{ display: "inline-flex", gap: 3 }}>
            {tierPill("L1", l1Pass)}
            {tierPill("L2", l2Pass)}
            {tierPill("L3", l3Pass)}
            {tierPill("L4", l4Pass)}
            {tierPill("L5", l5Pass)}
            {tierPill("L6", l6Pass)}
          </div>
          <button className="btn" style={{ height: 24, fontSize: 11 }} onClick={onRunL1Server}>
            Verify L1
          </button>
          <button className="btn btn-primary" style={{ height: 24, fontSize: 11 }} onClick={() => onRunLadderServer("L5")} disabled={ladderLoading}>
            {ladderLoading ? "Running..." : "Run L1–L5"}
          </button>
          <button className="btn" style={{ height: 24, fontSize: 11 }} onClick={() => onRunLadderServer("L6")} disabled={ladderLoading} title="Run L1–L6 including opt-in PyTorch smoke training steps">
            Smoke L6
          </button>
          <button
            className="btn"
            style={{ height: 24, fontSize: 11 }}
            onClick={onExportBundle}
            disabled={exportLoading || !l1Pass}
            title="Validate L1–L5 and export runnable PyTorch + ONNX + HF + HTML Bundle v1 (.zip)"
          >
            <PackageCheck size={12} color="var(--cyan)" /> {exportLoading ? "Packing..." : "Export Bundle"}
          </button>
          {onExportOnnx && (
            <button
              className="btn"
              style={{ height: 24, fontSize: 11 }}
              onClick={onExportOnnx}
              disabled={exportLoading || !l1Pass}
              title="Export verified ONNX model (.onnx, opset 17)"
            >
              <FileCode2 size={12} color="var(--primary)" /> ONNX
            </button>
          )}
          {onExportHtml && (
            <button
              className="btn"
              style={{ height: 24, fontSize: 11 }}
              onClick={onExportHtml}
              disabled={exportLoading}
              title="Export offline self-contained HTML architecture & run snapshot"
            >
              <FileText size={12} color="var(--success)" /> HTML
            </button>
          )}
          {onToggleExpand && (
            <button
              className="btn btn-ghost"
              style={{ height: 24, padding: "0 6px" }}
              onClick={() => {
                setCollapsed(false);
                onToggleExpand();
              }}
              title={expanded ? "Restore bottom drawer height" : "Expand bottom drawer to cover most of workspace"}
              aria-label={expanded ? "Restore bottom drawer" : "Expand bottom drawer"}
            >
              {expanded ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
            </button>
          )}
          <button
            className="btn btn-ghost"
            style={{ height: 24, padding: "0 6px" }}
            onClick={() => setCollapsed((c) => !c)}
            aria-label="Toggle bottom drawer"
          >
            {collapsed ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="panel-scroll" style={{ padding: 12 }}>
          {tab === "validation" && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 12 }}>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {!evalResult || evalResult.issues.length === 0 ? (
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 8,
                      padding: 10,
                      borderRadius: 8,
                      background: "rgba(61, 220, 151, 0.08)",
                      border: "1px solid rgba(61, 220, 151, 0.3)",
                    }}
                  >
                    <CheckCircle2 size={16} color="var(--success)" />
                    <span>All {graph.nodes.length} nodes and {graph.edges.length} edges pass L1 static shape validation.</span>
                  </div>
                ) : (
                  evalResult.issues.map((iss, i) => (
                    <button
                      key={i}
                      onClick={() => iss.node_id && onSelectNode(iss.node_id)}
                      style={{
                        textAlign: "left",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        padding: "7px 10px",
                        borderRadius: 7,
                        background: "rgba(255, 92, 92, 0.08)",
                        border: "1px solid rgba(255, 92, 92, 0.35)",
                      }}
                    >
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <AlertCircle size={14} color="var(--error)" />
                        <span className="mono" style={{ fontWeight: 600, color: "var(--error)" }}>
                          {iss.code}
                        </span>
                        <span>{iss.message}</span>
                      </div>
                      {iss.node_id && <span className="badge mono">{iss.node_id}</span>}
                    </button>
                  ))
                )}
              </div>

              <div
                style={{
                  padding: 10,
                  borderRadius: 8,
                  background: "var(--elevated)",
                  border: "1px solid var(--border)",
                  display: "grid",
                  gap: 5,
                  alignContent: "start",
                }}
              >
                <div style={{ fontWeight: 600, fontSize: 12 }}>PyTorch L2–L5 Execution Gate</div>
                {ladderReport ? (
                  <>
                    <div
                      style={{
                        color: ladderReport.passed ? "var(--success)" : "var(--error)",
                        fontWeight: 600,
                        fontSize: 12,
                      }}
                    >
                      Highest Passed: {ladderReport.highest_passed_tier} · {ladderReport.l3?.runtime ?? "AST only"}
                    </div>
                    {ladderReport.l3 && (
                      <div className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
                        Predicted vs Actual Params: {formatCompactNumber(ladderReport.l3.predicted_params)} /{" "}
                        {formatCompactNumber(ladderReport.l3.actual_params)} ({ladderReport.l3.duration_ms} ms)
                      </div>
                    )}
                    {ladderReport.l4 && (
                      <div className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
                        L4 Output Shapes: {ladderReport.l4.output_shapes.map((s) => `(${s.join("×")})`).join(", ")} ·{" "}
                        {ladderReport.l4.mismatches.length} shape mismatches
                      </div>
                    )}
                    {ladderReport.l5 && (
                      <div className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
                        L5 Finiteness: {ladderReport.l5.failures.length === 0 ? "All tensors finite (no NaN/Inf)" : `${ladderReport.l5.failures.length} failures`}
                      </div>
                    )}
                    {ladderReport.l6 && (
                      <div className="mono" style={{ fontSize: 11, color: ladderReport.l6.passed ? "var(--success)" : "var(--error)" }}>
                        L6 Smoke Train:{" "}
                        {ladderReport.l6.passed
                          ? ladderReport.l6.steps.map((s) => `step${s.step}=${s.loss.toFixed(4)}`).join(", ")
                          : ladderReport.l6.error}
                      </div>
                    )}
                  </>
                ) : (
                  <div style={{ fontSize: 11.5, color: "var(--text-lo)" }}>
                    Click "Run L1–L5" or "Smoke L6" to verify AST, instantiation, shape diff, finiteness, and training step convergence.
                  </div>
                )}
              </div>
            </div>
          )}

          {tab === "propflow" && onRunPropProbe && onChangePropSplit && onChangePropSampleIndex && onPlayPropAnimation && onStopPropAnimation && (
            <PropagationPanel
              report={propReport}
              loading={propLoading}
              error={propError}
              propPhase={propPhase}
              activeNodeId={propActiveNodeId}
              selectedNodeId={selectedNodeId}
              split={propSplit}
              sampleIndex={propSampleIndex}
              onChangeSplit={onChangePropSplit}
              onChangeSampleIndex={onChangePropSampleIndex}
              onRunProbe={onRunPropProbe}
              onPlayAnimation={onPlayPropAnimation}
              onStopAnimation={onStopPropAnimation}
              onSelectNode={onSelectNode}
              liveFlowOnTrain={liveFlowOnTrain}
              onToggleLiveFlowOnTrain={onToggleLiveFlowOnTrain}
            />
          )}

          {tab === "train" && (
            <TrainingPanel
              project={project}
              runs={runs}
              selectedRunId={selectedRunId}
              loraConfig={loraConfig}
              onChangeLoraConfig={onChangeLoraConfig}
              onApplyPresetToGraph={onApplyPresetToGraph}
              onSelectRun={onSelectRun}
              onStartRun={onStartRun}
              onStopRun={onStopRun}
            />
          )}

          {tab === "eval" && (
            <EvaluationPanel
              run={activeRun}
              testReport={testReport}
              onEvaluateTestSplit={onEvaluateTestSplit}
            />
          )}

          {tab === "testbench" && (
            <TestBenchPanel
              runs={runs}
              selectedRunId={selectedRunId}
              modality={project?.dataset_profile?.modality ?? project?.dataset_draft?.modality ?? "image"}
            />
          )}

          {tab === "l4diff" && (
            !ladderReport?.l4 ? (
              <div style={{ color: "var(--text-lo)" }}>
                Run L1–L5 validation to inspect per-node forward shape diffs and L5 tensor numerical stats.
              </div>
            ) : (
              <div style={{ display: "grid", gap: 6 }}>
                <div style={{ display: "grid", gridTemplateColumns: "1.2fr 1fr 1fr 0.7fr 1fr", gap: 8, fontSize: 11, fontWeight: 600, color: "var(--text-lo)", padding: "0 6px" }}>
                  <span>Node</span>
                  <span>Predicted</span>
                  <span>Actual (L4)</span>
                  <span>Status</span>
                  <span>L5 Min / Max</span>
                </div>
                {ladderReport.l4.shape_diffs.map((row) => {
                  const st = ladderReport.l5?.node_stats.find((s) => s.node_id === row.node_id);
                  return (
                    <button
                      key={row.node_id}
                      onClick={() => onSelectNode(row.node_id)}
                      style={{
                        display: "grid",
                        gridTemplateColumns: "1.2fr 1fr 1fr 0.7fr 1fr",
                        gap: 8,
                        textAlign: "left",
                        alignItems: "center",
                        padding: "5px 6px",
                        borderRadius: 6,
                        border: "1px solid var(--border-subtle)",
                        background: "var(--elevated)",
                        fontSize: 11,
                      }}
                    >
                      <span className="mono" style={{ fontWeight: 600 }}>{row.node_id}</span>
                      <span className="mono" style={{ color: "var(--text-mid)" }}>
                        {row.predicted_shape ? row.predicted_shape.join("×") : "sym"}
                      </span>
                      <span className="mono" style={{ color: "var(--cyan)" }}>{row.actual_shape.join("×")}</span>
                      <span className="mono" style={{ color: row.matched && (st?.finite ?? true) ? "var(--success)" : "var(--error)" }}>
                        {row.matched && (st?.finite ?? true) ? "PASS" : "DIFF"}
                      </span>
                      <span className="mono" style={{ color: "var(--text-lo)" }}>
                        {st && st.min !== null ? `${st.min} .. ${st.max}` : "—"}
                      </span>
                    </button>
                  );
                })}
              </div>
            )
          )}

          {tab === "diagnostics" &&
            (diagnostics ? (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 10 }}>
                <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)" }}>
                  <div style={{ fontSize: 11, color: "var(--text-lo)" }}>Host & Python</div>
                  <div className="mono" style={{ fontSize: 12, marginTop: 4 }}>{diagnostics.os}</div>
                  <div className="mono" style={{ fontSize: 11.5, color: "var(--cyan)" }}>
                    Python {diagnostics.python} · {diagnostics.cpu_count} cores
                  </div>
                </div>
                <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)" }}>
                  <div style={{ fontSize: 11, color: "var(--text-lo)" }}>GPU & Acceleration</div>
                  {diagnostics.gpus.length > 0 ? (
                    diagnostics.gpus.map((g) => (
                      <div key={g.index} className="mono" style={{ fontSize: 11.5, marginTop: 4 }}>
                        {g.name} ({g.vram_free_mb}/{g.vram_total_mb} MiB free)
                      </div>
                    ))
                  ) : (
                    <div className="mono" style={{ fontSize: 11.5, marginTop: 4 }}>CPU Fallback</div>
                  )}
                </div>
                <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)" }}>
                  <div style={{ fontSize: 11, color: "var(--text-lo)" }}>Memory & Storage</div>
                  <div className="mono" style={{ fontSize: 11.5, marginTop: 4 }}>
                    RAM: {diagnostics.ram_available_gb}/{diagnostics.ram_total_gb} GB
                  </div>
                  <div className="mono" style={{ fontSize: 11.5, color: "var(--text-mid)" }}>
                    Disk: {diagnostics.disk_free_gb} GB · torch: {diagnostics.packages.torch ?? "missing"}
                  </div>
                </div>
              </div>
            ) : (
              <div style={{ color: "var(--text-lo)" }}>Loading environment diagnostics...</div>
            ))}

          {tab === "legend" && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 16 }}>
              <div>
                <div style={{ fontWeight: 600, fontSize: 11.5, marginBottom: 6 }}>Tensor-Family Wires (PRD §8.3)</div>
                <div style={{ display: "grid", gap: 5 }}>
                  {Object.entries(EDGE_FAMILY_COLORS).map(([k, v]) => (
                    <div key={k} style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12 }}>
                      <span style={{ width: 26, height: 2, background: v.color, borderBottom: v.dashed ? "2px dashed #64748B" : undefined }} />
                      <span>{v.label}</span>
                    </div>
                  ))}
                </div>
              </div>
              <div>
                <div style={{ fontWeight: 600, fontSize: 11.5, marginBottom: 6 }}>Layer Category Accents (PRD §22.2)</div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                  {Object.entries(CATEGORY_COLORS).map(([cat, hex]) => (
                    <span key={cat} className="badge" style={{ borderLeft: `3px solid ${hex}` }}>
                      {cat}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          )}

          {tab === "ir" && (
            <pre className="mono" style={{ margin: 0, fontSize: 11, color: "var(--text-mid)", whiteSpace: "pre-wrap" }}>
              {JSON.stringify(
                {
                  topo_order: evalResult?.topo_order ?? [],
                  nodes: graph.nodes.map((n) => ({
                    id: n.id,
                    op: n.catalog_id,
                    out: evalResult?.nodes[n.id]?.outputs,
                  })),
                },
                null,
                2
              )}
            </pre>
          )}
        </div>
      )}
    </section>
  );
};
