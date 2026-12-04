import React, { useMemo, useState } from "react";
import type {
  GraphDocument,
  GraphNode,
  InverseSolveResult,
  LayerDescriptor,
  NodeEvalResult,
  SuggestionBudget,
  TaskCard,
} from "@layerlab/protocol";
import { CatalogIndex, dimAsInt, formatShape } from "@layerlab/shape-engine";
import { CATEGORY_COLORS, formatCompactNumber } from "../lib/theme";
import { api, type CodeEmitResponse, type CodegenTarget, type CopilotPreset, type ValidationLadderReport } from "../lib/api";
import { CodePanel } from "./CodePanel";
import { CopilotPanel, type CopilotPresetTrigger } from "./CopilotPanel";
import { AlertTriangle, Bot, CheckCircle2, Code2, GitCompare, Lock, Plus, Sliders, Sparkles, Unlock, Wand2, X } from "lucide-react";

export type RightPanelTab = "inspector" | "code" | "diff" | "copilot";

interface InspectorPanelProps {
  rightTab: RightPanelTab;
  onChangeRightTab: (tab: RightPanelTab) => void;
  onClosePanel?: () => void;
  node: GraphNode | null;
  desc: LayerDescriptor | null;
  nodeEval: NodeEvalResult | null;
  catalogIndex: CatalogIndex;
  taskCard: TaskCard | null;
  budget: SuggestionBudget | null;
  onChangeBudget: (budget: SuggestionBudget | null) => void;
  codegenTarget: CodegenTarget;
  onChangeCodegenTarget: (t: CodegenTarget) => void;
  onValidateTarget?: (t: CodegenTarget) => void;
  emittedCode: CodeEmitResponse | null;
  codeLoading: boolean;
  diffText: string;
  ladderReport: ValidationLadderReport | null;
  onSelectNode: (nodeId: string) => void;
  onUpdateParam: (nodeId: string, paramName: string, value: unknown, affectsShape: boolean) => void;
  onUpdateNotes: (nodeId: string, notes: string) => void;
  onAppendNextLayer: (fromNodeId: string, nextDesc: LayerDescriptor) => void;
  onSuggestGhosts: (anchorNodeId: string) => void;
  projectId: string | null;
  graph: GraphDocument;
  auditOptOut: boolean;
  onToggleAuditOptOut: (next: boolean) => Promise<void>;
  pendingCopilotTrigger: CopilotPresetTrigger | null;
  onConsumeCopilotTrigger: () => void;
  onTriggerCopilotPreset: (preset: CopilotPreset, prompt: string, nodeId?: string | null) => void;
  onApplyPatchedGraph: (nextGraph: GraphDocument, label: string) => void;
  onOpenSecuritySettings: () => void;
}

export const InspectorPanel: React.FC<InspectorPanelProps> = ({
  rightTab,
  onChangeRightTab,
  onClosePanel,
  node,
  desc,
  nodeEval,
  catalogIndex,
  taskCard,
  budget,
  onChangeBudget,
  codegenTarget,
  onChangeCodegenTarget,
  onValidateTarget,
  emittedCode,
  codeLoading,
  diffText,
  ladderReport,
  onSelectNode,
  onUpdateParam,
  onUpdateNotes,
  onAppendNextLayer,
  onSuggestGhosts,
  projectId,
  graph,
  auditOptOut,
  onToggleAuditOptOut,
  pendingCopilotTrigger,
  onConsumeCopilotTrigger,
  onTriggerCopilotPreset,
  onApplyPatchedGraph,
  onOpenSecuritySettings,
}) => {
  const [unlockedParams, setUnlockedParams] = useState<Set<string>>(() => new Set());
  const [targetH, setTargetH] = useState(28);
  const [targetW, setTargetW] = useState(28);
  const [solveResult, setSolveResult] = useState<InverseSolveResult | null>(null);
  const [solving, setSolving] = useState(false);

  const primaryIn = nodeEval ? Object.values(nodeEval.inputs)[0] : undefined;
  const primaryOut = nodeEval ? Object.values(nodeEval.outputs)[0] : undefined;

  const validNextLayers = useMemo(() => {
    if (!primaryOut) return [];
    return catalogIndex.layers
      .filter((l) => l.category !== "input")
      .filter((l) => catalogIndex.checkCompatibility(l, primaryOut, taskCard).compatible)
      .slice(0, 8);
  }, [catalogIndex, primaryOut, taskCard]);

  const panelTopBar = (
    <div className="panel-header" style={{ padding: "6px 8px" }}>
      <div className="segmented" style={{ padding: 1 }}>
        <button
          className={rightTab === "inspector" ? "active" : ""}
          style={{ padding: "3px 8px", fontSize: 11.5 }}
          onClick={() => onChangeRightTab("inspector")}
        >
          <Sliders size={12} /> Inspect
        </button>
        <button
          className={rightTab === "code" ? "active" : ""}
          style={{ padding: "3px 7px", fontSize: 11.5 }}
          onClick={() => onChangeRightTab("code")}
        >
          <Code2 size={12} /> Code
        </button>
        <button
          className={rightTab === "diff" ? "active" : ""}
          style={{ padding: "3px 7px", fontSize: 11.5 }}
          onClick={() => onChangeRightTab("diff")}
        >
          <GitCompare size={12} /> Diff
        </button>
        <button
          className={rightTab === "copilot" ? "active" : ""}
          style={{ padding: "3px 7px", fontSize: 11.5 }}
          onClick={() => onChangeRightTab("copilot")}
        >
          <Bot size={12} /> Copilot
        </button>
      </div>
      {onClosePanel && (
        <button className="btn btn-ghost" style={{ height: 24, padding: "0 5px" }} onClick={onClosePanel} aria-label="Collapse right panel">
          <X size={13} />
        </button>
      )}
    </div>
  );

  if (rightTab === "copilot") {
    return (
      <aside className="inspector-panel" aria-label="AI Copilot">
        {panelTopBar}
        <CopilotPanel
          projectId={projectId}
          auditOptOut={auditOptOut}
          onToggleAuditOptOut={onToggleAuditOptOut}
          graph={graph}
          taskCard={taskCard}
          selectedNodeId={node?.id ?? null}
          onSelectNode={onSelectNode}
          codegenTarget={codegenTarget}
          pendingTrigger={pendingCopilotTrigger}
          onConsumePendingTrigger={onConsumeCopilotTrigger}
          onApplyPatchedGraph={onApplyPatchedGraph}
          onOpenSecuritySettings={onOpenSecuritySettings}
        />
      </aside>
    );
  }

  if (rightTab === "code" || rightTab === "diff") {
    return (
      <aside className="inspector-panel" aria-label="Code and Diff Viewer">
        {panelTopBar}
        <CodePanel
          mode={rightTab}
          target={codegenTarget}
          onChangeTarget={onChangeCodegenTarget}
          onValidateTarget={onValidateTarget}
          emitted={emittedCode}
          diffText={diffText}
          selectedNodeId={node?.id ?? null}
          ladderReport={ladderReport}
          loading={codeLoading}
          onSelectNode={onSelectNode}
        />
      </aside>
    );
  }

  if (!node || !desc) {
    return (
      <aside className="inspector-panel" aria-label="Node Inspector">
        {panelTopBar}
        <div className="panel-scroll" style={{ display: "grid", placeItems: "center", color: "var(--text-lo)", textAlign: "center" }}>
          <div>
            <Sliders size={22} style={{ marginBottom: 8, opacity: 0.6 }} />
            <div style={{ fontSize: 12.5, color: "var(--text-mid)", fontWeight: 500 }}>No Layer Selected</div>
            <div style={{ fontSize: 11.5, marginTop: 4 }}>Click any node in 2D or slab in 3D to inspect shapes, derivation math, and constraints.</div>
          </div>
        </div>
      </aside>
    );
  }

  const accent = CATEGORY_COLORS[desc.category];
  const supportsInverseSolve =
    (desc.rule.kind === "conv2d" || desc.rule.kind === "pool2d" || desc.rule.kind === "conv_transpose2d") &&
    primaryIn &&
    primaryIn.dims.length === 4;

  const runInverseSolve = async () => {
    if (!primaryIn || primaryIn.dims.length !== 4) return;
    const inH = dimAsInt(primaryIn.dims[2]) ?? 56;
    const inW = dimAsInt(primaryIn.dims[3]) ?? 56;
    const k = (node.arch_params.kernel_size as [number, number]) ?? [3, 3];
    const s = (node.arch_params.stride as [number, number]) ?? [1, 1];
    const p = (node.arch_params.padding as [number, number]) ?? [1, 1];
    const d = (node.arch_params.dilation as [number, number]) ?? [1, 1];
    setSolving(true);
    try {
      const res = await api.solveInverse({
        layer_kind: desc.rule.kind as "conv2d" | "pool2d" | "conv_transpose2d",
        in_h: inH,
        in_w: inW,
        target_h: targetH,
        target_w: targetW,
        kernel_size: k,
        current_stride: s,
        current_padding: p,
        current_dilation: d,
      });
      setSolveResult(res);
    } finally {
      setSolving(false);
    }
  };

  return (
    <aside className="inspector-panel" aria-label="Node Inspector">
      {panelTopBar}
      <div
        style={{
          padding: "8px 12px",
          borderBottom: "1px solid var(--border-subtle)",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 6,
          fontSize: 12,
          fontWeight: 600,
        }}
      >
        <span style={{ display: "inline-flex", alignItems: "center", gap: 6, minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
          <span style={{ width: 8, height: 8, borderRadius: 99, background: accent, flexShrink: 0 }} />
          {node.label || desc.name}
        </span>
        <span className="badge mono">{desc.pytorch_class}</span>
      </div>

      <div className="panel-scroll" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        {/* Input / Output Shapes */}
        <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 6 }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
            <span style={{ color: "var(--text-lo)" }}>Input</span>
            <span className="mono" style={{ color: "var(--text-hi)" }}>
              {primaryIn ? `${primaryIn.layout} (${formatShape(primaryIn.dims)})` : "—"}
            </span>
          </div>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
            <span style={{ color: "var(--text-lo)" }}>Output</span>
            <span className="mono" style={{ color: nodeEval?.status === "error" ? "var(--error)" : "var(--cyan)", fontWeight: 600 }}>
              {primaryOut ? `${primaryOut.layout} (${formatShape(primaryOut.dims)})` : "—"}
            </span>
          </div>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
            <span style={{ color: "var(--text-lo)" }}>Params / FLOPs</span>
            <span className="mono" style={{ color: "var(--text-mid)" }}>
              {formatCompactNumber(nodeEval?.params_count ?? 0)} / {formatCompactNumber(nodeEval?.flops_count ?? 0)}
            </span>
          </div>
        </div>

        {/* Node Provenance (Pretrained Weight Map FR-M08-06) */}
        {node.provenance && (
          <div style={{ padding: 9, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", fontSize: 11, display: "grid", gap: 4 }}>
            <div style={{ fontWeight: 600, color: "var(--cyan)" }}>Pretrained Weight Provenance</div>
            {Array.isArray((node.provenance as { weight_keys?: string[] }).weight_keys) &&
              (node.provenance as { weight_keys: string[] }).weight_keys.length > 0 && (
                <div className="mono" style={{ fontSize: 10, color: "var(--text-mid)", wordBreak: "break-all" }}>
                  Keys: {(node.provenance as { weight_keys: string[] }).weight_keys.join(", ")}
                </div>
              )}
            {node.frozen && (
              <div style={{ color: "var(--warn)", fontSize: 10.5 }}>
                <Lock size={10} /> Layer weights frozen (`requires_grad=False`)
              </div>
            )}
          </div>
        )}

        {/* Derivation Formula */}
        <div style={{ padding: 10, borderRadius: 8, background: "var(--bg)", border: "1px solid var(--border-subtle)" }}>
          <div style={{ fontSize: 10.5, textTransform: "uppercase", color: "var(--text-lo)", marginBottom: 4 }}>
            Shape Derivation
          </div>
          <div className="mono" style={{ fontSize: 11.5, color: "var(--text-hi)", wordBreak: "break-word" }}>
            {nodeEval?.derivation ?? desc.docs.formula}
          </div>
          <div style={{ fontSize: 11, color: "var(--text-mid)", marginTop: 6 }}>{desc.docs.summary}</div>
        </div>

        {/* Errors & Fix Hints */}
        {nodeEval && nodeEval.issues.length > 0 && (
          <div style={{ display: "grid", gap: 6 }}>
            {nodeEval.issues.map((iss, idx) => (
              <div
                key={idx}
                style={{
                  padding: 9,
                  borderRadius: 8,
                  background: "rgba(255, 92, 92, 0.08)",
                  border: "1px solid rgba(255, 92, 92, 0.45)",
                  fontSize: 11.5,
                }}
              >
                <div style={{ fontWeight: 600, color: "var(--error)" }}>
                  {iss.code} · {iss.rule}
                </div>
                <div style={{ marginTop: 2 }}>{iss.message}</div>
                {iss.fixes.length > 0 && (
                  <div style={{ marginTop: 4, color: "var(--text-mid)", fontSize: 11 }}>
                    Fix: {iss.fixes.join("; ")}
                  </div>
                )}
              </div>
            ))}
          </div>
        )}

        {/* Parameters with Derived/Locked & Shape-Affecting Indicators */}
        <div style={{ display: "grid", gap: 8 }}>
          <div style={{ fontSize: 11, fontWeight: 600, color: "var(--text-lo)", textTransform: "uppercase" }}>
            Parameters
          </div>
          {desc.params.map((pd) => {
            const derivedVal = nodeEval?.derived_params[pd.name];
            const lockedSource = nodeEval?.locked_params[pd.name];
            const isUnlocked = unlockedParams.has(`${node.id}:${pd.name}`);
            const isLocked = Boolean(lockedSource) && !isUnlocked;
            const curVal = derivedVal !== undefined && isLocked ? derivedVal : (node.arch_params[pd.name] ?? pd.default);

            return (
              <div key={pd.name} style={{ display: "grid", gap: 4 }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 11.5 }}>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                    {pd.label}
                    {!pd.affects_shape && (
                      <span className="badge" style={{ fontSize: 9.5 }} title="Changing train-time params skips shape revalidation">
                        train-time
                      </span>
                    )}
                  </span>
                  {lockedSource && (
                    <button
                      className="btn-ghost"
                      style={{ border: "none", padding: "0 4px", fontSize: 10.5, display: "inline-flex", alignItems: "center", gap: 3, color: isLocked ? "var(--cyan)" : "var(--warn)" }}
                      onClick={() => {
                        const next = new Set(unlockedParams);
                        const k = `${node.id}:${pd.name}`;
                        if (next.has(k)) next.delete(k);
                        else next.add(k);
                        setUnlockedParams(next);
                      }}
                      title={isLocked ? `Locked by ${lockedSource}. Click to override.` : "Click to re-lock to upstream"}
                    >
                      {isLocked ? <Lock size={10} /> : <Unlock size={10} />}
                      {isLocked ? `from ${lockedSource}` : "overridden"}
                    </button>
                  )}
                </div>

                {pd.type === "bool" ? (
                  <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
                    <input
                      type="checkbox"
                      checked={Boolean(curVal)}
                      disabled={isLocked}
                      onChange={(e) => onUpdateParam(node.id, pd.name, e.target.checked, pd.affects_shape)}
                    />
                    <span>{Boolean(curVal) ? "Enabled" : "Disabled"}</span>
                  </label>
                ) : pd.type === "enum" && pd.choices ? (
                  <select
                    className="input-field"
                    value={String(curVal)}
                    disabled={isLocked}
                    onChange={(e) => onUpdateParam(node.id, pd.name, e.target.value, pd.affects_shape)}
                  >
                    {pd.choices.map((ch) => (
                      <option key={String(ch)} value={String(ch)}>
                        {String(ch)}
                      </option>
                    ))}
                  </select>
                ) : pd.type === "int_pair" ? (
                  <div style={{ display: "flex", gap: 6 }}>
                    {[0, 1].map((idx) => {
                      const arr = Array.isArray(curVal) ? curVal : [curVal, curVal];
                      return (
                        <input
                          key={idx}
                          type="number"
                          className="input-field mono"
                          disabled={isLocked}
                          value={Number(arr[idx] ?? 1)}
                          onChange={(e) => {
                            const next = [...arr];
                            next[idx] = parseInt(e.target.value || "0", 10);
                            onUpdateParam(node.id, pd.name, next, pd.affects_shape);
                          }}
                        />
                      );
                    })}
                  </div>
                ) : pd.type === "int_list" ? (
                  <input
                    className="input-field mono"
                    disabled={isLocked}
                    value={Array.isArray(curVal) ? curVal.join(", ") : String(curVal)}
                    onChange={(e) => {
                      const list = e.target.value
                        .split(",")
                        .map((x) => parseInt(x.trim(), 10))
                        .filter((x) => !Number.isNaN(x));
                      if (list.length > 0) onUpdateParam(node.id, pd.name, list, pd.affects_shape);
                    }}
                  />
                ) : (
                  <input
                    type={pd.type === "string" ? "text" : "number"}
                    step={pd.type === "float" ? "0.01" : "1"}
                    className="input-field mono"
                    disabled={isLocked}
                    value={String(curVal)}
                    onChange={(e) => {
                      const val =
                        pd.type === "string"
                          ? e.target.value
                          : pd.type === "float"
                          ? parseFloat(e.target.value || "0")
                          : parseInt(e.target.value || "0", 10);
                      onUpdateParam(node.id, pd.name, val, pd.affects_shape);
                    }}
                  />
                )}
              </div>
            );
          })}
        </div>

        {/* Inverse Output Shape Solver (FR-M04-03) */}
        {supportsInverseSolve && (
          <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 8 }}>
            <div style={{ fontSize: 11.5, fontWeight: 600, display: "flex", alignItems: "center", gap: 6 }}>
              <Wand2 size={13} color="var(--primary)" /> Output Shape Pinning (Inverse Solve)
            </div>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <input
                type="number"
                className="input-field mono"
                value={targetH}
                onChange={(e) => setTargetH(Math.max(1, parseInt(e.target.value || "1", 10)))}
                aria-label="Target H"
              />
              <span>×</span>
              <input
                type="number"
                className="input-field mono"
                value={targetW}
                onChange={(e) => setTargetW(Math.max(1, parseInt(e.target.value || "1", 10)))}
                aria-label="Target W"
              />
              <button className="btn btn-primary" onClick={runInverseSolve} disabled={solving}>
                {solving ? "..." : "Solve"}
              </button>
            </div>
            {solveResult && (
              <div style={{ fontSize: 11, display: "grid", gap: 5 }}>
                <div style={{ color: solveResult.status === "no_solution" ? "var(--error)" : solveResult.status === "ambiguous" ? "var(--warn)" : "var(--success)", display: "flex", alignItems: "center", gap: 5 }}>
                  {solveResult.status === "no_solution" ? <AlertTriangle size={12} /> : <CheckCircle2 size={12} />}
                  {solveResult.message}
                </div>
                {solveResult.candidates.map((cand, i) => (
                  <button
                    key={i}
                    className="btn"
                    style={{ justifyContent: "space-between", height: 26, fontSize: 11 }}
                    onClick={() => {
                      const p = cand.params;
                      if (p.stride) onUpdateParam(node.id, "stride", p.stride, true);
                      if (p.padding) onUpdateParam(node.id, "padding", p.padding, true);
                      if (p.dilation && desc.params.some((x) => x.name === "dilation")) {
                        onUpdateParam(node.id, "dilation", p.dilation, true);
                      }
                    }}
                  >
                    <span className="mono">
                      s={JSON.stringify(cand.params.stride)} p={JSON.stringify(cand.params.padding)}
                    </span>
                    <span style={{ color: "var(--primary)" }}>Apply</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Valid Next Layers & M05 Ghost Tree (FR-M01-14, FR-M05-01, FR-M05-07) */}
        <div style={{ display: "grid", gap: 8, padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)" }}>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
            <span style={{ fontSize: 11, fontWeight: 600, color: "var(--text-mid)", textTransform: "uppercase", display: "flex", alignItems: "center", gap: 5 }}>
              <Sparkles size={12} color="var(--primary)" /> Ghost Lookahead & Budget
            </span>
            <button
              className="btn btn-primary"
              style={{ height: 24, padding: "0 9px", fontSize: 11 }}
              onClick={() => onSuggestGhosts(node.id)}
              title="Open Depth-3 Ghost Tree on canvas (M05)"
            >
              <Sparkles size={11} /> Ghosts (D3)
            </button>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
            <label style={{ display: "grid", gap: 3, fontSize: 10.5, color: "var(--text-lo)" }}>
              Max Params
              <input
                type="number"
                className="input-field mono"
                style={{ height: 26, fontSize: 11 }}
                placeholder="No limit"
                value={budget?.max_params ?? ""}
                onChange={(e) => {
                  const v = parseInt(e.target.value, 10);
                  onChangeBudget({ ...(budget ?? {}), max_params: Number.isFinite(v) && v > 0 ? v : null });
                }}
              />
            </label>
            <label style={{ display: "grid", gap: 3, fontSize: 10.5, color: "var(--text-lo)" }}>
              Max VRAM (MB)
              <input
                type="number"
                className="input-field mono"
                style={{ height: 26, fontSize: 11 }}
                placeholder="No limit"
                value={budget?.max_vram_mb ?? ""}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  onChangeBudget({ ...(budget ?? {}), max_vram_mb: Number.isFinite(v) && v > 0 ? v : null });
                }}
              />
            </label>
          </div>

          {validNextLayers.length > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
              {validNextLayers.map((nl) => (
                <button
                  key={nl.id}
                  className="btn"
                  style={{ height: 24, padding: "0 8px", fontSize: 11 }}
                  onClick={() => onAppendNextLayer(node.id, nl)}
                >
                  <Plus size={11} /> {nl.name}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Copilot Quick Actions for Selected Block (FR-M09-09) */}
        <div style={{ display: "grid", gap: 6 }}>
          <div style={{ fontSize: 11, fontWeight: 600, color: "var(--text-lo)", textTransform: "uppercase", letterSpacing: "0.05em" }}>
            Copilot Block Actions
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
            <button
              className="btn"
              style={{ height: 24, padding: "0 8px", fontSize: 11 }}
              onClick={() => onTriggerCopilotPreset("explain_block", `Explain ${desc.name} (${node.id}) shape math`, node.id)}
            >
              <Bot size={11} /> Explain Block
            </button>
            <button
              className="btn"
              style={{ height: 24, padding: "0 8px", fontSize: 11 }}
              onClick={() => onTriggerCopilotPreset("why_invalid", `Check why ${node.id} is invalid or suboptimal`, node.id)}
            >
              <Bot size={11} /> Why Invalid
            </button>
            <button
              className="btn"
              style={{ height: 24, padding: "0 8px", fontSize: 11 }}
              onClick={() => onTriggerCopilotPreset("suggest_next_layers", `Suggest next layers after ${node.id}`, node.id)}
            >
              <Sparkles size={11} /> Next Layers
            </button>
          </div>
        </div>

        {/* Notes (train-time / annotation) */}
        <label style={{ display: "grid", gap: 4, fontSize: 11.5 }}>
          <span style={{ color: "var(--text-lo)" }}>Annotations / Notes</span>
          <textarea
            className="input-field"
            style={{ height: 56, padding: 8, resize: "vertical" }}
            value={node.notes}
            onChange={(e) => onUpdateNotes(node.id, e.target.value)}
            placeholder="Notes exported as code comments in P2..."
          />
        </label>
      </div>
    </aside>
  );
};
