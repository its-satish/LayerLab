import React, { useState } from "react";
import type { GraphDocument, GraphEvalResult } from "@layerlab/protocol";
import type { DiagnosticsReport, L3ValidationReport } from "../lib/api";
import { CATEGORY_COLORS, EDGE_FAMILY_COLORS, formatCompactNumber } from "../lib/theme";
import { AlertCircle, CheckCircle2, Cpu, ShieldCheck, Terminal, Palette, ChevronDown, ChevronUp } from "lucide-react";

interface BottomDrawerProps {
  graph: GraphDocument;
  evalResult: GraphEvalResult | null;
  l3Report: L3ValidationReport | null;
  l3Loading: boolean;
  diagnostics: DiagnosticsReport | null;
  onRunL1Server: () => void;
  onRunL3Server: () => void;
  onSelectNode: (nodeId: string) => void;
}

export const BottomDrawer: React.FC<BottomDrawerProps> = ({
  graph,
  evalResult,
  l3Report,
  l3Loading,
  diagnostics,
  onRunL1Server,
  onRunL3Server,
  onSelectNode,
}) => {
  const [tab, setTab] = useState<"validation" | "diagnostics" | "legend" | "ir">("validation");
  const [collapsed, setCollapsed] = useState(false);

  return (
    <section className="bottom-drawer" style={{ height: collapsed ? 36 : 205 }} aria-label="Validation and Diagnostics Drawer">
      <div
        style={{
          height: 36,
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "0 12px",
          borderBottom: collapsed ? "none" : "1px solid var(--border)",
          background: "var(--surface)",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          <button
            className={`btn btn-ghost ${tab === "validation" ? "active" : ""}`}
            style={{ height: 26, color: tab === "validation" ? "var(--text-hi)" : undefined, background: tab === "validation" ? "var(--hover)" : undefined }}
            onClick={() => { setTab("validation"); setCollapsed(false); }}
          >
            <ShieldCheck size={13} /> Validation Ladder ({evalResult?.issues.length ?? 0} issues)
          </button>
          <button
            className="btn btn-ghost"
            style={{ height: 26, color: tab === "diagnostics" ? "var(--text-hi)" : undefined, background: tab === "diagnostics" ? "var(--hover)" : undefined }}
            onClick={() => { setTab("diagnostics"); setCollapsed(false); }}
          >
            <Cpu size={13} /> Environment Diagnostics
          </button>
          <button
            className="btn btn-ghost"
            style={{ height: 26, color: tab === "legend" ? "var(--text-hi)" : undefined, background: tab === "legend" ? "var(--hover)" : undefined }}
            onClick={() => { setTab("legend"); setCollapsed(false); }}
          >
            <Palette size={13} /> Legend
          </button>
          <button
            className="btn btn-ghost"
            style={{ height: 26, color: tab === "ir" ? "var(--text-hi)" : undefined, background: tab === "ir" ? "var(--hover)" : undefined }}
            onClick={() => { setTab("ir"); setCollapsed(false); }}
          >
            <Terminal size={13} /> Graph IR
          </button>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          {evalResult && (
            <span className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
              L1: {evalResult.eval_time_ms.toFixed(2)} ms · {evalResult.cache_hits} cache hits · {formatCompactNumber(evalResult.total_params)} params · {formatCompactNumber(evalResult.total_flops)} FLOPs
            </span>
          )}
          <button className="btn" style={{ height: 24, fontSize: 11 }} onClick={onRunL1Server}>
            Verify L1 (Server)
          </button>
          <button className="btn btn-primary" style={{ height: 24, fontSize: 11 }} onClick={onRunL3Server} disabled={l3Loading}>
            {l3Loading ? "Running L3..." : "Run L3 Sandbox"}
          </button>
          <button className="btn btn-ghost" style={{ height: 24, padding: "0 6px" }} onClick={() => setCollapsed((c) => !c)} aria-label="Toggle bottom drawer">
            {collapsed ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>
        </div>
      </div>

      {!collapsed && (
        <div className="panel-scroll" style={{ padding: 12 }}>
          {tab === "validation" && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 320px", gap: 14 }}>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {(!evalResult || evalResult.issues.length === 0) ? (
                  <div style={{ display: "flex", alignItems: "center", gap: 8, padding: 10, borderRadius: 8, background: "rgba(61, 220, 151, 0.08)", border: "1px solid rgba(61, 220, 151, 0.3)" }}>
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
                        <span className="mono" style={{ fontWeight: 600, color: "var(--error)" }}>{iss.code}</span>
                        <span>{iss.message}</span>
                      </div>
                      {iss.node_id && <span className="badge mono">{iss.node_id}</span>}
                    </button>
                  ))
                )}
              </div>

              <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 5, alignContent: "start" }}>
                <div style={{ fontWeight: 600, fontSize: 12 }}>L3 Sandbox Instantiation Report</div>
                {l3Report ? (
                  <>
                    <div style={{ color: l3Report.passed ? "var(--success)" : "var(--error)", fontWeight: 600, fontSize: 12 }}>
                      {l3Report.passed ? "PASSED" : "FAILED"} · {l3Report.duration_ms} ms
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
                      Runtime: {l3Report.runtime}
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
                      Predicted vs Actual Params: {formatCompactNumber(l3Report.predicted_params)} / {formatCompactNumber(l3Report.actual_params)}
                    </div>
                    <div className="mono" style={{ fontSize: 11, color: "var(--text-lo)" }}>
                      Graph Hash: {l3Report.graph_hash}
                    </div>
                  </>
                ) : (
                  <div style={{ fontSize: 11.5, color: "var(--text-lo)" }}>
                    Click "Run L3 Sandbox" to instantiate modules in an isolated subprocess and verify parameter counts.
                  </div>
                )}
              </div>
            </div>
          )}

          {tab === "diagnostics" && (
            diagnostics ? (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 10 }}>
                <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)" }}>
                  <div style={{ fontSize: 11, color: "var(--text-lo)" }}>Host & Python</div>
                  <div className="mono" style={{ fontSize: 12, marginTop: 4 }}>{diagnostics.os}</div>
                  <div className="mono" style={{ fontSize: 11.5, color: "var(--cyan)" }}>Python {diagnostics.python} · {diagnostics.cpu_count} cores</div>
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
                    Disk Free: {diagnostics.disk_free_gb} GB · ffmpeg: {diagnostics.ffmpeg_available ? "yes" : "missing"}
                  </div>
                </div>
              </div>
            ) : (
              <div style={{ color: "var(--text-lo)" }}>Loading environment diagnostics...</div>
            )
          )}

          {tab === "legend" && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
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
