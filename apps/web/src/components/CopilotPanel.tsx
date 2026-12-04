import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { GraphDocument, TaskCard } from "@layerlab/protocol";
import {
  api,
  type CodegenTarget,
  type CopilotChatResponse,
  type CopilotPatchProposal,
  type CopilotPreset,
} from "../lib/api";
import {
  AlertTriangle,
  ArrowUpRight,
  Bot,
  Check,
  FileText,
  FlaskConical,
  Send,
  Settings,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  Wrench,
  X,
} from "lucide-react";

interface CopilotTurn {
  id: string;
  role: "user" | "assistant";
  content: string;
  mode?: CopilotChatResponse["mode"];
  setupGuidance?: string | null;
  toolsUsed?: CopilotChatResponse["tools_used"];
  citations?: CopilotChatResponse["citations"];
  patchProposal?: CopilotPatchProposal | null;
  patchState?: "pending" | "accepted" | "rejected";
  auditId?: number | null;
}

export interface CopilotPresetTrigger {
  id: number;
  preset: CopilotPreset;
  prompt: string;
  nodeId?: string | null;
  target?: CodegenTarget;
}

interface CopilotPanelProps {
  projectId: string | null;
  auditOptOut: boolean;
  onToggleAuditOptOut: (next: boolean) => Promise<void>;
  graph: GraphDocument;
  taskCard: TaskCard | null;
  selectedNodeId: string | null;
  onSelectNode?: (nodeId: string) => void;
  codegenTarget: CodegenTarget;
  pendingTrigger: CopilotPresetTrigger | null;
  onConsumePendingTrigger: () => void;
  onApplyPatchedGraph: (nextGraph: GraphDocument, label: string) => void;
  onOpenSecuritySettings: () => void;
}

const PRESET_BUTTONS: Array<{ preset: CopilotPreset; label: string; prompt: string }> = [
  { preset: "explain_block", label: "Explain Block", prompt: "Explain selected block shape math and formula" },
  { preset: "why_invalid", label: "Why Invalid?", prompt: "Diagnose graph errors or suggest validation fixes" },
  { preset: "convert_target", label: "Convert Target", prompt: "Convert this architecture to Keras Functional / Flax NHWC" },
  { preset: "suggest_next_layers", label: "Suggest Layers", prompt: "Suggest valid next layers after selection" },
  { preset: "draft_training_script", label: "Draft Config", prompt: "Draft a recommended training RunConfig" },
];

function cleanLatexText(s: string): string {
  let out = s
    .replace(/\$\$([\s\S]*?)\$\$/g, (_, inner: string) => inner.trim())
    .replace(/\$([^$\n]+)\$/g, (_, inner: string) => inner.trim())
    .replace(/\\text\{([^}]*)\}/g, "$1")
    .replace(/\\sqrt\{([^}]*)\}/g, "√($1)")
    .replace(/\\frac\{([^}]*)\}\{([^}]*)\}/g, "($1) / ($2)")
    .replace(/\\frac\{([^}]*)\}\{([^}]*)\}/g, "($1) / ($2)")
    .replace(/\\times/g, "×")
    .replace(/\\to|\\rightarrow/g, "→")
    .replace(/\\cdot/g, "·")
    .replace(/\\dots|\\ldots/g, "…")
    .replace(/\\left|\\right/g, "")
    .replace(/\\max/g, "max")
    .replace(/\\min/g, "min")
    .replace(/\\lfloor/g, "⌊")
    .replace(/\\rfloor/g, "⌋")
    .replace(/\\lceil/g, "⌈")
    .replace(/\\rceil/g, "⌉")
    .replace(/\\mu/g, "μ")
    .replace(/\\sigma/g, "σ")
    .replace(/\\epsilon/g, "ε")
    .replace(/\\gamma/g, "γ")
    .replace(/\\beta/g, "β")
    .replace(/\\alpha/g, "α")
    .replace(/\\leq/g, "≤")
    .replace(/\\geq/g, "≥")
    .replace(/\\_/g, "_");
  return out;
}

function renderInlineMarkdown(
  line: string,
  nodeLookup?: Map<string, string>,
  onSelectNode?: (nodeId: string) => void
): React.ReactNode[] {
  const cleaned = cleanLatexText(line);
  const parts = cleaned.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith("`") && part.endsWith("`") && part.length >= 2) {
      const token = part.slice(1, -1);
      const matchedNodeId = nodeLookup?.get(token.trim());
      if (matchedNodeId && onSelectNode) {
        return (
          <button
            key={idx}
            type="button"
            className="mono"
            onClick={() => onSelectNode(matchedNodeId)}
            title={`Jump to block ${matchedNodeId} on canvas`}
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 2,
              background: "var(--bg)",
              border: "1px solid var(--cyan)",
              borderRadius: 4,
              padding: "0 5px",
              fontSize: "0.92em",
              color: "var(--cyan)",
              cursor: "pointer",
              lineHeight: 1.35,
            }}
          >
            {token}
            <ArrowUpRight size={10} />
          </button>
        );
      }
      return (
        <code
          key={idx}
          className="mono"
          style={{
            background: "var(--bg)",
            border: "1px solid var(--border-subtle)",
            borderRadius: 4,
            padding: "0 4px",
            fontSize: "0.92em",
            color: "var(--cyan)",
          }}
        >
          {token}
        </code>
      );
    }
    if (part.startsWith("**") && part.endsWith("**") && part.length >= 4) {
      return (
        <strong key={idx} style={{ color: "var(--text-hi)" }}>
          {renderInlineMarkdown(part.slice(2, -2), nodeLookup, onSelectNode)}
        </strong>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

const CopilotMarkdown: React.FC<{
  text: string;
  nodeLookup?: Map<string, string>;
  onSelectNode?: (nodeId: string) => void;
}> = ({ text, nodeLookup, onSelectNode }) => {
  if (!text) return <span>...</span>;
  const normalized = cleanLatexText(text);
  const segments = normalized.split(/(```[\s\S]*?```)/g);

  return (
    <div style={{ fontSize: 12, lineHeight: 1.5, display: "grid", gap: 6, wordBreak: "break-word" }}>
      {segments.map((seg, sIdx) => {
        if (seg.startsWith("```") && seg.endsWith("```")) {
          const lines = seg.slice(3, -3).split("\n");
          const body = (lines[0] && /^[a-z0-9_-]+$/i.test(lines[0].trim()) ? lines.slice(1) : lines).join("\n").trim();
          return (
            <pre
              key={sIdx}
              className="mono"
              style={{
                margin: 0,
                padding: 8,
                borderRadius: 6,
                background: "var(--code-bg)",
                border: "1px solid var(--border)",
                fontSize: 10.5,
                overflowX: "auto",
                whiteSpace: "pre",
              }}
            >
              {body}
            </pre>
          );
        }

        const lines = seg.split("\n");
        const blocks: React.ReactNode[] = [];
        let listItems: { ordered: boolean; items: string[] } | null = null;
        const flushList = (keyPrefix: string) => {
          if (!listItems) return;
          const Tag = listItems.ordered ? "ol" : "ul";
          blocks.push(
            <Tag key={keyPrefix} style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 3 }}>
              {listItems.items.map((it, i) => (
                <li key={i}>{renderInlineMarkdown(it, nodeLookup, onSelectNode)}</li>
              ))}
            </Tag>
          );
          listItems = null;
        };

        lines.forEach((rawLine, lIdx) => {
          const ln = rawLine.trimEnd();
          const trimmed = ln.trim();
          if (!trimmed) {
            flushList(`l_${sIdx}_${lIdx}`);
            return;
          }
          if (/^[-*_]{3,}$/.test(trimmed)) {
            flushList(`hr_${sIdx}_${lIdx}`);
            blocks.push(<hr key={`hr_${sIdx}_${lIdx}`} style={{ border: "none", borderTop: "1px solid var(--border-subtle)", margin: "2px 0" }} />);
            return;
          }
          const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
          if (hMatch) {
            flushList(`lh_${sIdx}_${lIdx}`);
            blocks.push(
              <div key={`h_${sIdx}_${lIdx}`} style={{ fontWeight: 700, fontSize: 12.5, color: "var(--text-hi)", marginTop: 2 }}>
                {renderInlineMarkdown(hMatch[2], nodeLookup, onSelectNode)}
              </div>
            );
            return;
          }
          const ulMatch = trimmed.match(/^(?:[-*•])\s+(.+)$/);
          if (ulMatch) {
            if (listItems && listItems.ordered) flushList(`lo_${sIdx}_${lIdx}`);
            if (!listItems) listItems = { ordered: false, items: [] };
            listItems.items.push(ulMatch[1]);
            return;
          }
          const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
          if (olMatch) {
            if (listItems && !listItems.ordered) flushList(`lu_${sIdx}_${lIdx}`);
            if (!listItems) listItems = { ordered: true, items: [] };
            listItems.items.push(olMatch[1]);
            return;
          }
          flushList(`lp_${sIdx}_${lIdx}`);
          blocks.push(<div key={`p_${sIdx}_${lIdx}`}>{renderInlineMarkdown(trimmed, nodeLookup, onSelectNode)}</div>);
        });
        flushList(`lend_${sIdx}`);
        return <React.Fragment key={sIdx}>{blocks}</React.Fragment>;
      })}
    </div>
  );
};

export const CopilotPanel: React.FC<CopilotPanelProps> = ({
  projectId,
  auditOptOut,
  onToggleAuditOptOut,
  graph,
  taskCard,
  selectedNodeId,
  onSelectNode,
  codegenTarget,
  pendingTrigger,
  onConsumePendingTrigger,
  onApplyPatchedGraph,
  onOpenSecuritySettings,
}) => {
  const [turns, setTurns] = useState<CopilotTurn[]>([]);
  const [prompt, setPrompt] = useState("");
  const [pastedExcerpt, setPastedExcerpt] = useState("");
  const [showPasteBox, setShowPasteBox] = useState(false);
  const [offlineOnly, setOfflineOnly] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [connStatus, setConnStatus] = useState<string | null>(null);
  const [patchBusyId, setPatchBusyId] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  const nodeLookup = useMemo(() => {
    const map = new Map<string, string>();
    const labelCounts = new Map<string, number>();
    for (const n of graph.nodes) {
      map.set(n.id, n.id);
      if (n.label) labelCounts.set(n.label, (labelCounts.get(n.label) ?? 0) + 1);
    }
    for (const n of graph.nodes) {
      if (n.label && labelCounts.get(n.label) === 1 && !map.has(n.label)) {
        map.set(n.label, n.id);
      }
    }
    return map;
  }, [graph.nodes]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "auto" });
  }, [turns]);

  const sendPrompt = useCallback(
    async (
      text: string,
      opts?: { preset?: CopilotPreset; nodeId?: string | null; target?: CodegenTarget }
    ) => {
      const trimmed = text.trim();
      if (!trimmed || streaming) return;

      const userTurn: CopilotTurn = {
        id: `u_${Date.now()}`,
        role: "user",
        content: trimmed,
      };
      const assistantId = `a_${Date.now() + 1}`;
      const placeholder: CopilotTurn = {
        id: assistantId,
        role: "assistant",
        content: "",
        toolsUsed: [],
        citations: [],
        patchProposal: null,
        patchState: "pending",
      };
      setTurns((prev) => [...prev, userTurn, placeholder]);
      setPrompt("");
      setStreaming(true);

      const ctrl = new AbortController();
      abortRef.current = ctrl;

      try {
        await api.copilotStream(
          {
            project_id: projectId,
            graph,
            task_card: taskCard,
            prompt: trimmed,
            preset: opts?.preset ?? null,
            selected_node_id: opts?.nodeId ?? selectedNodeId,
            target: opts?.target ?? (codegenTarget === "pytorch" ? "keras" : codegenTarget),
            offline_only: offlineOnly,
            pasted_excerpt: pastedExcerpt.trim() || null,
          },
          ctrl.signal,
          (ev) => {
            setTurns((prev) =>
              prev.map((t) => {
                if (t.id !== assistantId) return t;
                if (ev.event === "meta" && ev.data && typeof ev.data === "object") {
                  const d = ev.data as { mode?: CopilotChatResponse["mode"]; audit_id?: number | null };
                  return { ...t, mode: d.mode, auditId: d.audit_id ?? null };
                }
                if (ev.event === "tool" && ev.data && typeof ev.data === "object") {
                  return { ...t, toolsUsed: [...(t.toolsUsed ?? []), ev.data as CopilotChatResponse["tools_used"][0]] };
                }
                if (ev.event === "citations" && Array.isArray(ev.data)) {
                  return { ...t, citations: ev.data as CopilotChatResponse["citations"] };
                }
                if (ev.event === "patch" && ev.data && typeof ev.data === "object") {
                  return { ...t, patchProposal: ev.data as CopilotPatchProposal, patchState: "pending" };
                }
                if (ev.event === "token" && ev.data && typeof ev.data === "object") {
                  const txt = (ev.data as { text?: string }).text ?? "";
                  return { ...t, content: t.content + txt };
                }
                if (ev.event === "done" && ev.data && typeof ev.data === "object") {
                  const sg = (ev.data as { setup_guidance?: string | null }).setup_guidance ?? null;
                  return { ...t, setupGuidance: sg };
                }
                return t;
              })
            );
          }
        );
      } catch (e) {
        const msg = e instanceof Error && e.name === "AbortError" ? "[Generation cancelled]" : String(e);
        setTurns((prev) =>
          prev.map((t) => (t.id === assistantId ? { ...t, content: t.content || msg } : t))
        );
      } finally {
        abortRef.current = null;
        setStreaming(false);
      }
    },
    [codegenTarget, graph, offlineOnly, pastedExcerpt, projectId, selectedNodeId, streaming, taskCard]
  );

  useEffect(() => {
    if (pendingTrigger) {
      void sendPrompt(pendingTrigger.prompt, {
        preset: pendingTrigger.preset,
        nodeId: pendingTrigger.nodeId,
        target: pendingTrigger.target,
      });
      onConsumePendingTrigger();
    }
  }, [pendingTrigger, onConsumePendingTrigger, sendPrompt]);

  const handleTestConnection = async () => {
    setConnStatus("Testing LLM endpoint...");
    try {
      const res = await api.copilotTestConnection();
      setConnStatus(res.ok ? `Connected (${res.latency_ms} ms)` : (res.error ?? "Not configured"));
    } catch (e) {
      setConnStatus(e instanceof Error ? e.message : String(e));
    }
  };

  const handleAcceptPatch = async (turn: CopilotTurn) => {
    if (!turn.patchProposal || !turn.patchProposal.valid) return;
    setPatchBusyId(turn.id);
    try {
      const res = await api.copilotApplyPatch({
        project_id: projectId,
        graph,
        task_card: taskCard,
        patch: turn.patchProposal.patch,
        audit_id: turn.auditId ?? null,
      });
      onApplyPatchedGraph(res.graph, `Copilot patch (${turn.patchProposal.rationale})`);
      setTurns((prev) => prev.map((t) => (t.id === turn.id ? { ...t, patchState: "accepted" } : t)));
    } catch (e) {
      setConnStatus(e instanceof Error ? e.message : String(e));
    } finally {
      setPatchBusyId(null);
    }
  };

  const handleClearAudit = async () => {
    try {
      const res = await api.clearCopilotAudit(projectId ?? undefined);
      setConnStatus(`Cleared ${res.deleted} copilot audit entries.`);
      setTurns([]);
    } catch (e) {
      setConnStatus(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0 }}>
      <div style={{ padding: "8px 10px", borderBottom: "1px solid var(--border)", display: "grid", gap: 6 }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5, fontWeight: 600, fontSize: 12 }}>
            <Bot size={14} color="var(--primary)" /> AI Copilot
          </span>
          <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
            <button className="btn" style={{ height: 22, padding: "0 7px", fontSize: 10.5 }} onClick={handleTestConnection} title="Test LLM endpoint connection">
              Test
            </button>
            <button className="btn" style={{ height: 22, padding: "0 7px", fontSize: 10.5 }} onClick={onOpenSecuritySettings} title="Configure OpenAI-compatible endpoint & encrypted key">
              <Settings size={11} /> LLM
            </button>
            <button className="btn btn-ghost" style={{ height: 22, padding: "0 6px", fontSize: 10.5 }} onClick={handleClearAudit} title="Clear Copilot prompt/patch audit history">
              <Trash2 size={11} />
            </button>
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, fontSize: 11, color: "var(--text-mid)", flexWrap: "wrap" }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
            <input type="checkbox" checked={offlineOnly} onChange={(e) => setOfflineOnly(e.target.checked)} />
            Offline deterministic mode
          </label>
          {projectId && (
            <label style={{ display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }} title="Opt out of storing Copilot prompts/patches in local project audit log">
              <input type="checkbox" checked={auditOptOut} onChange={(e) => void onToggleAuditOptOut(e.target.checked)} />
              Opt out audit log
            </label>
          )}
        </div>

        {connStatus && (
          <div style={{ fontSize: 11, color: "var(--cyan)", background: "var(--elevated)", border: "1px solid var(--border)", borderRadius: 6, padding: "4px 7px" }}>
            {connStatus}
          </div>
        )}

        <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
          {PRESET_BUTTONS.map((p) => (
            <button
              key={p.preset}
              className="btn"
              style={{ height: 22, padding: "0 7px", fontSize: 10.5 }}
              disabled={streaming}
              onClick={() => void sendPrompt(p.prompt, { preset: p.preset, target: codegenTarget === "pytorch" ? "keras" : codegenTarget })}
            >
              <Sparkles size={10} /> {p.label}
            </button>
          ))}
        </div>
      </div>

      <div className="panel-scroll" style={{ flex: 1, display: "flex", flexDirection: "column", gap: 10 }}>
        {turns.length === 0 && (
          <div style={{ border: "1px solid var(--border)", borderRadius: 8, padding: 10, background: "var(--elevated)", fontSize: 11.5, color: "var(--text-mid)", display: "grid", gap: 6 }}>
            <div style={{ fontWeight: 600, color: "var(--text-hi)", display: "flex", alignItems: "center", gap: 6 }}>
              <ShieldCheck size={14} color="var(--success)" /> Read-Only Tools &amp; Validation-Gated Patches
            </div>
            <div>
              Ask about node shapes, catalog formulas, target conversion (Keras / Flax), run configs, or next layers. Without an API key, Copilot gracefully runs deterministic tools &amp; RAG docs locally.
            </div>
          </div>
        )}

        {turns.map((turn) => (
          <div
            key={turn.id}
            style={{
              border: "1px solid var(--border)",
              borderRadius: 8,
              padding: "8px 10px",
              background: turn.role === "user" ? "var(--primary-glow)" : "var(--elevated)",
              display: "grid",
              gap: 6,
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 10.5, color: "var(--text-lo)" }}>
              <strong>{turn.role === "user" ? "You" : "Copilot"}</strong>
              {turn.mode && <span className="badge">{turn.mode}</span>}
            </div>

            {turn.toolsUsed && turn.toolsUsed.length > 0 && (
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                {turn.toolsUsed.map((tu, idx) => (
                  <span key={idx} className="badge mono" style={{ fontSize: 10 }}>
                    <Wrench size={9} /> {tu.tool}
                  </span>
                ))}
              </div>
            )}

            <CopilotMarkdown text={turn.content} nodeLookup={nodeLookup} onSelectNode={onSelectNode} />

            {turn.setupGuidance && (
              <div style={{ fontSize: 11, color: "var(--text-mid)", borderTop: "1px solid var(--border-subtle)", paddingTop: 5 }}>
                <FlaskConical size={11} style={{ verticalAlign: "middle", marginRight: 4 }} />
                {turn.setupGuidance}
              </div>
            )}

            {turn.citations && turn.citations.length > 0 && (
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                {turn.citations.map((c) => (
                  <span key={c.source_id} className="badge mono" title={c.excerpt} style={{ fontSize: 10, color: "var(--cyan)" }}>
                    <FileText size={9} /> {c.source_id}
                  </span>
                ))}
              </div>
            )}

            {turn.patchProposal && (
              <div style={{ border: "1px solid var(--border)", borderRadius: 6, padding: 8, background: "var(--bg)", display: "grid", gap: 6 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 11 }}>
                  <strong>JSON Patch Proposal</strong>
                  <span className="badge" style={{ color: turn.patchProposal.valid ? "var(--success)" : "var(--error)" }}>
                    {turn.patchProposal.valid ? "Engine Valid" : "Invalid (Blocked)"}
                  </span>
                </div>
                <div style={{ fontSize: 11, color: "var(--text-mid)" }}>{turn.patchProposal.rationale}</div>
                <pre className="mono" style={{ margin: 0, fontSize: 10, overflowX: "auto", maxHeight: 120, color: "var(--cyan)" }}>
                  {JSON.stringify(turn.patchProposal.patch, null, 2)}
                </pre>
                {turn.patchState === "pending" && (
                  <div style={{ display: "flex", gap: 6 }}>
                    <button
                      className="btn btn-primary"
                      style={{ height: 24, fontSize: 11 }}
                      disabled={!turn.patchProposal.valid || patchBusyId === turn.id}
                      onClick={() => void handleAcceptPatch(turn)}
                    >
                      <Check size={12} /> Accept (Undoable)
                    </button>
                    <button
                      className="btn"
                      style={{ height: 24, fontSize: 11 }}
                      onClick={() => setTurns((prev) => prev.map((t) => (t.id === turn.id ? { ...t, patchState: "rejected" } : t)))}
                    >
                      <X size={12} /> Reject
                    </button>
                  </div>
                )}
                {turn.patchState === "accepted" && <span style={{ fontSize: 11, color: "var(--success)" }}>Patch applied to canvas (Ctrl+Z to undo).</span>}
                {turn.patchState === "rejected" && <span style={{ fontSize: 11, color: "var(--text-lo)" }}>Patch rejected (graph untouched).</span>}
              </div>
            )}
          </div>
        ))}
        <div ref={endRef} />
      </div>

      <div style={{ padding: 8, borderTop: "1px solid var(--border)", display: "grid", gap: 6 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <button
            className="btn btn-ghost"
            style={{ height: 20, padding: "0 4px", fontSize: 10.5 }}
            onClick={() => setShowPasteBox((v) => !v)}
          >
            <AlertTriangle size={11} /> {showPasteBox ? "Hide Excerpt" : "Paste Snippet (Explicit Only)"}
          </button>
          {selectedNodeId && (
            <button
              type="button"
              className="badge mono"
              style={{ fontSize: 10, cursor: onSelectNode ? "pointer" : "default" }}
              onClick={() => onSelectNode?.(selectedNodeId)}
              title={`Jump to anchor block ${selectedNodeId}`}
            >
              Anchor: {selectedNodeId}
            </button>
          )}
        </div>

        {showPasteBox && (
          <textarea
            className="input-field mono"
            rows={2}
            placeholder="Paste explicit error/snippet here (dataset text is never auto-injected)..."
            value={pastedExcerpt}
            onChange={(e) => setPastedExcerpt(e.target.value)}
            style={{ fontSize: 11, resize: "vertical" }}
          />
        )}

        <div style={{ display: "flex", gap: 6 }}>
          <input
            className="input-field"
            placeholder="Ask Copilot (e.g. explain shape, convert to flax)..."
            aria-label="Copilot prompt"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void sendPrompt(prompt);
              }
            }}
          />
          {streaming ? (
            <button className="btn" style={{ height: 32, padding: "0 10px", color: "var(--error)" }} onClick={() => abortRef.current?.abort()} aria-label="Cancel copilot response">
              <Square size={12} /> Cancel
            </button>
          ) : (
            <button className="btn btn-primary" style={{ height: 32, padding: "0 10px" }} onClick={() => void sendPrompt(prompt)} disabled={!prompt.trim()} aria-label="Send copilot message">
              <Send size={13} />
            </button>
          )}
        </div>
      </div>
    </div>
  );
};
