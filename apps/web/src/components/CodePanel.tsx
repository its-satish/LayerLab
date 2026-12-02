import React, { useEffect, useMemo, useRef, useState } from "react";
import type { CodeEmitResponse, CodegenTarget, ValidationLadderReport } from "../lib/api";
import { Check, Copy, FileCode2, GitCompare, ShieldAlert, ShieldCheck } from "lucide-react";

interface CodePanelProps {
  mode: "code" | "diff";
  target: CodegenTarget;
  onChangeTarget: (t: CodegenTarget) => void;
  onValidateTarget?: (t: CodegenTarget) => void;
  emitted: CodeEmitResponse | null;
  diffText: string;
  selectedNodeId: string | null;
  ladderReport: ValidationLadderReport | null;
  loading: boolean;
  onSelectNode: (nodeId: string) => void;
}

export const CodePanel: React.FC<CodePanelProps> = ({
  mode,
  target,
  onChangeTarget,
  onValidateTarget,
  emitted,
  diffText,
  selectedNodeId,
  ladderReport,
  loading,
  onSelectNode,
}) => {
  const [fileTab, setFileTab] = useState<"model.py" | "preprocess.py" | "train.py">("model.py");
  const [copied, setCopied] = useState(false);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const highlightedLineRef = useRef<HTMLDivElement | null>(null);

  const selectedSpan = useMemo(() => {
    if (!selectedNodeId || !emitted) return null;
    return emitted.node_line_spans[selectedNodeId] ?? null;
  }, [selectedNodeId, emitted]);

  const activeSource = useMemo(() => {
    if (!emitted) return "";
    if (fileTab === "preprocess.py") return emitted.preprocess_code;
    if (fileTab === "train.py") return emitted.train_code;
    return emitted.code;
  }, [emitted, fileTab]);

  // Reverse lookup line number -> node_id for click-to-select-node
  const lineToNodeId = useMemo(() => {
    const map = new Map<number, string>();
    if (!emitted || fileTab !== "model.py") return map;
    for (const [nid, span] of Object.entries(emitted.node_line_spans)) {
      if (span.init_line) map.set(span.init_line, nid);
      if (span.forward_line) map.set(span.forward_line, nid);
    }
    return map;
  }, [emitted, fileTab]);

  useEffect(() => {
    if (mode === "code" && fileTab === "model.py" && highlightedLineRef.current) {
      highlightedLineRef.current.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [selectedNodeId, mode, fileTab]);

  const copySource = async () => {
    const text = mode === "diff" ? diffText : activeSource;
    if (!text) return;
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  if (loading && !emitted) {
    return (
      <div className="panel-scroll" style={{ color: "var(--text-lo)", display: "grid", placeItems: "center" }}>
        Emitting deterministic {target} code...
      </div>
    );
  }

  const targetSelectorBar = (
    <div
      style={{
        padding: "5px 10px",
        borderBottom: "1px solid var(--border-subtle)",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 6,
        flexWrap: "wrap",
      }}
    >
      <div className="segmented" style={{ padding: 1 }}>
        {(
          [
            { id: "pytorch", label: "PyTorch (L1-L6)" },
            { id: "keras", label: "Keras (L1-L4)" },
            { id: "flax", label: "Flax (L1-L4)" },
          ] as const
        ).map((t) => (
          <button
            key={t.id}
            className={target === t.id ? "active" : ""}
            style={{ padding: "2px 7px", fontSize: 10.5 }}
            onClick={() => onChangeTarget(t.id)}
          >
            {t.label}
          </button>
        ))}
      </div>
      {onValidateTarget && (
        <button className="btn" style={{ height: 22, padding: "0 7px", fontSize: 10.5 }} onClick={() => onValidateTarget(target)}>
          Validate {target}
        </button>
      )}
    </div>
  );

  if (mode === "diff") {
    const diffLines = diffText ? diffText.split("\n") : [];
    return (
      <div style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0 }}>
        {targetSelectorBar}
        <div
          style={{
            padding: "6px 10px",
            borderBottom: "1px solid var(--border)",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            fontSize: 11,
            color: "var(--text-mid)",
          }}
        >
          <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <GitCompare size={13} color="var(--primary)" /> Diff vs Baseline Emit ({target})
          </span>
          <button className="btn" style={{ height: 22, padding: "0 7px", fontSize: 11 }} onClick={copySource} disabled={!diffText}>
            {copied ? <Check size={11} /> : <Copy size={11} />} {copied ? "Copied" : "Copy"}
          </button>
        </div>
        <div
          className="panel-scroll mono"
          style={{ background: "var(--code-bg)", fontSize: 11, lineHeight: 1.55, padding: 10 }}
        >
          {diffLines.length === 0 ? (
            <div style={{ color: "var(--text-lo)", fontFamily: "var(--font-sans)", fontSize: 12 }}>
              No uncommitted structural or parameter changes in `model.py` since baseline snapshot.
            </div>
          ) : (
            diffLines.map((ln, idx) => {
              const isAdd = ln.startsWith("+") && !ln.startsWith("+++");
              const isDel = ln.startsWith("-") && !ln.startsWith("---");
              const isHunk = ln.startsWith("@@");
              return (
                <div
                  key={idx}
                  style={{
                    whiteSpace: "pre",
                    padding: "0 4px",
                    background: isAdd ? "rgba(61, 220, 151, 0.14)" : isDel ? "rgba(255, 92, 92, 0.14)" : undefined,
                    color: isAdd ? "var(--success)" : isDel ? "var(--error)" : isHunk ? "var(--cyan)" : "var(--text-mid)",
                  }}
                >
                  {ln || " "}
                </div>
              );
            })
          )}
        </div>
      </div>
    );
  }

  const lines = activeSource.split("\n");
  const initHighlight = fileTab === "model.py" ? selectedSpan?.init_line : null;
  const fwdHighlight = fileTab === "model.py" ? selectedSpan?.forward_line : null;
  const ladderPassed = ladderReport?.passed ?? null;

  return (
    <div style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0 }}>
      {targetSelectorBar}
      <div
        style={{
          padding: "6px 10px",
          borderBottom: "1px solid var(--border)",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 6,
          flexWrap: "wrap",
        }}
      >
        <div className="segmented" style={{ padding: 1 }}>
          {(target === "pytorch" ? (["model.py", "preprocess.py", "train.py"] as const) : (["model.py"] as const)).map((ft) => (
            <button
              key={ft}
              className={fileTab === ft ? "active" : ""}
              style={{ padding: "2px 7px", fontSize: 11 }}
              onClick={() => setFileTab(ft)}
            >
              <FileCode2 size={11} /> {ft === "model.py" && target !== "pytorch" ? `model_${target}.py` : ft}
            </button>
          ))}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {ladderPassed !== null && (
            <span className="badge" style={{ color: ladderPassed ? "var(--success)" : "var(--warn)" }}>
              {ladderPassed ? <ShieldCheck size={11} /> : <ShieldAlert size={11} />}
              {ladderReport?.target ?? "pytorch"}: {ladderReport?.highest_passed_tier}
              {ladderReport?.tier_cap ? ` / ${ladderReport.tier_cap}` : ""}
            </span>
          )}
          <button className="btn" style={{ height: 22, padding: "0 7px", fontSize: 11 }} onClick={copySource} aria-label="Copy emitted source code">
            {copied ? <Check size={11} /> : <Copy size={11} />}
          </button>
        </div>
      </div>

      {selectedSpan && fileTab === "model.py" && (
        <div
          style={{
            padding: "5px 10px",
            borderBottom: "1px solid var(--border-subtle)",
            background: "var(--elevated)",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            fontSize: 11,
          }}
        >
          <span className="mono" style={{ color: "var(--primary)", fontWeight: 600 }}>
            self.{selectedSpan.attr_name}
          </span>
          <span className="mono" style={{ color: "var(--text-lo)" }}>
            L{selectedSpan.init_line ?? "?"} init · L{selectedSpan.forward_line ?? "?"} fwd
          </span>
        </div>
      )}

      <div
        ref={scrollContainerRef}
        className="panel-scroll mono"
        style={{ background: "var(--code-bg)", fontSize: 11, lineHeight: 1.55, padding: "8px 0" }}
      >
        {lines.map((ln, idx) => {
          const lineNo = idx + 1;
          const isHighlighted = lineNo === initHighlight || lineNo === fwdHighlight;
          const mappedNode = lineToNodeId.get(lineNo);
          return (
            <div
              key={lineNo}
              ref={lineNo === fwdHighlight ? highlightedLineRef : undefined}
              onClick={() => mappedNode && onSelectNode(mappedNode)}
              style={{
                display: "flex",
                gap: 10,
                padding: "0 10px",
                background: isHighlighted ? "var(--code-highlight)" : undefined,
                borderLeft: isHighlighted ? "3px solid var(--primary)" : "3px solid transparent",
                cursor: mappedNode ? "pointer" : "default",
                whiteSpace: "pre",
              }}
              title={mappedNode ? `Click to select node ${mappedNode}` : undefined}
            >
              <span style={{ color: "var(--text-lo)", minWidth: 26, textAlign: "right", userSelect: "none" }}>
                {lineNo}
              </span>
              <span style={{ color: ln.trimStart().startsWith("#") ? "var(--text-lo)" : "var(--text-hi)" }}>{ln || " "}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
};
