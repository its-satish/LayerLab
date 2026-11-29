import React, { useCallback, useMemo, useRef, useState } from "react";
import type { GraphDocument, GraphEvalResult, LayerDescriptor } from "@layerlab/protocol";
import { formatShape, IncrementalShapeEngine } from "@layerlab/shape-engine";
import { CATEGORY_COLORS, EDGE_FAMILY_COLORS, formatCompactNumber } from "../lib/theme";
import { AlertCircle, CheckCircle2, Lock, Sparkles, Trash2, Copy, LayoutGrid } from "lucide-react";

interface DagCanvas2DProps {
  graph: GraphDocument;
  evalResult: GraphEvalResult | null;
  catalogMap: Map<string, LayerDescriptor>;
  selectedIds: string[];
  onSelect: (ids: string[]) => void;
  onMoveNodes: (moves: Record<string, { x: number; y: number }>, commit: boolean) => void;
  onConnect: (fromNode: string, fromPort: string, toNode: string, toPort: string) => void;
  onDeleteSelected: () => void;
  onDuplicateSelected: () => void;
  onAutoLayout: () => void;
  onOpenInspector: () => void;
}

const NODE_W = 228;
const NODE_H = 104;

export const DagCanvas2D: React.FC<DagCanvas2DProps> = ({
  graph,
  evalResult,
  catalogMap,
  selectedIds,
  onSelect,
  onMoveNodes,
  onConnect,
  onDeleteSelected,
  onDuplicateSelected,
  onAutoLayout,
  onOpenInspector,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [pan, setPan] = useState({ x: 32, y: 40 });
  const [zoom, setZoom] = useState(0.95);
  const [viewportSize, setViewportSize] = useState({ w: 1200, h: 720 });
  const [dragState, setDragState] = useState<
    | { kind: "pan"; startX: number; startY: number; origPan: { x: number; y: number } }
    | { kind: "node"; nodeId: string; startX: number; startY: number; origPositions: Record<string, { x: number; y: number }> }
    | { kind: "connect"; fromNode: string; fromPort: string; sx: number; sy: number; cx: number; cy: number }
    | null
  >(null);
  const [hoverReason, setHoverReason] = useState<string | null>(null);
  const [spaceDown, setSpaceDown] = useState(false);

  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);
  const engine = useMemo(() => new IncrementalShapeEngine(), []);

  // Measure container for AABB viewport culling (FR-M01-12)
  React.useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    setViewportSize({ w: el.clientWidth, h: el.clientHeight });
    const ro = new ResizeObserver(() => {
      setViewportSize({ w: el.clientWidth, h: el.clientHeight });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const nodeMap = useMemo(() => new Map(graph.nodes.map((n) => [n.id, n])), [graph.nodes]);

  // Compute padded world AABB and cull off-screen nodes for 1000-node 30+ fps performance
  const visibleNodes = useMemo(() => {
    const pad = 260;
    const minX = -pan.x / zoom - pad;
    const maxX = (viewportSize.w - pan.x) / zoom + pad;
    const minY = -pan.y / zoom - pad;
    const maxY = (viewportSize.h - pan.y) / zoom + pad;
    return graph.nodes.filter(
      (n) => n.position.x + NODE_W >= minX && n.position.x <= maxX && n.position.y + NODE_H >= minY && n.position.y <= maxY
    );
  }, [graph.nodes, pan, zoom, viewportSize]);

  const visibleNodeSet = useMemo(() => new Set(visibleNodes.map((n) => n.id)), [visibleNodes]);

  const visibleEdges = useMemo(
    () => graph.edges.filter((e) => visibleNodeSet.has(e.from_node) || visibleNodeSet.has(e.to_node)),
    [graph.edges, visibleNodeSet]
  );

  // Live port validity lookup while dragging a connection wire
  const portValidityMap = useMemo(() => {
    if (dragState?.kind !== "connect" || !evalResult) return null;
    const map = new Map<string, { valid: boolean; reason?: string }>();
    for (const n of graph.nodes) {
      const desc = catalogMap.get(n.catalog_id);
      if (!desc) continue;
      for (const port of desc.ports.inputs) {
        const chk = engine.testConnection(graph, evalResult, dragState.fromNode, dragState.fromPort, n.id, port.id);
        map.set(`${n.id}:${port.id}`, chk);
      }
    }
    return map;
  }, [dragState, graph, evalResult, catalogMap, engine]);

  const screenToWorld = (clientX: number, clientY: number) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return { x: 0, y: 0 };
    return {
      x: (clientX - rect.left - pan.x) / zoom,
      y: (clientY - rect.top - pan.y) / zoom,
    };
  };

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.09 : 0.92;
    const nextZoom = Math.min(2.0, Math.max(0.25, zoom * factor));
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return;
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const wx = (mx - pan.x) / zoom;
    const wy = (my - pan.y) / zoom;
    setZoom(nextZoom);
    setPan({ x: mx - wx * nextZoom, y: my - wy * nextZoom });
  };

  const handleMouseDownCanvas = (e: React.MouseEvent) => {
    if (e.button === 1 || spaceDown || (e.button === 0 && e.target === e.currentTarget)) {
      if (!e.shiftKey && e.target === e.currentTarget && !spaceDown && e.button === 0) {
        onSelect([]);
      }
      setDragState({ kind: "pan", startX: e.clientX, startY: e.clientY, origPan: pan });
    }
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!dragState) return;
    if (dragState.kind === "pan") {
      setPan({
        x: dragState.origPan.x + (e.clientX - dragState.startX),
        y: dragState.origPan.y + (e.clientY - dragState.startY),
      });
    } else if (dragState.kind === "node") {
      const dx = (e.clientX - dragState.startX) / zoom;
      const dy = (e.clientY - dragState.startY) / zoom;
      const moves: Record<string, { x: number; y: number }> = {};
      for (const [id, orig] of Object.entries(dragState.origPositions)) {
        moves[id] = { x: Math.round((orig.x + dx) / 12) * 12, y: Math.round((orig.y + dy) / 12) * 12 };
      }
      onMoveNodes(moves, false);
    } else if (dragState.kind === "connect") {
      const w = screenToWorld(e.clientX, e.clientY);
      setDragState({ ...dragState, cx: w.x, cy: w.y });
    }
  };

  const handleMouseUp = () => {
    if (dragState?.kind === "node") {
      const moves: Record<string, { x: number; y: number }> = {};
      for (const id of Object.keys(dragState.origPositions)) {
        const n = nodeMap.get(id);
        if (n) moves[id] = n.position;
      }
      onMoveNodes(moves, true);
    }
    setDragState(null);
    setHoverReason(null);
  };

  const showDetail = zoom >= 0.48;

  return (
    <div
      ref={containerRef}
      className="dag-canvas"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.code === "Space") setSpaceDown(true);
      }}
      onKeyUp={(e) => {
        if (e.code === "Space") setSpaceDown(false);
      }}
      onWheel={handleWheel}
      onMouseDown={handleMouseDownCanvas}
      onMouseMove={handleMouseMove}
      onMouseUp={handleMouseUp}
      style={{ cursor: spaceDown || dragState?.kind === "pan" ? "grabbing" : "default" }}
      aria-label="2D Neural Architecture DAG Canvas"
    >
      {/* Transformed world plane */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
          transformOrigin: "0 0",
          pointerEvents: "none",
        }}
      >
        {/* Frames (FR-M01-08) */}
        {graph.frames.map((frame) => {
          const members = frame.node_ids.map((id) => nodeMap.get(id)).filter(Boolean);
          if (members.length === 0) return null;
          let minX = Infinity,
            minY = Infinity,
            maxX = -Infinity,
            maxY = -Infinity;
          for (const m of members) {
            minX = Math.min(minX, m!.position.x);
            minY = Math.min(minY, m!.position.y);
            maxX = Math.max(maxX, m!.position.x + NODE_W);
            maxY = Math.max(maxY, m!.position.y + NODE_H);
          }
          return (
            <div
              key={frame.id}
              style={{
                position: "absolute",
                left: minX - 18,
                top: minY - 34,
                width: maxX - minX + 36,
                height: maxY - minY + 54,
                borderRadius: 14,
                border: `1px dashed ${frame.color ?? "#7C5CFF"}66`,
                background: `${frame.color ?? "#7C5CFF"}0D`,
              }}
            >
              <div style={{ padding: "6px 12px", fontSize: 11, fontWeight: 600, color: frame.color ?? "var(--text-mid)" }}>
                {frame.title}
              </div>
            </div>
          );
        })}

        {/* SVG Edge Layer */}
        <svg style={{ position: "absolute", overflow: "visible", width: 1, height: 1 }}>
          {visibleEdges.map((edge) => {
            const fromN = nodeMap.get(edge.from_node);
            const toN = nodeMap.get(edge.to_node);
            if (!fromN || !toN) return null;
            const x1 = fromN.position.x + NODE_W;
            const y1 = fromN.position.y + 46;
            const x2 = toN.position.x;
            const y2 = toN.position.y + 46;
            const dx = Math.max(Math.abs(x2 - x1) * 0.45, 50);
            const pathD = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
            const spec = evalResult?.edge_specs[edge.id];
            const fam = spec ? EDGE_FAMILY_COLORS[spec.family] : { color: "#64748B", dashed: false };
            const midX = (x1 + x2) / 2;
            const midY = (y1 + y2) / 2;

            return (
              <g key={edge.id}>
                <path
                  d={pathD}
                  fill="none"
                  stroke={fam.color}
                  strokeWidth={2}
                  strokeOpacity={0.76}
                  strokeDasharray={fam.dashed ? "5 4" : undefined}
                />
                {showDetail && spec && (
                  <g transform={`translate(${midX}, ${midY - 8})`}>
                    <rect x={-46} y={-9} width={92} height={16} rx={4} fill="var(--bg)" fillOpacity={0.86} stroke="var(--border)" strokeWidth={0.8} />
                    <text
                      x={0}
                      y={2}
                      textAnchor="middle"
                      fill="var(--text-mid)"
                      fontSize={9.5}
                      fontFamily="var(--font-mono)"
                    >
                      {formatShape(spec.dims)}
                    </text>
                  </g>
                )}
              </g>
            );
          })}

          {dragState?.kind === "connect" && (
            <path
              d={`M ${dragState.sx} ${dragState.sy} C ${dragState.sx + 60} ${dragState.sy}, ${dragState.cx - 60} ${dragState.cy}, ${dragState.cx} ${dragState.cy}`}
              fill="none"
              stroke="var(--cyan)"
              strokeWidth={2}
              strokeDasharray="5 4"
            />
          )}
        </svg>

        {/* Virtualized Node Cards */}
        {visibleNodes.map((node) => {
          const desc = catalogMap.get(node.catalog_id);
          const nr = evalResult?.nodes[node.id];
          const accent = desc ? CATEGORY_COLORS[desc.category] : "#7C5CFF";
          const isSel = selectedSet.has(node.id);
          const isErr = nr?.status === "error";
          const outSpec = nr ? Object.values(nr.outputs)[0] : undefined;
          const shapeText = outSpec ? formatShape(outSpec.dims) : "—";
          const hasLock = nr && Object.keys(nr.locked_params).length > 0;
          const keyParams = desc?.params
            .filter((p) => p.affects_shape && node.arch_params[p.name] !== undefined)
            .slice(0, 2)
            .map((p) => {
              const v = node.arch_params[p.name];
              return `${p.name.slice(0, 3)}=${Array.isArray(v) ? v.join("×") : String(v)}`;
            });

          return (
            <div
              key={node.id}
              className={`dag-node ${isSel ? "selected" : ""} ${isErr ? "error" : ""}`}
              style={{
                left: node.position.x,
                top: node.position.y,
                pointerEvents: "auto",
              }}
              onMouseDown={(e) => {
                e.stopPropagation();
                if (e.shiftKey) {
                  onSelect(isSel ? selectedIds.filter((x) => x !== node.id) : [...selectedIds, node.id]);
                } else if (!isSel) {
                  onSelect([node.id]);
                }
                const nextSel = e.shiftKey ? selectedIds : isSel ? selectedIds : [node.id];
                const origPositions: Record<string, { x: number; y: number }> = {};
                for (const sid of nextSel) {
                  const sn = nodeMap.get(sid);
                  if (sn) origPositions[sid] = { ...sn.position };
                }
                origPositions[node.id] = { ...node.position };
                setDragState({ kind: "node", nodeId: node.id, startX: e.clientX, startY: e.clientY, origPositions });
              }}
              onDoubleClick={(e) => {
                e.stopPropagation();
                onSelect([node.id]);
                onOpenInspector();
              }}
              role="button"
              aria-label={`${node.label || desc?.name || node.catalog_id}, shape ${shapeText}`}
            >
              <div className="dag-node-accent" style={{ background: accent }} />
              <div style={{ padding: "8px 10px" }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                  <span style={{ fontWeight: 600, fontSize: 12.5, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {node.label || desc?.name || node.catalog_id}
                  </span>
                  <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    {hasLock && <Lock size={11} color="var(--text-lo)" aria-label="Has upstream-locked parameters" />}
                    {isErr ? (
                      <AlertCircle size={13} color="var(--error)" aria-label="Shape error" />
                    ) : (
                      <CheckCircle2 size={13} color="var(--success)" aria-label="Valid shape" />
                    )}
                  </div>
                </div>

                {showDetail && (
                  <div style={{ display: "flex", gap: 4, marginTop: 5, flexWrap: "wrap" }}>
                    <span className="badge mono" style={{ fontSize: 10 }}>{desc?.category ?? "op"}</span>
                    {keyParams?.map((kp) => (
                      <span key={kp} className="badge mono" style={{ fontSize: 10 }}>
                        {kp}
                      </span>
                    ))}
                  </div>
                )}

                <div
                  className="mono"
                  style={{
                    marginTop: 7,
                    fontSize: 11.5,
                    fontWeight: 500,
                    color: isErr ? "var(--error)" : "var(--cyan)",
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                  }}
                >
                  <span>{shapeText}</span>
                  {nr && nr.params_count > 0 && (
                    <span style={{ fontSize: 10, color: "var(--text-lo)" }}>{formatCompactNumber(nr.params_count)}p</span>
                  )}
                </div>
              </div>

              {/* Input Ports (left) */}
              {desc?.ports.inputs.map((port, idx) => {
                const top = 34 + idx * 20;
                const validity = portValidityMap?.get(`${node.id}:${port.id}`);
                const portClass =
                  dragState?.kind === "connect"
                    ? validity?.valid
                      ? "dag-port valid-target"
                      : "dag-port invalid-target"
                    : "dag-port";
                return (
                  <div
                    key={port.id}
                    className={portClass}
                    title={validity && !validity.valid ? validity.reason : `In: ${port.name} (${port.layouts.join("|")})`}
                    style={{ position: "absolute", left: -6, top }}
                    onMouseEnter={() => {
                      if (dragState?.kind === "connect" && validity && !validity.valid) {
                        setHoverReason(validity.reason ?? "Incompatible port");
                      }
                    }}
                    onMouseLeave={() => setHoverReason(null)}
                    onMouseUp={(e) => {
                      if (dragState?.kind === "connect") {
                        e.stopPropagation();
                        if (validity?.valid) {
                          onConnect(dragState.fromNode, dragState.fromPort, node.id, port.id);
                        }
                        setDragState(null);
                        setHoverReason(null);
                      }
                    }}
                  />
                );
              })}

              {/* Output Ports (right) */}
              {desc?.ports.outputs.map((port, idx) => (
                <div
                  key={port.id}
                  className="dag-port"
                  title={`Drag to connect ${port.name}`}
                  style={{ position: "absolute", right: -6, top: 40 + idx * 20, background: accent }}
                  onMouseDown={(e) => {
                    e.stopPropagation();
                    setDragState({
                      kind: "connect",
                      fromNode: node.id,
                      fromPort: port.id,
                      sx: node.position.x + NODE_W,
                      sy: node.position.y + 46 + idx * 20,
                      cx: node.position.x + NODE_W,
                      cy: node.position.y + 46 + idx * 20,
                    });
                  }}
                />
              ))}
            </div>
          );
        })}
      </div>

      {/* Live drag-to-connect incompatibility tooltip */}
      {hoverReason && (
        <div
          style={{
            position: "absolute",
            top: 14,
            left: "50%",
            transform: "translateX(-50%)",
            background: "rgba(255, 92, 92, 0.16)",
            border: "1px solid var(--error)",
            color: "var(--text-hi)",
            padding: "5px 12px",
            borderRadius: 8,
            fontSize: 12,
            backdropFilter: "blur(6px)",
            zIndex: 20,
          }}
        >
          {hoverReason}
        </div>
      )}

      {/* Canvas Quick Floating Toolbar */}
      <div
        style={{
          position: "absolute",
          bottom: 12,
          right: 12,
          display: "flex",
          alignItems: "center",
          gap: 6,
          background: "var(--surface-glass)",
          border: "1px solid var(--border)",
          borderRadius: 8,
          padding: "4px 8px",
          backdropFilter: "blur(8px)",
          boxShadow: "var(--shadow-elevated)",
        }}
      >
        <span className="mono" style={{ fontSize: 11, color: "var(--text-mid)", marginRight: 4 }}>
          {Math.round(zoom * 100)}%
        </span>
        <button className="btn btn-ghost" style={{ height: 24, padding: "0 7px" }} onClick={onAutoLayout} title="Auto-layout DAG">
          <LayoutGrid size={13} /> Layout
        </button>
        {selectedIds.length > 0 && (
          <>
            <button className="btn btn-ghost" style={{ height: 24, padding: "0 7px" }} onClick={onDuplicateSelected} title="Duplicate (Ctrl+D)">
              <Copy size={13} />
            </button>
            <button className="btn btn-ghost" style={{ height: 24, padding: "0 7px", color: "var(--error)" }} onClick={onDeleteSelected} title="Delete (Del)">
              <Trash2 size={13} />
            </button>
          </>
        )}
      </div>

      {graph.nodes.length === 0 && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "grid",
            placeItems: "center",
            pointerEvents: "none",
          }}
        >
          <div style={{ textAlign: "center", maxWidth: 340, padding: 20, background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 12 }}>
            <Sparkles size={22} color="var(--primary)" style={{ marginBottom: 8 }} />
            <div style={{ fontWeight: 600, marginBottom: 4 }}>Empty Architecture Canvas</div>
            <div style={{ fontSize: 12, color: "var(--text-mid)" }}>
              Click a layer in the Catalog panel on the left (or press <span className="mono">/</span>) to add an Input source and begin wiring.
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
