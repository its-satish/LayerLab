import React, { useEffect, useMemo, useRef, useState } from "react";
import type {
  GhostNode,
  GhostSuggestResponse,
  GraphDocument,
  GraphEdge,
  GraphEvalResult,
  LayerDescriptor,
  SuggestionAnchor,
} from "@layerlab/protocol";
import { formatShape, IncrementalShapeEngine } from "@layerlab/shape-engine";
import type { CopilotPreset } from "../lib/api";
import { CATEGORY_COLORS, EDGE_FAMILY_COLORS, formatCompactNumber } from "../lib/theme";
import {
  computeCollapsedFrames,
  edgeEndpoints,
  findClosestEdge,
  NODE_H,
  NODE_W,
} from "./canvasGeometry";
import {
  AlertCircle,
  AlertTriangle,
  Bot,
  Check,
  CheckCircle2,
  Clipboard,
  Copy,
  FolderPlus,
  FoldVertical,
  HelpCircle,
  LayoutGrid,
  Lock,
  Maximize2,
  Minimize2,
  MousePointer2,
  Move,
  Sliders,
  Sparkles,
  Trash2,
  UnfoldVertical,
  Wand2,
  X,
} from "lucide-react";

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
  ghostResponse: GhostSuggestResponse | null;
  ghostLoading?: boolean;
  onRequestGhosts: (anchor: SuggestionAnchor) => void;
  onClearGhosts: () => void;
  onCommitGhost: (ghost: GhostNode) => Promise<{ ok: boolean; error?: string; fixes?: string[] }>;
  onDropCatalogLayer: (catalogId: string, pos: { x: number; y: number }, targetEdgeId: string | null) => void;
  onInsertExistingNodeOnEdge?: (nodeId: string, edgeId: string) => void;
  onDeleteEdge: (edgeId: string) => void;
  onCreateFrame: (nodeIds: string[]) => void;
  onToggleFrameFold: (frameId: string) => void;
  onToggleAllFrames?: () => void;
  onCopySelected: () => void;
  onPaste: () => void;
  canPaste: boolean;
  onToggleFreeze: (nodeId: string) => void;
  onValidateL1: () => void;
  interactionBanner?: { kind: "error" | "info"; message: string; fixes?: string[] } | null;
  onDismissBanner?: () => void;
  propPhase?: "idle" | "forward" | "backward";
  propActiveNodeId?: string | null;
  propNodeHealth?: Record<string, string>;
  onTriggerCopilotPreset?: (preset: CopilotPreset, prompt: string, nodeId?: string | null) => void;
  focusRequest?: { nodeId: string; seq: number } | null;
}

interface PositionedGhost {
  ghost: GhostNode;
  x: number;
  y: number;
  parentX: number;
  parentY: number;
}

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
  ghostResponse,
  ghostLoading,
  onRequestGhosts,
  onClearGhosts,
  onCommitGhost,
  onDropCatalogLayer,
  onInsertExistingNodeOnEdge,
  onDeleteEdge,
  onCreateFrame,
  onToggleFrameFold,
  onToggleAllFrames,
  onCopySelected,
  onPaste,
  canPaste,
  onToggleFreeze,
  onValidateL1,
  interactionBanner,
  onDismissBanner,
  propPhase = "idle",
  propActiveNodeId = null,
  propNodeHealth = {},
  onTriggerCopilotPreset,
  focusRequest = null,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [pan, setPan] = useState({ x: 32, y: 40 });
  const [zoom, setZoom] = useState(0.95);
  const [viewportSize, setViewportSize] = useState({ w: 1200, h: 720 });
  const [canvasTool, setCanvasTool] = useState<"select" | "pan">("select");
  const [dragState, setDragState] = useState<
    | { kind: "pan"; startX: number; startY: number; origPan: { x: number; y: number } }
    | {
        kind: "marquee";
        startWorld: { x: number; y: number };
        curWorld: { x: number; y: number };
        additive: boolean;
      }
    | {
        kind: "node";
        nodeId: string;
        startX: number;
        startY: number;
        origPositions: Record<string, { x: number; y: number }>;
      }
    | { kind: "connect"; fromNode: string; fromPort: string; sx: number; sy: number; cx: number; cy: number }
    | null
  >(null);

  const [hoverReason, setHoverReason] = useState<string | null>(null);
  const [spaceDown, setSpaceDown] = useState(false);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [dropTargetEdgeId, setDropTargetEdgeId] = useState<string | null>(null);
  const [alignGuides, setAlignGuides] = useState<{ x: number | null; y: number | null }>({ x: null, y: null });
  const [legendOpen, setLegendOpen] = useState(false);

  // Ghost Tree interaction states (PRD §8.4, §10.4)
  const [hoveredD1Id, setHoveredD1Id] = useState<string | null>(null);
  const [hoveredD2Id, setHoveredD2Id] = useState<string | null>(null);
  const [expandAllGhosts, setExpandAllGhosts] = useState(false);
  const [previewGhost, setPreviewGhost] = useState<GhostNode | null>(null);
  const [committingGhost, setCommittingGhost] = useState(false);

  // Context menu
  const [ctxMenu, setCtxMenu] = useState<{
    x: number;
    y: number;
    worldX: number;
    worldY: number;
    nodeId?: string;
    edgeId?: string;
    frameId?: string;
  } | null>(null);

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

  React.useEffect(() => {
    setPreviewGhost(null);
    setHoveredD1Id(ghostResponse?.tree[0]?.ghost_id ?? null);
    setHoveredD2Id(null);
  }, [ghostResponse]);

  const nodeMap = useMemo(() => new Map(graph.nodes.map((n) => [n.id, n])), [graph.nodes]);

  // Folded frame calculation preserves shape & codegen equivalence cleanly
  const { collapsedById, hiddenNodeToFrame } = useMemo(() => computeCollapsedFrames(graph), [graph]);

  // Center viewport on target node when triggered from Copilot, Code, or Diagnostics
  useEffect(() => {
    if (!focusRequest) return;
    const frameId = hiddenNodeToFrame.get(focusRequest.nodeId);
    if (frameId) {
      const box = collapsedById.get(frameId);
      if (box) {
        setPan({
          x: viewportSize.w / 2 - (box.x + box.w / 2) * zoom,
          y: viewportSize.h / 2 - (box.y + box.h / 2) * zoom,
        });
        return;
      }
    }
    const target = nodeMap.get(focusRequest.nodeId);
    if (!target) return;
    setPan({
      x: viewportSize.w / 2 - (target.position.x + NODE_W / 2) * zoom,
      y: viewportSize.h / 2 - (target.position.y + NODE_H / 2) * zoom,
    });
  }, [focusRequest, collapsedById, hiddenNodeToFrame, nodeMap, viewportSize.w, viewportSize.h, zoom]);

  // Fast degree map so dragging a free un-wired node near an edge inserts it cleanly
  const nodeHasConnections = useMemo(() => {
    const connected = new Set<string>();
    for (const e of graph.edges) {
      connected.add(e.from_node);
      connected.add(e.to_node);
    }
    return connected;
  }, [graph.edges]);

  // Box lookup mapping both visible regular nodes and collapsed composite frame nodes
  const posLookup = useMemo(() => {
    const map = new Map<string, { x: number; y: number; w: number; h: number }>();
    for (const n of graph.nodes) {
      if (hiddenNodeToFrame.has(n.id)) continue;
      map.set(n.id, { x: n.position.x, y: n.position.y, w: NODE_W, h: NODE_H });
    }
    for (const [fid, meta] of collapsedById.entries()) {
      map.set(fid, { x: meta.x, y: meta.y, w: meta.w, h: meta.h });
    }
    return map;
  }, [graph.nodes, hiddenNodeToFrame, collapsedById]);

  // Compute padded world AABB and cull off-screen nodes for 1000-node 30+ fps performance
  const visibleNodes = useMemo(() => {
    const pad = 260;
    const minX = -pan.x / zoom - pad;
    const maxX = (viewportSize.w - pan.x) / zoom + pad;
    const minY = -pan.y / zoom - pad;
    const maxY = (viewportSize.h - pan.y) / zoom + pad;
    return graph.nodes.filter(
      (n) =>
        !hiddenNodeToFrame.has(n.id) &&
        n.position.x + NODE_W >= minX &&
        n.position.x <= maxX &&
        n.position.y + NODE_H >= minY &&
        n.position.y <= maxY
    );
  }, [graph.nodes, hiddenNodeToFrame, pan, zoom, viewportSize]);

  const visibleNodeSet = useMemo(() => {
    const s = new Set(visibleNodes.map((n) => n.id));
    for (const fid of collapsedById.keys()) s.add(fid);
    return s;
  }, [visibleNodes, collapsedById]);

  // Visual edges map collapsed frame internal nodes to composite card endpoints
  const displayEdges = useMemo(() => {
    const out: Array<{ edge: GraphEdge; fromKey: string; toKey: string }> = [];
    for (const e of graph.edges) {
      const fFrame = hiddenNodeToFrame.get(e.from_node);
      const tFrame = hiddenNodeToFrame.get(e.to_node);
      if (fFrame && tFrame && fFrame === tFrame) continue; // internal edge inside folded block
      const fromKey = fFrame ?? e.from_node;
      const toKey = tFrame ?? e.to_node;
      if (visibleNodeSet.has(fromKey) || visibleNodeSet.has(toKey)) {
        out.push({ edge: e, fromKey, toKey });
      }
    }
    return out;
  }, [graph.edges, hiddenNodeToFrame, visibleNodeSet]);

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

  // Layout Ghost Tree coordinates cleanly downstream of anchor node or arcing above anchor edge
  const ghostNodesLayout = useMemo<PositionedGhost[]>(() => {
    if (!ghostResponse || ghostResponse.tree.length === 0) return [];
    const anchor = ghostResponse.anchor;
    let baseX = 120;
    let baseY = 180;
    if (anchor.kind === "edge" && anchor.edge_id) {
      const ed = graph.edges.find((e) => e.id === anchor.edge_id);
      const fn = ed ? nodeMap.get(ed.from_node) : undefined;
      const tn = ed ? nodeMap.get(ed.to_node) : undefined;
      if (fn && tn) {
        baseX = (fn.position.x + tn.position.x) / 2 - 110;
        baseY = Math.min(fn.position.y, tn.position.y) - 165;
      }
    } else if (anchor.node_id) {
      const an = nodeMap.get(anchor.node_id);
      if (an) {
        baseX = an.position.x + NODE_W;
        baseY = an.position.y;
      }
    }

    const items: PositionedGhost[] = [];
    const d1List = ghostResponse.tree;
    const d1Span = (d1List.length - 1) * 112;
    d1List.forEach((g1, i1) => {
      const x1 = baseX + (anchor.kind === "edge" ? 0 : 72);
      const y1 = baseY - d1Span / 2 + i1 * 112;
      items.push({ ghost: g1, x: x1, y: y1, parentX: baseX, parentY: baseY + 46 });

      const showD2 = expandAllGhosts || hoveredD1Id === g1.ghost_id || d1List.length === 1;
      if (showD2 && g1.children.length > 0) {
        const d2Span = (g1.children.length - 1) * 96;
        g1.children.forEach((g2, i2) => {
          const x2 = x1 + 242;
          const y2 = y1 - d2Span / 2 + i2 * 96;
          items.push({ ghost: g2, x: x2, y: y2, parentX: x1 + 214, parentY: y1 + 38 });

          const showD3 = expandAllGhosts || hoveredD2Id === g2.ghost_id;
          if (showD3 && g2.children.length > 0) {
            const d3Span = (g2.children.length - 1) * 90;
            g2.children.forEach((g3, i3) => {
              const x3 = x2 + 242;
              const y3 = y2 - d3Span / 2 + i3 * 90;
              items.push({ ghost: g3, x: x3, y: y3, parentX: x2 + 214, parentY: y2 + 38 });
            });
          }
        });
      }
    });
    return items;
  }, [ghostResponse, graph.edges, nodeMap, expandAllGhosts, hoveredD1Id, hoveredD2Id]);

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
    setCtxMenu(null);
    if (e.target === e.currentTarget && e.button === 0) {
      setSelectedEdgeId(null);
    }
    const shouldPan = e.button === 1 || spaceDown || canvasTool === "pan";
    if (shouldPan) {
      setDragState({ kind: "pan", startX: e.clientX, startY: e.clientY, origPan: pan });
      return;
    }
    if (e.button === 0 && e.target === e.currentTarget) {
      if (!e.shiftKey) onSelect([]);
      const w = screenToWorld(e.clientX, e.clientY);
      setDragState({ kind: "marquee", startWorld: w, curWorld: w, additive: e.shiftKey });
    }
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (!dragState) return;
    if (dragState.kind === "pan") {
      setPan({
        x: dragState.origPan.x + (e.clientX - dragState.startX),
        y: dragState.origPan.y + (e.clientY - dragState.startY),
      });
    } else if (dragState.kind === "marquee") {
      const w = screenToWorld(e.clientX, e.clientY);
      setDragState({ ...dragState, curWorld: w });
    } else if (dragState.kind === "node") {
      const dx = (e.clientX - dragState.startX) / zoom;
      const dy = (e.clientY - dragState.startY) / zoom;
      const primaryOrig = dragState.origPositions[dragState.nodeId];
      let targetX = primaryOrig ? Math.round((primaryOrig.x + dx) / 12) * 12 : 0;
      let targetY = primaryOrig ? Math.round((primaryOrig.y + dy) / 12) * 12 : 0;

      // Alignment guides against other visible nodes (FR-M01-09)
      let guideX: number | null = null;
      let guideY: number | null = null;
      if (primaryOrig) {
        const dragKeys = new Set(Object.keys(dragState.origPositions));
        for (const other of visibleNodes) {
          if (dragKeys.has(other.id)) continue;
          if (Math.abs(targetX - other.position.x) <= 8) {
            targetX = other.position.x;
            guideX = other.position.x;
          }
          if (Math.abs(targetY - other.position.y) <= 8) {
            targetY = other.position.y;
            guideY = other.position.y;
          }
        }
      }
      setAlignGuides({ x: guideX, y: guideY });

      const snapDx = primaryOrig ? targetX - primaryOrig.x : dx;
      const snapDy = primaryOrig ? targetY - primaryOrig.y : dy;
      const moves: Record<string, { x: number; y: number }> = {};
      for (const [id, orig] of Object.entries(dragState.origPositions)) {
        moves[id] = { x: Math.round((orig.x + snapDx) / 12) * 12, y: Math.round((orig.y + snapDy) / 12) * 12 };
      }

      // Highlight edge when dragging a standalone single node over an existing edge
      if (Object.keys(dragState.origPositions).length === 1 && !nodeHasConnections.has(dragState.nodeId) && onInsertExistingNodeOnEdge) {
        const centerPt = { x: targetX + NODE_W / 2, y: targetY + NODE_H / 2 };
        const near = findClosestEdge(
          centerPt,
          displayEdges.map((d) => d.edge),
          posLookup,
          34
        );
        setDropTargetEdgeId(near?.id ?? null);
      }
      onMoveNodes(moves, false);
    } else if (dragState.kind === "connect") {
      const w = screenToWorld(e.clientX, e.clientY);
      setDragState({ ...dragState, cx: w.x, cy: w.y });
    }
  };

  const handleMouseUp = () => {
    if (dragState?.kind === "marquee") {
      const minX = Math.min(dragState.startWorld.x, dragState.curWorld.x);
      const maxX = Math.max(dragState.startWorld.x, dragState.curWorld.x);
      const minY = Math.min(dragState.startWorld.y, dragState.curWorld.y);
      const maxY = Math.max(dragState.startWorld.y, dragState.curWorld.y);
      if (maxX - minX > 6 || maxY - minY > 6) {
        const hit = visibleNodes
          .filter(
            (n) =>
              n.position.x + NODE_W >= minX &&
              n.position.x <= maxX &&
              n.position.y + NODE_H >= minY &&
              n.position.y <= maxY
          )
          .map((n) => n.id);
        onSelect(dragState.additive ? Array.from(new Set([...selectedIds, ...hit])) : hit);
      }
    } else if (dragState?.kind === "node") {
      if (dropTargetEdgeId && onInsertExistingNodeOnEdge) {
        const edgeId = dropTargetEdgeId;
        setDropTargetEdgeId(null);
        setAlignGuides({ x: null, y: null });
        setDragState(null);
        onInsertExistingNodeOnEdge(dragState.nodeId, edgeId);
        return;
      }
      const moves: Record<string, { x: number; y: number }> = {};
      for (const id of Object.keys(dragState.origPositions)) {
        const n = nodeMap.get(id);
        if (n) moves[id] = n.position;
      }
      onMoveNodes(moves, true);
    } else if (dragState?.kind === "connect") {
      if (hoverReason) {
        // Explicit client-side drop rejection for invalid connections (T2)
        window.setTimeout(() => setHoverReason(null), 1800);
      }
      setDragState(null);
      return;
    }
    setAlignGuides({ x: null, y: null });
    setDropTargetEdgeId(null);
    setDragState(null);
    setHoverReason(null);
  };

  // Drag catalog item over canvas / edge (FR-M01-06)
  const handleDragOver = (e: React.DragEvent) => {
    if (!e.dataTransfer.types.includes("application/layerlab-layer") && !e.dataTransfer.types.includes("text/plain")) {
      return;
    }
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    const world = screenToWorld(e.clientX, e.clientY);
    const closest = findClosestEdge(
      world,
      displayEdges.map((d) => d.edge),
      posLookup,
      28
    );
    setDropTargetEdgeId(closest?.id ?? null);
  };

  const handleDrop = (e: React.DragEvent) => {
    const cid = e.dataTransfer.getData("application/layerlab-layer") || e.dataTransfer.getData("text/plain");
    const targetEdge = dropTargetEdgeId;
    setDropTargetEdgeId(null);
    if (!cid || !catalogMap.has(cid)) return;
    e.preventDefault();
    const world = screenToWorld(e.clientX, e.clientY);
    onDropCatalogLayer(cid, { x: Math.round((world.x - NODE_W / 2) / 12) * 12, y: Math.round((world.y - NODE_H / 2) / 12) * 12 }, targetEdge);
  };

  const showDetail = zoom >= 0.48;
  const ultraLightLod = zoom < 0.36;

  return (
    <div
      ref={containerRef}
      className="dag-canvas"
      tabIndex={0}
      onKeyDown={(e) => {
        if (e.code === "Space") setSpaceDown(true);
        if (e.key === "Escape") {
          setCtxMenu(null);
          setPreviewGhost(null);
          onClearGhosts();
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "c") {
          onCopySelected();
        }
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "v") {
          onPaste();
        }
      }}
      onKeyUp={(e) => {
        if (e.code === "Space") setSpaceDown(false);
      }}
      onWheel={handleWheel}
      onMouseDown={handleMouseDownCanvas}
      onMouseMove={handleMouseMove}
      onMouseUp={handleMouseUp}
      onDragOver={handleDragOver}
      onDragLeave={() => setDropTargetEdgeId(null)}
      onDrop={handleDrop}
      onContextMenu={(e) => {
        e.preventDefault();
        const rect = containerRef.current?.getBoundingClientRect();
        if (!rect) return;
        const w = screenToWorld(e.clientX, e.clientY);
        const nearEdge = findClosestEdge(
          w,
          displayEdges.map((d) => d.edge),
          posLookup,
          18
        );
        setCtxMenu({
          x: e.clientX - rect.left,
          y: e.clientY - rect.top,
          worldX: w.x,
          worldY: w.y,
          edgeId: nearEdge?.id,
        });
      }}
      style={{
        cursor: spaceDown || dragState?.kind === "pan" || canvasTool === "pan" ? "grab" : dragState?.kind === "marquee" ? "crosshair" : "default",
      }}
      aria-label="2D Neural Architecture DAG Canvas"
    >
      {/* Transformed world plane */}
      <div
        style={{
          position: "absolute",
          inset: 0,
          transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
          transformOrigin: "0 0",
          willChange: "transform",
          pointerEvents: "none",
        }}
      >
        {/* Non-collapsed Frames (FR-M01-08) */}
        {!ultraLightLod &&
          graph.frames.map((frame) => {
            if (frame.collapsed) return null;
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
                <div
                  style={{
                    padding: "5px 10px",
                    fontSize: 11,
                    fontWeight: 600,
                    color: frame.color ?? "var(--text-mid)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    pointerEvents: "auto",
                  }}
                >
                  <span>{frame.title} ({members.length})</span>
                  <button
                    className="btn-ghost"
                    style={{ border: "none", padding: "2px 5px", borderRadius: 4, fontSize: 10, display: "inline-flex", alignItems: "center", gap: 3 }}
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleFrameFold(frame.id);
                    }}
                    title="Fold block into composite node (Alt+Click)"
                  >
                    <Minimize2 size={11} /> Fold
                  </button>
                </div>
              </div>
            );
          })}

        {/* Alignment Guides while dragging */}
        {alignGuides.x !== null && (
          <div
            style={{
              position: "absolute",
              left: alignGuides.x,
              top: -4000,
              width: 1,
              height: 8000,
              borderLeft: "1px dashed var(--cyan)",
              opacity: 0.75,
            }}
          />
        )}
        {alignGuides.y !== null && (
          <div
            style={{
              position: "absolute",
              top: alignGuides.y,
              left: -4000,
              height: 1,
              width: 8000,
              borderTop: "1px dashed var(--cyan)",
              opacity: 0.75,
            }}
          />
        )}

        {/* SVG Edge Layer */}
        <svg style={{ position: "absolute", overflow: "visible", width: 1, height: 1 }}>
          {displayEdges.map(({ edge, fromKey, toKey }) => {
            const fromBox = posLookup.get(fromKey);
            const toBox = posLookup.get(toKey);
            if (!fromBox || !toBox) return null;
            const x1 = fromBox.x + fromBox.w;
            const y1 = fromBox.y + 46;
            const x2 = toBox.x;
            const y2 = toBox.y + 46;
            const dx = Math.max(Math.abs(x2 - x1) * 0.45, 50);
            const pathD = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
            const spec = evalResult?.edge_specs[edge.id];
            const fam = spec ? EDGE_FAMILY_COLORS[spec.family] : { color: "#64748B", dashed: false };
            const isSelectedEdge = selectedEdgeId === edge.id;
            const isDropTarget = dropTargetEdgeId === edge.id;
            const isPropEdge =
              propPhase !== "idle" &&
              Boolean(propActiveNodeId) &&
              (propPhase === "forward" ? edge.from_node === propActiveNodeId : edge.to_node === propActiveNodeId);
            const propColor = propPhase === "backward" ? "#A78BFA" : "#22D3EE";
            const midX = (x1 + x2) / 2;
            const midY = (y1 + y2) / 2;

            return (
              <g key={edge.id} style={{ pointerEvents: "stroke" }}>
                {(isSelectedEdge || isDropTarget || isPropEdge) && (
                  <path
                    d={pathD}
                    fill="none"
                    stroke={isPropEdge ? propColor : isDropTarget ? "var(--cyan)" : "var(--primary)"}
                    strokeWidth={isPropEdge ? 7 : 6}
                    strokeOpacity={isPropEdge ? 0.55 : 0.38}
                  />
                )}
                <path
                  d={pathD}
                  fill="none"
                  stroke={isPropEdge ? propColor : isDropTarget ? "var(--cyan)" : fam.color}
                  strokeWidth={isDropTarget || isPropEdge ? 3 : 2}
                  strokeOpacity={isSelectedEdge || isDropTarget || isPropEdge ? 0.98 : 0.76}
                  strokeDasharray={fam.dashed ? "5 4" : undefined}
                />
                {/* Invisible wider hit path for clicking or context-menu on wire */}
                <path
                  d={pathD}
                  fill="none"
                  stroke="transparent"
                  strokeWidth={14}
                  style={{ cursor: "pointer" }}
                  onClick={(e) => {
                    e.stopPropagation();
                    setSelectedEdgeId(edge.id);
                    onRequestGhosts({ kind: "edge", edge_id: edge.id });
                  }}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    const rect = containerRef.current?.getBoundingClientRect();
                    if (!rect) return;
                    const w = screenToWorld(e.clientX, e.clientY);
                    setSelectedEdgeId(edge.id);
                    setCtxMenu({
                      x: e.clientX - rect.left,
                      y: e.clientY - rect.top,
                      worldX: w.x,
                      worldY: w.y,
                      edgeId: edge.id,
                    });
                  }}
                />
                {isDropTarget && (
                  <g transform={`translate(${midX}, ${midY - 24})`}>
                    <rect x={-56} y={-10} width={112} height={18} rx={5} fill="var(--primary)" />
                    <text x={0} y={2} textAnchor="middle" fill="#fff" fontSize={10} fontWeight={600}>
                      Drop to insert in edge
                    </text>
                  </g>
                )}
                {showDetail && spec && (
                  <g transform={`translate(${midX}, ${midY - 8})`} style={{ pointerEvents: "none" }}>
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

          {/* Ghost Tree dashed connecting wires (§8.4) */}
          {ghostNodesLayout.map((item) => {
            const pathD = `M ${item.parentX} ${item.parentY} C ${item.parentX + 36} ${item.parentY}, ${item.x - 36} ${item.y + 38}, ${item.x} ${item.y + 38}`;
            return (
              <path
                key={`ge_${item.ghost.ghost_id}`}
                d={pathD}
                fill="none"
                stroke="#7C5CFF"
                strokeOpacity={0.48}
                strokeWidth={1.6}
                strokeDasharray="5 4"
              />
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

        {/* Collapsed Composite Frame Nodes (FR-M01-08) */}
        {Array.from(collapsedById.values()).map((meta) => {
          const totalParams = meta.frame.node_ids.reduce(
            (sum, id) => sum + (evalResult?.nodes[id]?.params_count ?? 0),
            0
          );
          const firstRes = evalResult?.nodes[meta.frame.node_ids[0]];
          const lastRes = evalResult?.nodes[meta.frame.node_ids[meta.frame.node_ids.length - 1]];
          const inSpec = firstRes ? Object.values(firstRes.inputs)[0] : undefined;
          const outSpec = lastRes ? Object.values(lastRes.outputs)[0] : undefined;
          return (
            <div
              key={meta.frame.id}
              className="dag-node"
              style={{
                left: meta.x,
                top: meta.y,
                width: meta.w,
                pointerEvents: "auto",
                borderStyle: "dashed",
                borderColor: meta.frame.color ?? "var(--primary)",
              }}
              onClick={(e) => {
                if (e.altKey) {
                  e.stopPropagation();
                  onToggleFrameFold(meta.frame.id);
                }
              }}
            >
              <div className="dag-node-accent" style={{ background: meta.frame.color ?? "var(--primary)" }} />
              <div style={{ padding: "8px 10px" }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                  <span style={{ fontWeight: 600, fontSize: 12.5 }}>{meta.frame.title}</span>
                  <button
                    className="btn"
                    style={{ height: 22, padding: "0 6px", fontSize: 10.5 }}
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleFrameFold(meta.frame.id);
                    }}
                    title="Expand composite block"
                  >
                    <Maximize2 size={11} /> Expand
                  </button>
                </div>
                <div style={{ display: "flex", gap: 4, marginTop: 6 }}>
                  <span className="badge mono" style={{ fontSize: 10 }}>{meta.frame.node_ids.length} folded</span>
                  <span className="badge mono" style={{ fontSize: 10 }}>{formatCompactNumber(totalParams)}p</span>
                </div>
                <div className="mono" style={{ marginTop: 7, fontSize: 11, color: "var(--cyan)" }}>
                  {inSpec ? formatShape(inSpec.dims) : "?"} → {outSpec ? formatShape(outSpec.dims) : "?"}
                </div>
              </div>
            </div>
          );
        })}

        {/* Virtualized Node Cards (with LOD mode for 1000+ node 30+ fps zoom out) */}
        {visibleNodes.map((node) => {
          const desc = catalogMap.get(node.catalog_id);
          const nr = evalResult?.nodes[node.id];
          const accent = desc ? CATEGORY_COLORS[desc.category] : "#7C5CFF";
          const isSel = selectedSet.has(node.id);
          const isErr = nr?.status === "error";

          if (ultraLightLod) {
            return (
              <div
                key={node.id}
                style={{
                  position: "absolute",
                  left: node.position.x,
                  top: node.position.y,
                  width: NODE_W,
                  height: NODE_H,
                  borderRadius: 8,
                  background: isSel ? "var(--primary-glow)" : "var(--elevated)",
                  border: `2px solid ${isErr ? "var(--error)" : isSel ? "var(--primary)" : accent}`,
                  padding: "12px 10px",
                  pointerEvents: "auto",
                  fontSize: 14,
                  fontWeight: 600,
                  overflow: "hidden",
                  whiteSpace: "nowrap",
                  textOverflow: "ellipsis",
                }}
                onMouseDown={(e) => {
                  e.stopPropagation();
                  onSelect([node.id]);
                }}
              >
                {node.label || desc?.name || node.catalog_id}
              </div>
            );
          }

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

          const isPropActive = propPhase !== "idle" && propActiveNodeId === node.id;
          const nodeHealth = propNodeHealth[node.id];
          const propShadow = isPropActive
            ? propPhase === "backward"
              ? "0 0 0 3px rgba(167,139,250,0.8), 0 0 22px rgba(124,92,255,0.65)"
              : "0 0 0 3px rgba(34,211,238,0.85), 0 0 22px rgba(34,211,238,0.6)"
            : nodeHealth && nodeHealth !== "healthy" && nodeHealth !== "frozen"
              ? "0 0 0 2px rgba(255,197,61,0.7)"
              : undefined;

          return (
            <div
              key={node.id}
              className={`dag-node ${isSel ? "selected" : ""} ${isErr ? "error" : ""}`}
              style={{
                left: node.position.x,
                top: node.position.y,
                pointerEvents: "auto",
                boxShadow: propShadow,
              }}
              onMouseDown={(e) => {
                e.stopPropagation();
                setCtxMenu(null);
                setSelectedEdgeId(null);
                if (e.altKey) {
                  const frame = graph.frames.find((f) => f.node_ids.includes(node.id));
                  if (frame) {
                    onToggleFrameFold(frame.id);
                    return;
                  }
                }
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
              onContextMenu={(e) => {
                e.preventDefault();
                e.stopPropagation();
                const rect = containerRef.current?.getBoundingClientRect();
                if (!rect) return;
                const w = screenToWorld(e.clientX, e.clientY);
                if (!isSel) onSelect([node.id]);
                setCtxMenu({
                  x: e.clientX - rect.left,
                  y: e.clientY - rect.top,
                  worldX: w.x,
                  worldY: w.y,
                  nodeId: node.id,
                });
              }}
              role="button"
              aria-label={`${node.label || desc?.name || node.catalog_id}, shape ${shapeText}`}
            >
              {/* Hover Quick Actions (§8.1) */}
              <div className="dag-node-actions" onMouseDown={(e) => e.stopPropagation()}>
                <button
                  className="btn-ghost"
                  style={{ border: "none", padding: 3, borderRadius: 4, display: "inline-flex" }}
                  onClick={() => onRequestGhosts({ kind: "node", node_id: node.id })}
                  title="Suggest depth-3 next layers (Ghost Tree)"
                >
                  <Sparkles size={12} color="var(--primary)" />
                </button>
                <button
                  className="btn-ghost"
                  style={{ border: "none", padding: 3, borderRadius: 4, display: "inline-flex" }}
                  onClick={() => {
                    onSelect([node.id]);
                    onOpenInspector();
                  }}
                  title="Inspect layer & docs"
                >
                  <Sliders size={12} />
                </button>
                <button
                  className="btn-ghost"
                  style={{ border: "none", padding: 3, borderRadius: 4, display: "inline-flex" }}
                  onClick={() => {
                    onSelect([node.id]);
                    onDuplicateSelected();
                  }}
                  title="Duplicate node"
                >
                  <Copy size={12} />
                </button>
                <button
                  className="btn-ghost"
                  style={{ border: "none", padding: 3, borderRadius: 4, display: "inline-flex", color: "var(--error)" }}
                  onClick={() => {
                    onSelect([node.id]);
                    onDeleteSelected();
                  }}
                  title="Delete node"
                >
                  <Trash2 size={12} />
                </button>
              </div>

              <div className="dag-node-accent" style={{ background: accent }} />
              <div style={{ padding: "8px 10px" }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                  <span style={{ fontWeight: 600, fontSize: 12.5, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {node.label || desc?.name || node.catalog_id}
                  </span>
                  <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    {node.frozen && (
                      <span className="badge mono" style={{ fontSize: 9, padding: "0 4px", color: "var(--cyan)" }} title="Frozen weights">
                        FRZ
                      </span>
                    )}
                    {hasLock && <Lock size={11} color="var(--text-lo)" aria-label="Has upstream-locked parameters" />}
                    {isErr ? (
                      <button
                        type="button"
                        style={{ border: "none", background: "transparent", padding: 0, display: "inline-flex" }}
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelect([node.id]);
                          onOpenInspector();
                        }}
                        title={nr?.issues[0]?.message ?? "Shape error — click for explanation"}
                      >
                        <AlertCircle size={13} color="var(--error)" aria-label="Shape error" />
                      </button>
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
                    onMouseLeave={() => {
                      if (dragState?.kind === "connect") setHoverReason(null);
                    }}
                    onMouseUp={(e) => {
                      if (dragState?.kind === "connect") {
                        e.stopPropagation();
                        if (validity?.valid) {
                          onConnect(dragState.fromNode, dragState.fromPort, node.id, port.id);
                          setHoverReason(null);
                        } else {
                          setHoverReason(validity?.reason ?? "Incompatible port connection rejected");
                        }
                        setDragState(null);
                      }
                    }}
                  />
                );
              })}

              {/* Output Ports (right) — drag to connect OR click to suggest Ghosts from port */}
              {desc?.ports.outputs.map((port, idx) => (
                <div
                  key={port.id}
                  className="dag-port"
                  title={`Drag to connect ${port.name} (or click for port Ghosts)`}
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

        {/* Depth-3 Ghost Tree Overlay (§8.4) */}
        {ghostNodesLayout.map(({ ghost, x, y }) => {
          const isPreview = previewGhost?.ghost_id === ghost.ghost_id;
          return (
            <div
              key={ghost.ghost_id}
              className={`dag-ghost-node ${isPreview ? "active" : ""}`}
              style={{ left: x, top: y }}
              onMouseEnter={() => {
                if (ghost.depth === 1) {
                  setHoveredD1Id(ghost.ghost_id);
                  setHoveredD2Id(ghost.children[0]?.ghost_id ?? null);
                } else if (ghost.depth === 2) {
                  setHoveredD2Id(ghost.ghost_id);
                }
              }}
              onMouseDown={(e) => e.stopPropagation()}
              onClick={(e) => {
                e.stopPropagation();
                setPreviewGhost(ghost);
              }}
              role="button"
              aria-label={`Ghost suggestion ${ghost.name}, depth ${ghost.depth}, shape ${ghost.resulting_shape}`}
            >
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
                <span style={{ fontWeight: 600, fontSize: 12, color: "var(--text-hi)" }}>{ghost.name}</span>
                <span className="badge mono" style={{ fontSize: 9.5, color: "#7C5CFF", borderColor: "rgba(124,92,255,0.4)" }}>
                  D{ghost.depth} · {ghost.score.toFixed(1)}
                </span>
              </div>
              <div className="mono" style={{ display: "flex", justifyContent: "space-between", marginTop: 5, fontSize: 11 }}>
                <span style={{ color: "var(--cyan)" }}>{ghost.resulting_shape}</span>
                <span style={{ color: "var(--text-mid)" }}>+{formatCompactNumber(ghost.cumulative_param_delta)}p</span>
              </div>
              {(ghost.over_budget || ghost.warnings.length > 0) && (
                <div style={{ marginTop: 4, display: "flex", gap: 4, flexWrap: "wrap" }}>
                  {ghost.over_budget && (
                    <span className="badge" style={{ fontSize: 9.5, color: "var(--error)", borderColor: "var(--error)" }}>
                      Over budget
                    </span>
                  )}
                  {ghost.warnings[0] && (
                    <span className="badge" style={{ fontSize: 9.5, color: "var(--warn)", borderColor: "var(--warn)" }}>
                      <AlertTriangle size={9} /> {ghost.warnings[0].pattern.replaceAll("_", " ")}
                    </span>
                  )}
                </div>
              )}
            </div>
          );
        })}

        {/* Marquee Selection Box (FR-M01-07) */}
        {dragState?.kind === "marquee" && (
          <div
            className="dag-marquee"
            style={{
              left: Math.min(dragState.startWorld.x, dragState.curWorld.x),
              top: Math.min(dragState.startWorld.y, dragState.curWorld.y),
              width: Math.abs(dragState.curWorld.x - dragState.startWorld.x),
              height: Math.abs(dragState.curWorld.y - dragState.startWorld.y),
            }}
          />
        )}
      </div>

      {/* Live drag-to-connect / interaction rejection tooltip (T2) */}
      {(hoverReason || interactionBanner) && (
        <div
          style={{
            position: "absolute",
            top: 12,
            left: "50%",
            transform: "translateX(-50%)",
            background: interactionBanner?.kind === "info" ? "var(--surface-glass)" : "rgba(255, 92, 92, 0.18)",
            border: `1px solid ${interactionBanner?.kind === "info" ? "var(--primary)" : "var(--error)"}`,
            color: "var(--text-hi)",
            padding: "6px 12px",
            borderRadius: 8,
            fontSize: 12,
            backdropFilter: "blur(8px)",
            zIndex: 25,
            display: "flex",
            alignItems: "center",
            gap: 10,
            maxWidth: "min(540px, 90%)",
          }}
        >
          <span>{hoverReason ?? interactionBanner?.message}</span>
          {interactionBanner?.fixes && interactionBanner.fixes.length > 0 && (
            <span className="mono" style={{ fontSize: 10.5, color: "var(--text-mid)" }}>
              Fix: {interactionBanner.fixes[0]}
            </span>
          )}
          {onDismissBanner && interactionBanner && (
            <button
              className="btn-ghost"
              style={{ border: "none", padding: 2, background: "transparent", display: "inline-flex" }}
              onClick={onDismissBanner}
              aria-label="Dismiss alert"
            >
              <X size={13} />
            </button>
          )}
        </div>
      )}

      {/* Ghost Tree Active HUD + Commit Diff Bar (§10.4) */}
      {(ghostLoading || (ghostResponse && ghostResponse.tree.length > 0)) && (
        <div
          style={{
            position: "absolute",
            top: 12,
            left: 12,
            display: "grid",
            gap: 8,
            background: "var(--surface-glass)",
            border: "1px solid rgba(124,92,255,0.45)",
            borderRadius: 10,
            padding: "8px 10px",
            backdropFilter: "blur(8px)",
            boxShadow: "var(--shadow-elevated)",
            zIndex: 22,
            maxWidth: 340,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
            <span style={{ fontSize: 11.5, fontWeight: 600, display: "flex", alignItems: "center", gap: 5 }}>
              <Sparkles size={13} color="#7C5CFF" />
              {ghostLoading
                ? "Running M05 beam search..."
                : `Ghost Tree (${ghostResponse?.profile_id} · ${ghostResponse?.elapsed_ms.toFixed(1)} ms)`}
            </span>
            <div style={{ display: "flex", gap: 4 }}>
              <button
                className={`btn ${expandAllGhosts ? "btn-primary" : ""}`}
                style={{ height: 22, padding: "0 6px", fontSize: 10.5 }}
                onClick={() => setExpandAllGhosts((v) => !v)}
              >
                {expandAllGhosts ? "Hover Deepen" : "Expand D1-D3"}
              </button>
              <button
                className="btn btn-ghost"
                style={{ height: 22, padding: "0 5px" }}
                onClick={() => {
                  setPreviewGhost(null);
                  onClearGhosts();
                }}
                aria-label="Close Ghost Tree"
              >
                <X size={12} />
              </button>
            </div>
          </div>

          {previewGhost && (
            <div style={{ borderTop: "1px solid var(--border)", paddingTop: 7, display: "grid", gap: 6, fontSize: 11.5 }}>
              <div style={{ fontWeight: 600, color: "var(--primary)" }}>
                Commit Chain ({previewGhost.chain.length} layer{previewGhost.chain.length > 1 ? "s" : ""}):
              </div>
              <div className="mono" style={{ fontSize: 11, color: "var(--text-hi)", background: "var(--bg)", padding: "5px 7px", borderRadius: 6, border: "1px solid var(--border)" }}>
                {previewGhost.chain.map((s) => s.name).join(" → ")}
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", color: "var(--text-mid)", fontSize: 11 }}>
                <span>Out: <span className="mono">{previewGhost.resulting_shape}</span></span>
                <span>+{formatCompactNumber(previewGhost.cumulative_param_delta)} params</span>
              </div>
              {previewGhost.budget_reasons.length > 0 && (
                <div style={{ fontSize: 11, color: "var(--error)" }}>{previewGhost.budget_reasons.join(" · ")}</div>
              )}
              {previewGhost.hints[0] && (
                <div style={{ fontSize: 11, color: "var(--warn)" }}>{previewGhost.hints[0]}</div>
              )}
              <div style={{ display: "flex", justifyContent: "flex-end", gap: 6 }}>
                <button className="btn" style={{ height: 24, fontSize: 11 }} onClick={() => setPreviewGhost(null)}>
                  Cancel
                </button>
                <button
                  className="btn btn-primary"
                  style={{ height: 24, fontSize: 11 }}
                  disabled={committingGhost}
                  onClick={async () => {
                    setCommittingGhost(true);
                    try {
                      const res = await onCommitGhost(previewGhost);
                      if (res.ok) {
                        setPreviewGhost(null);
                      }
                    } finally {
                      setCommittingGhost(false);
                    }
                  }}
                >
                  <Check size={12} /> {committingGhost ? "Validating..." : "Confirm & Commit"}
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Edge Family Legend (§8.3) */}
      {legendOpen && (
        <div
          style={{
            position: "absolute",
            bottom: 48,
            right: 12,
            background: "var(--surface-glass)",
            border: "1px solid var(--border)",
            borderRadius: 10,
            padding: "8px 10px",
            backdropFilter: "blur(8px)",
            boxShadow: "var(--shadow-elevated)",
            zIndex: 22,
            display: "grid",
            gap: 5,
            fontSize: 11,
          }}
        >
          <div style={{ fontWeight: 600, color: "var(--text-mid)", fontSize: 10.5, textTransform: "uppercase" }}>Edge Tensor Families</div>
          {Object.entries(EDGE_FAMILY_COLORS).map(([fam, info]) => (
            <div key={fam} style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span
                style={{
                  width: 20,
                  height: 0,
                  borderTop: `2px ${info.dashed ? "dashed" : "solid"} ${info.color}`,
                }}
              />
              <span style={{ textTransform: "capitalize" }}>{fam}</span>
            </div>
          ))}
        </div>
      )}

      {/* Right-Click Context Menu (§8.2) */}
      {ctxMenu && (
        <div
          className="dag-ctx-menu"
          style={{ left: Math.min(ctxMenu.x, viewportSize.w - 210), top: Math.min(ctxMenu.y, viewportSize.h - 220) }}
          onMouseDown={(e) => e.stopPropagation()}
        >
          {ctxMenu.nodeId && (
            <>
              <button
                className="dag-ctx-item"
                onClick={() => {
                  onRequestGhosts({ kind: "node", node_id: ctxMenu.nodeId });
                  setCtxMenu(null);
                }}
              >
                <span>Suggest Next (Ghosts)</span>
                <Sparkles size={13} color="var(--primary)" />
              </button>
              <button
                className="dag-ctx-item"
                onClick={() => {
                  onSelect([ctxMenu.nodeId!]);
                  onOpenInspector();
                  setCtxMenu(null);
                }}
              >
                <span>Inspect & Docs</span>
                <Sliders size={13} />
              </button>
              {onTriggerCopilotPreset && (
                <>
                  <button
                    className="dag-ctx-item"
                    onClick={() => {
                      onSelect([ctxMenu.nodeId!]);
                      onTriggerCopilotPreset("explain_block", `Explain block ${ctxMenu.nodeId!} shapes`, ctxMenu.nodeId!);
                      setCtxMenu(null);
                    }}
                  >
                    <span>Copilot: Explain Block</span>
                    <Bot size={13} color="var(--cyan)" />
                  </button>
                  <button
                    className="dag-ctx-item"
                    onClick={() => {
                      onSelect([ctxMenu.nodeId!]);
                      onTriggerCopilotPreset("why_invalid", `Check why ${ctxMenu.nodeId!} is invalid`, ctxMenu.nodeId!);
                      setCtxMenu(null);
                    }}
                  >
                    <span>Copilot: Why Invalid?</span>
                    <Bot size={13} color="var(--warn)" />
                  </button>
                </>
              )}
              <button
                className="dag-ctx-item"
                onClick={() => {
                  onToggleFreeze(ctxMenu.nodeId!);
                  setCtxMenu(null);
                }}
              >
                <span>Toggle Freeze Weights</span>
                <Lock size={13} />
              </button>
              <button
                className="dag-ctx-item"
                onClick={() => {
                  onDuplicateSelected();
                  setCtxMenu(null);
                }}
              >
                <span>Duplicate</span>
                <Copy size={13} />
              </button>
              <button
                className="dag-ctx-item"
                onClick={() => {
                  onCreateFrame(selectedIds.length > 0 ? selectedIds : [ctxMenu.nodeId!]);
                  setCtxMenu(null);
                }}
              >
                <span>Group in Frame</span>
                <FolderPlus size={13} />
              </button>
              <button
                className="dag-ctx-item"
                style={{ color: "var(--error)" }}
                onClick={() => {
                  onDeleteSelected();
                  setCtxMenu(null);
                }}
              >
                <span>Delete</span>
                <Trash2 size={13} />
              </button>
            </>
          )}
          {ctxMenu.edgeId && !ctxMenu.nodeId && (
            <>
              <button
                className="dag-ctx-item"
                onClick={() => {
                  onRequestGhosts({ kind: "edge", edge_id: ctxMenu.edgeId });
                  setCtxMenu(null);
                }}
              >
                <span>Suggest Insert-in-Middle</span>
                <Wand2 size={13} color="var(--primary)" />
              </button>
              <button
                className="dag-ctx-item"
                style={{ color: "var(--error)" }}
                onClick={() => {
                  onDeleteEdge(ctxMenu.edgeId!);
                  setSelectedEdgeId(null);
                  setCtxMenu(null);
                }}
              >
                <span>Disconnect Edge</span>
                <Trash2 size={13} />
              </button>
            </>
          )}
          {!ctxMenu.nodeId && !ctxMenu.edgeId && (
            <>
              <button
                className="dag-ctx-item"
                disabled={!canPaste}
                onClick={() => {
                  onPaste();
                  setCtxMenu(null);
                }}
              >
                <span>Paste Subgraph (Ctrl+V)</span>
                <Clipboard size={13} />
              </button>
              <button
                className="dag-ctx-item"
                onClick={() => {
                  onAutoLayout();
                  setCtxMenu(null);
                }}
              >
                <span>Auto-layout DAG</span>
                <LayoutGrid size={13} />
              </button>
              <button
                className="dag-ctx-item"
                onClick={() => {
                  onValidateL1();
                  setCtxMenu(null);
                }}
              >
                <span>Validate L1 (Server)</span>
                <CheckCircle2 size={13} color="var(--success)" />
              </button>
            </>
          )}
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
          gap: 5,
          background: "var(--surface-glass)",
          border: "1px solid var(--border)",
          borderRadius: 8,
          padding: "4px 8px",
          backdropFilter: "blur(8px)",
          boxShadow: "var(--shadow-elevated)",
        }}
      >
        {graph.nodes.length >= 100 && (
          <span className="badge mono" style={{ fontSize: 10 }} title="Viewport AABB Virtualization active (FR-M01-12)">
            {visibleNodes.length}/{graph.nodes.length} vis
          </span>
        )}
        <div className="segmented" style={{ padding: 1 }}>
          <button
            className={canvasTool === "select" ? "active" : ""}
            style={{ padding: "2px 6px", fontSize: 10.5 }}
            onClick={() => setCanvasTool("select")}
            title="Marquee Select tool (hold Space to Pan)"
          >
            <MousePointer2 size={11} />
          </button>
          <button
            className={canvasTool === "pan" ? "active" : ""}
            style={{ padding: "2px 6px", fontSize: 10.5 }}
            onClick={() => setCanvasTool("pan")}
            title="Pan tool"
          >
            <Move size={11} />
          </button>
        </div>
        <span className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
          {Math.round(zoom * 100)}%
        </span>
        <button className="btn btn-ghost" style={{ height: 24, padding: "0 6px" }} onClick={onAutoLayout} title="Auto-structure & layout DAG">
          <LayoutGrid size={13} /> Layout
        </button>
        {onToggleAllFrames && (graph.frames.length > 0 || graph.nodes.length >= 12) && (
          <button
            className="btn btn-ghost"
            style={{ height: 24, padding: "0 6px" }}
            onClick={onToggleAllFrames}
            title={graph.frames.some((f) => f.collapsed) ? "Expand all stage frames" : "Fold stages into compact blocks"}
          >
            {graph.frames.some((f) => f.collapsed) ? <UnfoldVertical size={13} /> : <FoldVertical size={13} />}
            {graph.frames.some((f) => f.collapsed) ? "Expand" : "Fold"}
          </button>
        )}
        <button className="btn btn-ghost" style={{ height: 24, padding: "0 5px" }} onClick={() => setLegendOpen((o) => !o)} title="Toggle Edge Legend">
          <HelpCircle size={13} />
        </button>
        {selectedIds.length > 0 && (
          <>
            <button
              className="btn btn-ghost"
              style={{ height: 24, padding: "0 6px" }}
              onClick={() => onRequestGhosts({ kind: "node", node_id: selectedIds[0] })}
              title="Open Depth-3 Ghost Tree for selected node"
            >
              <Sparkles size={13} color="var(--primary)" />
            </button>
            <button
              className="btn btn-ghost"
              style={{ height: 24, padding: "0 6px" }}
              onClick={() => onCreateFrame(selectedIds)}
              title="Group selected nodes into foldable Frame"
            >
              <FolderPlus size={13} />
            </button>
            <button className="btn btn-ghost" style={{ height: 24, padding: "0 6px" }} onClick={onDuplicateSelected} title="Duplicate (Ctrl+D)">
              <Copy size={13} />
            </button>
            <button className="btn btn-ghost" style={{ height: 24, padding: "0 6px", color: "var(--error)" }} onClick={onDeleteSelected} title="Delete (Del)">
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
              Click or drag a layer from the Catalog panel on the left (or press <span className="mono">/</span>) to begin building.
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
