import type { GraphDocument, GraphEdge, GraphFrame, GraphNode } from "@layerlab/protocol";

export const NODE_W = 228;
export const NODE_H = 104;

export interface Point2D {
  x: number;
  y: number;
}

export function edgeEndpoints(
  edge: GraphEdge,
  posLookup: Map<string, { x: number; y: number; w: number; h: number }>
): { x1: number; y1: number; x2: number; y2: number; dx: number } | null {
  const fromBox = posLookup.get(edge.from_node);
  const toBox = posLookup.get(edge.to_node);
  if (!fromBox || !toBox) return null;
  const x1 = fromBox.x + fromBox.w;
  const y1 = fromBox.y + 46;
  const x2 = toBox.x;
  const y2 = toBox.y + 46;
  const dx = Math.max(Math.abs(x2 - x1) * 0.45, 50);
  return { x1, y1, x2, y2, dx };
}

export function distancePointToCubicBezier(
  px: number,
  py: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  dx: number
): number {
  const cx1 = x1 + dx;
  const cy1 = y1;
  const cx2 = x2 - dx;
  const cy2 = y2;
  let best = Infinity;
  const steps = 16;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const mt = 1 - t;
    const bx = mt * mt * mt * x1 + 3 * mt * mt * t * cx1 + 3 * mt * t * t * cx2 + t * t * t * x2;
    const by = mt * mt * mt * y1 + 3 * mt * mt * t * cy1 + 3 * mt * t * t * cy2 + t * t * t * y2;
    const dist = Math.hypot(px - bx, py - by);
    if (dist < best) best = dist;
  }
  return best;
}

export function findClosestEdge(
  worldPos: Point2D,
  edges: GraphEdge[],
  posLookup: Map<string, { x: number; y: number; w: number; h: number }>,
  maxDistance = 28
): GraphEdge | null {
  let bestEdge: GraphEdge | null = null;
  let bestDist = maxDistance;
  for (const edge of edges) {
    const ep = edgeEndpoints(edge, posLookup);
    if (!ep) continue;
    const d = distancePointToCubicBezier(worldPos.x, worldPos.y, ep.x1, ep.y1, ep.x2, ep.y2, ep.dx);
    if (d < bestDist) {
      bestDist = d;
      bestEdge = edge;
    }
  }
  return bestEdge;
}

export interface CollapsedFrameMeta {
  frame: GraphFrame;
  x: number;
  y: number;
  w: number;
  h: number;
  memberSet: Set<string>;
}

export function computeCollapsedFrames(doc: GraphDocument): {
  collapsedById: Map<string, CollapsedFrameMeta>;
  hiddenNodeToFrame: Map<string, string>;
} {
  const nodeMap = new Map<string, GraphNode>(doc.nodes.map((n) => [n.id, n]));
  const collapsedById = new Map<string, CollapsedFrameMeta>();
  const hiddenNodeToFrame = new Map<string, string>();

  for (const frame of doc.frames) {
    if (!frame.collapsed) continue;
    const members = frame.node_ids.map((id) => nodeMap.get(id)).filter((n): n is GraphNode => Boolean(n));
    if (members.length === 0) continue;
    let minX = Infinity;
    let minY = Infinity;
    for (const m of members) {
      minX = Math.min(minX, m.position.x);
      minY = Math.min(minY, m.position.y);
      hiddenNodeToFrame.set(m.id, frame.id);
    }
    collapsedById.set(frame.id, {
      frame,
      x: minX,
      y: minY,
      w: 244,
      h: 108,
      memberSet: new Set(members.map((m) => m.id)),
    });
  }
  return { collapsedById, hiddenNodeToFrame };
}
