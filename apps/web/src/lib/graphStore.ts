import type { GraphDocument, GraphEdge, GraphNode, LayerDescriptor } from "@layerlab/protocol";
import { topologicalSort } from "@layerlab/shape-engine";

export interface GraphPatch {
  label: string;
  dirtySeeds: string[];
  affectsShape: boolean;
  apply: (doc: GraphDocument) => GraphDocument;
  revert: (doc: GraphDocument) => GraphDocument;
}

export class PatchHistory {
  private undoStack: GraphPatch[] = [];
  private redoStack: GraphPatch[] = [];
  private readonly maxEntries = 200;

  push(patch: GraphPatch): void {
    this.undoStack.push(patch);
    if (this.undoStack.length > this.maxEntries) {
      this.undoStack.shift();
    }
    this.redoStack = [];
  }

  canUndo(): boolean {
    return this.undoStack.length > 0;
  }

  canRedo(): boolean {
    return this.redoStack.length > 0;
  }

  undo(doc: GraphDocument): { doc: GraphDocument; patch: GraphPatch } | null {
    const patch = this.undoStack.pop();
    if (!patch) return null;
    this.redoStack.push(patch);
    return { doc: patch.revert(doc), patch };
  }

  redo(doc: GraphDocument): { doc: GraphDocument; patch: GraphPatch } | null {
    const patch = this.redoStack.pop();
    if (!patch) return null;
    this.undoStack.push(patch);
    return { doc: patch.apply(doc), patch };
  }

  clear(): void {
    this.undoStack = [];
    this.redoStack = [];
  }
}

export function createNodeFromDescriptor(
  desc: LayerDescriptor,
  x: number,
  y: number,
  existingIds: Set<string>
): GraphNode {
  let idx = 1;
  while (existingIds.has(`${desc.id}_${idx}`)) idx++;
  const id = `${desc.id}_${idx}`;
  const arch_params: Record<string, unknown> = {};
  for (const pd of desc.params) {
    arch_params[pd.name] = pd.default;
  }
  return {
    id,
    label: desc.name,
    catalog_id: desc.id,
    catalog_version: desc.version,
    arch_params,
    train_attrs: {},
    derived_params: [],
    locked_by: null,
    frozen: false,
    pinned_shape: null,
    position: { x: Math.round(x / 12) * 12, y: Math.round(y / 12) * 12 },
    notes: "",
  };
}

/**
 * Deterministic layered left-to-right auto-layout (FR-M01-09).
 * Uses longest-path DAG rank assignment + deterministic lexicographic ordering.
 */
export function computeAutoLayout(doc: GraphDocument): GraphDocument {
  const { order } = topologicalSort(doc);
  const rank = new Map<string, number>();
  for (const id of order) rank.set(id, 0);

  const incoming = new Map<string, string[]>();
  for (const n of doc.nodes) incoming.set(n.id, []);
  for (const e of doc.edges) incoming.get(e.to_node)?.push(e.from_node);

  for (const id of order) {
    let maxParent = -1;
    for (const pid of incoming.get(id) ?? []) {
      maxParent = Math.max(maxParent, rank.get(pid) ?? 0);
    }
    rank.set(id, maxParent + 1);
  }

  const columns = new Map<number, string[]>();
  for (const id of order) {
    const r = rank.get(id) ?? 0;
    const list = columns.get(r) ?? [];
    list.push(id);
    columns.set(r, list);
  }

  const posMap = new Map<string, { x: number; y: number }>();
  const X_STEP = 264;
  const Y_STEP = 144;

  for (const [col, ids] of [...columns.entries()].sort((a, b) => a[0] - b[0])) {
    ids.sort();
    const totalH = (ids.length - 1) * Y_STEP;
    ids.forEach((id, i) => {
      posMap.set(id, {
        x: 60 + col * X_STEP,
        y: 220 - totalH / 2 + i * Y_STEP,
      });
    });
  }

  return {
    ...doc,
    nodes: doc.nodes.map((n) => ({
      ...n,
      position: posMap.get(n.id) ?? n.position,
    })),
  };
}

export function createEdgeId(edges: GraphEdge[]): string {
  const existing = new Set(edges.map((e) => e.id));
  let idx = edges.length + 1;
  while (existing.has(`e_${idx}`)) idx++;
  return `e_${idx}`;
}
