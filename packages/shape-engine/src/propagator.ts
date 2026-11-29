import type {
  GraphDocument,
  GraphEvalResult,
  NodeEvalResult,
  TaskCard,
  TensorSpec,
  ValidationIssue,
} from "@layerlab/protocol";
import { CatalogIndex, defaultCatalog } from "./catalog-index.js";
import { formatShape, tensorSpecKey } from "./dim.js";
import { evaluateNode } from "./evaluator.js";

export interface EdgeConnectionCheck {
  valid: boolean;
  reason?: string;
  code?: string;
}

interface CachedNodeEntry {
  signature: string;
  result: NodeEvalResult;
}

export function topologicalSort(graph: GraphDocument): { order: string[]; hasCycle: boolean; cycleNodes: string[] } {
  const inDegree = new Map<string, number>();
  const adj = new Map<string, string[]>();
  for (const n of graph.nodes) {
    inDegree.set(n.id, 0);
    adj.set(n.id, []);
  }
  for (const e of graph.edges) {
    if (!inDegree.has(e.from_node) || !inDegree.has(e.to_node)) continue;
    adj.get(e.from_node)!.push(e.to_node);
    inDegree.set(e.to_node, (inDegree.get(e.to_node) ?? 0) + 1);
  }

  // Deterministic Kahn's algorithm sorted lexicographically
  const queue: string[] = [];
  for (const [id, deg] of inDegree) {
    if (deg === 0) queue.push(id);
  }
  queue.sort();

  const order: string[] = [];
  while (queue.length > 0) {
    const cur = queue.shift()!;
    order.push(cur);
    const nexts = adj.get(cur) ?? [];
    let pushed = false;
    for (const nxt of nexts) {
      const nd = (inDegree.get(nxt) ?? 0) - 1;
      inDegree.set(nxt, nd);
      if (nd === 0) {
        queue.push(nxt);
        pushed = true;
      }
    }
    if (pushed) queue.sort();
  }

  const hasCycle = order.length !== graph.nodes.length;
  const orderSet = new Set(order);
  const cycleNodes = hasCycle ? graph.nodes.filter((n) => !orderSet.has(n.id)).map((n) => n.id) : [];
  return { order, hasCycle, cycleNodes };
}

/**
 * Incremental dirty-cone graph evaluator with early-cutoff hash memoization.
 * Reuses cached node outputs when incoming TensorSpecs + shape-affecting params are unchanged.
 */
export class IncrementalShapeEngine {
  private readonly cache = new Map<string, CachedNodeEntry>();

  constructor(private readonly catalog: CatalogIndex = defaultCatalog) {}

  clearCache(): void {
    this.cache.clear();
  }

  evaluate(graph: GraphDocument, taskCard: TaskCard | null = null, dirtySeeds?: string[]): GraphEvalResult {
    const t0 = performance.now();
    const { order, hasCycle, cycleNodes } = topologicalSort(graph);

    const nodeMap = new Map(graph.nodes.map((n) => [n.id, n]));
    const incomingByNode = new Map<string, Array<{ edgeId: string; fromNode: string; fromPort: string; toPort: string }>>();
    const outgoingAdj = new Map<string, string[]>();
    for (const n of graph.nodes) {
      incomingByNode.set(n.id, []);
      outgoingAdj.set(n.id, []);
    }
    for (const e of graph.edges) {
      incomingByNode.get(e.to_node)?.push({
        edgeId: e.id,
        fromNode: e.from_node,
        fromPort: e.from_port,
        toPort: e.to_port,
      });
      outgoingAdj.get(e.from_node)?.push(e.to_node);
    }

    // Dirty cone BFS if seeds given; otherwise evaluate in topo order relying on hash early-cutoff
    const dirtySet = new Set<string>();
    if (dirtySeeds && dirtySeeds.length > 0) {
      const q = [...dirtySeeds];
      while (q.length > 0) {
        const cur = q.shift()!;
        if (dirtySet.has(cur)) continue;
        dirtySet.add(cur);
        for (const nxt of outgoingAdj.get(cur) ?? []) q.push(nxt);
      }
    }

    const nodeResults: Record<string, NodeEvalResult> = {};
    const edgeSpecs: Record<string, TensorSpec> = {};
    const allIssues: ValidationIssue[] = [];
    let totalParams = 0;
    let totalFlops = 0;
    let cacheHits = 0;

    if (hasCycle) {
      for (const cid of cycleNodes) {
        allIssues.push({
          code: "GRAPH-001",
          severity: "error",
          node_id: cid,
          edge_id: null,
          rule: "dag_cycle",
          message: `Node '${cid}' participates in a cycle; graphs must be acyclic`,
          fixes: ["Remove one edge in the cycle"],
        });
      }
    }

    const taskKey = taskCard ? `${taskCard.task}:${taskCard.required_head}:${taskCard.num_classes}:${taskCard.locked_input_shape.join("x")}` : "none";

    for (const nodeId of order) {
      const node = nodeMap.get(nodeId)!;
      const desc = this.catalog.get(node.catalog_id);
      if (!desc) {
        const errRes: NodeEvalResult = {
          node_id: nodeId,
          status: "error",
          inputs: {},
          outputs: {},
          derived_params: {},
          locked_params: {},
          derivation: `Unknown catalog_id '${node.catalog_id}'`,
          params_count: 0,
          flops_count: 0,
          issues: [
            {
              code: "CUSTOM-001",
              severity: "error",
              node_id: nodeId,
              edge_id: null,
              rule: "catalog_lookup",
              message: `Unknown catalog layer '${node.catalog_id}'`,
              fixes: ["Replace with a valid catalog layer"],
            },
          ],
        };
        nodeResults[nodeId] = errRes;
        allIssues.push(...errRes.issues);
        continue;
      }

      const inputs: Record<string, TensorSpec> = {};
      const upstreamOwners: Record<string, string> = {};
      const inputKeys: string[] = [];

      for (const inc of incomingByNode.get(nodeId) ?? []) {
        const upRes = nodeResults[inc.fromNode];
        const outSpec = upRes?.outputs[inc.fromPort];
        if (outSpec) {
          inputs[inc.toPort] = outSpec;
          upstreamOwners[inc.toPort] = inc.fromNode;
          edgeSpecs[inc.edgeId] = outSpec;
          inputKeys.push(`${inc.toPort}=${tensorSpecKey(outSpec)}`);
        }
      }
      inputKeys.sort();

      // Build signature ONLY from shape-affecting arch_params + incoming TensorSpecs + taskCard
      const shapeParams: Record<string, unknown> = {};
      for (const pd of desc.params) {
        if (pd.affects_shape) {
          shapeParams[pd.name] = node.arch_params[pd.name] !== undefined ? node.arch_params[pd.name] : pd.default;
        }
      }
      const sig = `${desc.id}|${desc.version}|${taskKey}|${JSON.stringify(shapeParams)}|${inputKeys.join(";")}`;

      const cached = this.cache.get(nodeId);
      let res: NodeEvalResult;
      if (cached && cached.signature === sig && !dirtySet.has(nodeId)) {
        res = cached.result;
        cacheHits++;
      } else {
        res = evaluateNode(node, desc, inputs, upstreamOwners, taskCard);
        this.cache.set(nodeId, { signature: sig, result: res });
      }

      nodeResults[nodeId] = res;
      totalParams += res.params_count;
      totalFlops += res.flops_count;
      allIssues.push(...res.issues);
    }

    // Prune deleted nodes from cache
    for (const key of this.cache.keys()) {
      if (!nodeMap.has(key)) this.cache.delete(key);
    }

    const evalTimeMs = Math.round((performance.now() - t0) * 1000) / 1000;
    const valid = !hasCycle && allIssues.every((i) => i.severity !== "error");

    return {
      valid,
      topo_order: order,
      nodes: nodeResults,
      edge_specs: edgeSpecs,
      issues: allIssues,
      total_params: totalParams,
      total_flops: totalFlops,
      eval_time_ms: evalTimeMs,
      cache_hits: cacheHits,
    };
  }

  /**
   * Fast drag-to-connect live validity check for canvas UX (FR-M01-04).
   */
  testConnection(
    graph: GraphDocument,
    currentEval: GraphEvalResult,
    fromNodeId: string,
    fromPortId: string,
    toNodeId: string,
    toPortId: string
  ): EdgeConnectionCheck {
    if (fromNodeId === toNodeId) {
      return { valid: false, code: "GRAPH-001", reason: "Cannot connect a node to itself" };
    }

    // Cycle check: is fromNodeId reachable from toNodeId?
    const adj = new Map<string, string[]>();
    for (const n of graph.nodes) adj.set(n.id, []);
    for (const e of graph.edges) adj.get(e.from_node)?.push(e.to_node);
    const visited = new Set<string>();
    const stack = [toNodeId];
    while (stack.length > 0) {
      const cur = stack.pop()!;
      if (cur === fromNodeId) {
        return { valid: false, code: "GRAPH-001", reason: "Connection would create a cycle in the DAG" };
      }
      if (!visited.has(cur)) {
        visited.add(cur);
        for (const nxt of adj.get(cur) ?? []) stack.push(nxt);
      }
    }

    const toNode = graph.nodes.find((n) => n.id === toNodeId);
    if (!toNode) return { valid: false, reason: "Target node missing" };
    const toDesc = this.catalog.get(toNode.catalog_id);
    if (!toDesc) return { valid: false, reason: "Unknown target catalog layer" };

    const targetPort = toDesc.ports.inputs.find((p) => p.id === toPortId);
    if (!targetPort) return { valid: false, reason: `Unknown input port '${toPortId}'` };

    const outSpec = currentEval.nodes[fromNodeId]?.outputs[fromPortId];
    if (!outSpec) return { valid: true }; // upstream may not have a root yet

    if (!targetPort.layouts.includes("ANY") && !targetPort.layouts.includes(outSpec.layout)) {
      return {
        valid: false,
        code: "SHAPE-006",
        reason: `Incompatible layout: ${outSpec.layout} (${formatShape(outSpec.dims)}) -> expects ${targetPort.layouts.join("|")}`,
      };
    }

    const compat = this.catalog.checkCompatibility(toDesc, outSpec, null);
    if (!compat.compatible) {
      return { valid: false, code: compat.code, reason: compat.reason };
    }
    return { valid: true };
  }
}
