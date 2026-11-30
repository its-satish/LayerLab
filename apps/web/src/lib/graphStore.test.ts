import { describe, expect, it } from "vitest";
import type { GraphDocument } from "@layerlab/protocol";
import { CATALOG_V1 } from "@layerlab/protocol";
import { CatalogIndex, IncrementalShapeEngine } from "@layerlab/shape-engine";
import {
  computeAutoLayout,
  copySelectedSubgraph,
  createFrameFromSelection,
  createNodeFromDescriptor,
  pasteSubgraph,
  PatchHistory,
  toggleFrameFold,
} from "./graphStore.js";

describe("Phase 4 M01 Canvas Store & Virtualization Perf", () => {
  const cat = new CatalogIndex(CATALOG_V1);

  it("supports copy/paste subgraph, foldable frames, and 100-op deterministic undo/redo", () => {
    const inDesc = cat.get("input_image")!;
    const reluDesc = cat.get("relu")!;
    let doc: GraphDocument = { nodes: [], edges: [], frames: [] };
    const hist = new PatchHistory();

    const n1 = createNodeFromDescriptor(inDesc, 60, 120, new Set());
    doc = { ...doc, nodes: [n1] };

    for (let i = 0; i < 100; i++) {
      const prev = doc;
      const nn = createNodeFromDescriptor(reluDesc, 300 + i * 10, 120, new Set(doc.nodes.map((n) => n.id)));
      const next: GraphDocument = { ...doc, nodes: [...doc.nodes, nn] };
      hist.push({
        label: `op_${i}`,
        affectsShape: false,
        dirtySeeds: [nn.id],
        apply: () => next,
        revert: () => prev,
      });
      doc = next;
    }

    expect(doc.nodes.length).toBe(101);
    for (let i = 0; i < 100; i++) {
      const u = hist.undo(doc);
      expect(u).not.toBeNull();
      doc = u!.doc;
    }
    expect(doc.nodes.length).toBe(1);

    for (let i = 0; i < 100; i++) {
      const r = hist.redo(doc);
      expect(r).not.toBeNull();
      doc = r!.doc;
    }
    expect(doc.nodes.length).toBe(101);

    const clip = copySelectedSubgraph(doc, [doc.nodes[1].id, doc.nodes[2].id]);
    expect(clip?.nodes.length).toBe(2);
    const pasted = pasteSubgraph(doc, clip!);
    expect(pasted.doc.nodes.length).toBe(103);

    const framed = createFrameFromSelection(pasted.doc, pasted.pastedIds, "Test Block")!;
    expect(framed.doc.frames.length).toBe(1);
    const folded = toggleFrameFold(framed.doc, framed.frameId);
    expect(folded.frames[0].collapsed).toBe(true);
  });

  it("evaluates and culls a 1000-node DAG within 30fps frame budget (T11)", () => {
    const inDesc = cat.get("input_image")!;
    const reluDesc = cat.get("relu")!;
    const nodes = [createNodeFromDescriptor(inDesc, 0, 0, new Set())];
    const edges = [];
    for (let i = 1; i < 1000; i++) {
      const n = {
        ...createNodeFromDescriptor(reluDesc, (i % 50) * 264, Math.floor(i / 50) * 140, new Set()),
        id: `relu_${i}`,
      };
      nodes.push(n);
      edges.push({
        id: `e_${i}`,
        from_node: i === 1 ? nodes[0].id : `relu_${i - 1}`,
        from_port: "out",
        to_node: n.id,
        to_port: "in",
      });
    }
    const doc: GraphDocument = { nodes, edges, frames: [] };
    const laidOut = computeAutoLayout(doc);
    expect(laidOut.nodes.length).toBe(1000);

    const eng = new IncrementalShapeEngine(cat);
    const evalRes = eng.evaluate(laidOut, null);
    expect(evalRes.valid).toBe(true);
    expect(Object.keys(evalRes.nodes).length).toBe(1000);

    // Measure 60 pan/cull frames over 1000 nodes (< 33.3ms/frame => >= 30 fps)
    const t0 = performance.now();
    for (let f = 0; f < 60; f++) {
      const panX = -f * 40;
      const zoom = 0.75;
      const minX = -panX / zoom - 260;
      const maxX = (1280 - panX) / zoom + 260;
      const vis = laidOut.nodes.filter(
        (n) => n.position.x + 228 >= minX && n.position.x <= maxX && n.position.y + 104 >= -260 && n.position.y <= 980
      );
      expect(vis.length).toBeLessThan(1000);
    }
    const elapsedMs = performance.now() - t0;
    expect(elapsedMs / 60).toBeLessThan(16.0);
  });
});
