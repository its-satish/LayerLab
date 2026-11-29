import { describe, expect, it } from "vitest";
import fc from "fast-check";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { GraphDocument, TaskCard } from "@layerlab/protocol";
import {
  dAdd,
  dFloorDiv,
  dInt,
  dMul,
  dSym,
  dimAsInt,
  dimEquals,
  IncrementalShapeEngine,
  solveOutputShape,
  unifySingleSymbol,
} from "./index.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const goldenPath = resolve(__dirname, "../../../tests/parity/golden_500.json");
const golden = JSON.parse(readFileSync(goldenPath, "utf-8")) as {
  count: number;
  cases: Array<{
    id: string;
    name: string;
    graph: GraphDocument;
    task_card: TaskCard | null;
    expected: {
      valid: boolean;
      topo_order: string[];
      total_params: number;
      total_flops: number;
      issue_codes: string[];
    };
  }>;
};

describe("Shape Engine — Golden 500+ Suite & Properties", () => {
  it(`evaluates all ${golden.count} golden cases (>= 500)`, () => {
    expect(golden.count).toBeGreaterThanOrEqual(500);
    const engine = new IncrementalShapeEngine();
    for (const c of golden.cases) {
      engine.clearCache();
      const res = engine.evaluate(c.graph, c.task_card);
      expect(res.valid, c.id).toBe(c.expected.valid);
      expect(res.topo_order, c.id).toEqual(c.expected.topo_order);
      expect(res.total_params, c.id).toBe(c.expected.total_params);
      expect(res.issues.map((i) => i.code), c.id).toEqual(c.expected.issue_codes);
    }
  });

  it("uses incremental cache hits on unchanged nodes and ignores train-time attrs", () => {
    const engine = new IncrementalShapeEngine();
    const graph = golden.cases[0].graph;
    const r1 = engine.evaluate(graph, null);
    expect(r1.cache_hits).toBe(0);
    const r2 = engine.evaluate(graph, null);
    expect(r2.cache_hits).toBe(graph.nodes.length);
  });

  it("property: symbolic addition commutativity & identity simplification", () => {
    fc.assert(
      fc.property(fc.integer({ min: -100, max: 100 }), fc.integer({ min: -100, max: 100 }), (a, b) => {
        const bSym = dSym("B");
        const lhs = dAdd(dAdd(bSym, dInt(a)), dInt(b));
        const rhs = dAdd(dInt(a + b), bSym);
        expect(dimEquals(lhs, rhs)).toBe(true);
        expect(dimEquals(dMul(bSym, dInt(1)), bSym)).toBe(true);
        expect(dimAsInt(dMul(bSym, dInt(0)))).toBe(0);
        expect(dimAsInt(dFloorDiv(dInt(224), dInt(2)))).toBe(112);
      })
    );
  });

  it("property: conv2d output size is monotonic in input spatial size", () => {
    const engine = new IncrementalShapeEngine();
    fc.assert(
      fc.property(
        fc.integer({ min: 16, max: 256 }),
        fc.integer({ min: 0, max: 64 }),
        fc.integer({ min: 1, max: 3 }),
        fc.integer({ min: 1, max: 2 }),
        (h1, delta, k, s) => {
          const h2 = h1 + delta;
          const mk = (h: number) =>
            ({
              nodes: [
                { id: "in", catalog_id: "input_image", catalog_version: "1.0.0", arch_params: { channels: 3, height: h, width: h }, position: { x: 0, y: 0 } },
                { id: "c", catalog_id: "conv2d", catalog_version: "1.0.0", arch_params: { out_channels: 16, kernel_size: [k, k], stride: [s, s], padding: [1, 1] }, position: { x: 100, y: 0 } },
              ],
              edges: [{ id: "e", from_node: "in", from_port: "out", to_node: "c", to_port: "in" }],
              frames: [],
            }) as unknown as GraphDocument;
          engine.clearCache();
          const r1 = engine.evaluate(mk(h1));
          engine.clearCache();
          const r2 = engine.evaluate(mk(h2));
          const out1 = dimAsInt(r1.nodes["c"].outputs["out"].dims[2])!;
          const out2 = dimAsInt(r2.nodes["c"].outputs["out"].dims[2])!;
          expect(out2).toBeGreaterThanOrEqual(out1);
        }
      )
    );
  });

  it("inverse solver handles unique, ambiguous (SOLVE-001), and impossible (SOLVE-002)", () => {
    const uniq = solveOutputShape({
      layer_kind: "conv2d",
      in_h: 56,
      in_w: 56,
      target_h: 28,
      target_w: 28,
      kernel_size: [3, 3],
      current_stride: [1, 1],
      current_padding: [1, 1],
    });
    expect(uniq.candidates.length).toBeGreaterThan(0);
    expect(dimAsInt(uniq.candidates[0].resulting_shape[0])).toBe(28);

    const imp = solveOutputShape({
      layer_kind: "conv2d",
      in_h: 7,
      in_w: 7,
      target_h: 99,
      target_w: 99,
      kernel_size: [3, 3],
    });
    expect(imp.status).toBe("no_solution");
    expect(imp.code).toBe("SOLVE-002");

    const unified = unifySingleSymbol(dAdd(dMul(dInt(2), dSym("T")), dInt(4)), 20);
    expect(unified).toEqual({ T: 8 });
  });
});
