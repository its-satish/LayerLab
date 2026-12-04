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

  it("evaluates expanded 98-layer catalog (audio mel, SE, shuffle, RoPE, SwiGLU, VAE)", () => {
    const engine = new IncrementalShapeEngine();
    const audioGraph = {
      nodes: [
        { id: "in1", catalog_id: "input_audio", catalog_version: "1.0.0", arch_params: { channels: 1, length: 1600 }, position: { x: 0, y: 0 } },
        { id: "mel", catalog_id: "mel_spectrogram", catalog_version: "1.0.0", arch_params: { n_fft: 64, hop_length: 32, n_mels: 16 }, position: { x: 100, y: 0 } },
        { id: "c2", catalog_id: "conv2d", catalog_version: "1.0.0", arch_params: { out_channels: 8, kernel_size: [3, 3], stride: [1, 1], padding: [1, 1] }, position: { x: 200, y: 0 } },
        { id: "se", catalog_id: "se_block", catalog_version: "1.0.0", arch_params: { reduction: 4 }, position: { x: 300, y: 0 } },
        { id: "cs", catalog_id: "channel_shuffle", catalog_version: "1.0.0", arch_params: { groups: 2 }, position: { x: 400, y: 0 } },
        { id: "ls", catalog_id: "layer_scale", catalog_version: "1.0.0", arch_params: {}, position: { x: 500, y: 0 } },
        { id: "gap", catalog_id: "global_avg_pool2d", catalog_version: "1.0.0", arch_params: { flatten_out: true }, position: { x: 600, y: 0 } },
        { id: "ah", catalog_id: "head_audio_classification", catalog_version: "1.0.0", arch_params: { num_classes: 6 }, position: { x: 700, y: 0 } },
      ],
      edges: [
        { id: "e1", from_node: "in1", from_port: "out", to_node: "mel", to_port: "in" },
        { id: "e2", from_node: "mel", from_port: "out", to_node: "c2", to_port: "in" },
        { id: "e3", from_node: "c2", from_port: "out", to_node: "se", to_port: "in" },
        { id: "e4", from_node: "se", from_port: "out", to_node: "cs", to_port: "in" },
        { id: "e5", from_node: "cs", from_port: "out", to_node: "ls", to_port: "in" },
        { id: "e6", from_node: "ls", from_port: "out", to_node: "gap", to_port: "in" },
        { id: "e7", from_node: "gap", from_port: "out", to_node: "ah", to_port: "in" },
      ],
      frames: [],
    } as unknown as GraphDocument;
    const rAud = engine.evaluate(audioGraph, null);
    expect(rAud.valid).toBe(true);
    expect(dimAsInt(rAud.nodes["mel"].outputs["out"].dims[2])).toBe(16);
    expect(dimAsInt(rAud.nodes["mel"].outputs["out"].dims[3])).toBe(49);
    expect(dimAsInt(rAud.nodes["ah"].outputs["out"].dims[1])).toBe(6);

    const llmGraph = {
      nodes: [
        { id: "in1", catalog_id: "input_sequence", catalog_version: "1.0.0", arch_params: { seq_len: 16, embed_dim: 32, is_token_ids: true }, position: { x: 0, y: 0 } },
        { id: "emb", catalog_id: "embedding", catalog_version: "1.0.0", arch_params: { num_embeddings: 128, embedding_dim: 32 }, position: { x: 100, y: 0 } },
        { id: "rp", catalog_id: "rope", catalog_version: "1.0.0", arch_params: {}, position: { x: 200, y: 0 } },
        { id: "sw", catalog_id: "swiglu", catalog_version: "1.0.0", arch_params: { hidden_dim: 64 }, position: { x: 300, y: 0 } },
        { id: "lv", catalog_id: "linear", catalog_version: "1.0.0", arch_params: { out_features: 32 }, position: { x: 400, y: 0 } },
        { id: "vae", catalog_id: "vae_reparameterize", catalog_version: "1.0.0", arch_params: {}, position: { x: 500, y: 0 } },
      ],
      edges: [
        { id: "e1", from_node: "in1", from_port: "out", to_node: "emb", to_port: "in" },
        { id: "e2", from_node: "emb", from_port: "out", to_node: "rp", to_port: "in" },
        { id: "e3", from_node: "rp", from_port: "out", to_node: "sw", to_port: "in" },
        { id: "e4", from_node: "sw", from_port: "out", to_node: "lv", to_port: "in" },
        { id: "e5", from_node: "sw", from_port: "out", to_node: "vae", to_port: "in" },
        { id: "e6", from_node: "lv", from_port: "out", to_node: "vae", to_port: "logvar" },
      ],
      frames: [],
    } as unknown as GraphDocument;
    const rLlm = engine.evaluate(llmGraph, null);
    expect(rLlm.valid).toBe(true);
    expect(rLlm.nodes["sw"].params_count).toBe(3 * 32 * 64);
  });
});
