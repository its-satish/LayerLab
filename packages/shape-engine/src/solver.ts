import type { Dim, InverseSolveCandidate, InverseSolveResult } from "@layerlab/protocol";
import { dAdd, dFloorDiv, dInt, dMul } from "./dim.js";

export interface InverseSolveRequest {
  layer_kind: "conv2d" | "pool2d" | "conv_transpose2d";
  in_h: number;
  in_w: number;
  target_h: number;
  target_w: number;
  kernel_size?: [number, number];
  current_stride?: [number, number];
  current_padding?: [number, number];
  current_dilation?: [number, number];
}

function evalSpatial(
  kind: InverseSolveRequest["layer_kind"],
  inDim: number,
  k: number,
  s: number,
  p: number,
  d: number
): number {
  if (kind === "conv_transpose2d") {
    return (inDim - 1) * s - 2 * p + d * (k - 1) + 1;
  }
  return Math.floor((inDim + 2 * p - d * (k - 1) - 1) / s) + 1;
}

/**
 * Bounded inverse shape solver per PRD §9.5 (FR-M04-03):
 * Enumerates stride 1..4, padding 0..8, dilation 1..2, ranks by L1 distance from defaults,
 * returns at most 3 solutions; detects SOLVE-001 (ambiguous tie) and SOLVE-002 (no solution).
 */
export function solveOutputShape(req: InverseSolveRequest): InverseSolveResult {
  const k = req.kernel_size ?? [3, 3];
  const defS = req.current_stride ?? [1, 1];
  const defP = req.current_padding ?? [1, 1];
  const defD = req.current_dilation ?? [1, 1];

  const candidates: InverseSolveCandidate[] = [];
  const nearMap = new Map<string, { dist: number; shape: [number, number] }>();

  for (let sH = 1; sH <= 4; sH++) {
    for (let pH = 0; pH <= 8; pH++) {
      for (let dH = 1; dH <= 2; dH++) {
        const outH = evalSpatial(req.layer_kind, req.in_h, k[0], sH, pH, dH);
        if (outH <= 0) continue;

        if (outH !== req.target_h) {
          const err = Math.abs(outH - req.target_h);
          const key = `${outH}x${req.target_w}`;
          if (!nearMap.has(key) || nearMap.get(key)!.dist > err) {
            nearMap.set(key, { dist: err, shape: [outH, outH] });
          }
          continue;
        }

        // Match W independently or symmetrically first
        for (let sW = 1; sW <= 4; sW++) {
          for (let pW = 0; pW <= 8; pW++) {
            for (let dW = 1; dW <= 2; dW++) {
              const outW = evalSpatial(req.layer_kind, req.in_w, k[1], sW, pW, dW);
              if (outW !== req.target_w) continue;
              const symBonus = sH === sW && pH === pW && dH === dW ? 0 : 0.5;
              const dist =
                Math.abs(sH - defS[0]) +
                Math.abs(sW - defS[1]) +
                Math.abs(pH - defP[0]) +
                Math.abs(pW - defP[1]) +
                Math.abs(dH - defD[0]) +
                Math.abs(dW - defD[1]) +
                symBonus;

              const resulting: Dim[] = [dInt(outH), dInt(outW)];
              candidates.push({
                params: {
                  stride: [sH, sW],
                  padding: [pH, pW],
                  dilation: [dH, dW],
                },
                distance: dist,
                resulting_shape: resulting,
              });
            }
          }
        }
      }
    }
  }

  candidates.sort((a, b) => a.distance - b.distance);
  const top3 = candidates.slice(0, 3);

  if (top3.length === 0) {
    const nearest = [...nearMap.values()]
      .sort((a, b) => a.dist - b.dist)
      .slice(0, 3)
      .map((x) => x.shape);
    return {
      status: "no_solution",
      code: "SOLVE-002",
      candidates: [],
      nearest_shapes: nearest,
      message: `No integer (stride 1..4, padding 0..8, dilation 1..2) reaches ${req.target_h}×${req.target_w} from ${req.in_h}×${req.in_w} with k=${k[0]}×${k[1]}`,
    };
  }

  if (top3.length >= 2 && top3[0].distance === top3[1].distance) {
    return {
      status: "ambiguous",
      code: "SOLVE-001",
      candidates: top3,
      nearest_shapes: [],
      message: `Multiple equal-ranked parameter pairs reach ${req.target_h}×${req.target_w}; choose one`,
    };
  }

  // Keep reference to dim helpers to avoid unused warnings if tree-shaken
  void dAdd;
  void dFloorDiv;
  void dMul;

  return {
    status: "unique",
    code: null,
    candidates: top3,
    nearest_shapes: [],
    message: `Found solution reaching ${req.target_h}×${req.target_w}`,
  };
}
