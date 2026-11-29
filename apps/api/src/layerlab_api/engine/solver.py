from __future__ import annotations

import math
from typing import Any

from .dim import d_int


def _eval_spatial(kind: str, in_dim: int, k: int, s: int, p: int, d: int) -> int:
    if kind == "conv_transpose2d":
        return (in_dim - 1) * s - 2 * p + d * (k - 1) + 1
    return math.floor((in_dim + 2 * p - d * (k - 1) - 1) / s) + 1


def solve_output_shape(req: dict[str, Any]) -> dict[str, Any]:
    kind = req["layer_kind"]
    in_h = int(req["in_h"])
    in_w = int(req["in_w"])
    target_h = int(req["target_h"])
    target_w = int(req["target_w"])
    k = req.get("kernel_size") or [3, 3]
    def_s = req.get("current_stride") or [1, 1]
    def_p = req.get("current_padding") or [1, 1]
    def_d = req.get("current_dilation") or [1, 1]

    candidates: list[dict[str, Any]] = []
    near_map: dict[str, tuple[int, list[int]]] = {}

    for s_h in range(1, 5):
        for p_h in range(9):
            for d_h in range(1, 3):
                out_h = _eval_spatial(kind, in_h, k[0], s_h, p_h, d_h)
                if out_h <= 0:
                    continue
                if out_h != target_h:
                    err = abs(out_h - target_h)
                    key = f"{out_h}x{target_w}"
                    if key not in near_map or near_map[key][0] > err:
                        near_map[key] = (err, [out_h, out_h])
                    continue

                for s_w in range(1, 5):
                    for p_w in range(9):
                        for d_w in range(1, 3):
                            out_w = _eval_spatial(kind, in_w, k[1], s_w, p_w, d_w)
                            if out_w != target_w:
                                continue
                            sym_bonus = 0.0 if (s_h == s_w and p_h == p_w and d_h == d_w) else 0.5
                            dist = (
                                abs(s_h - def_s[0])
                                + abs(s_w - def_s[1])
                                + abs(p_h - def_p[0])
                                + abs(p_w - def_p[1])
                                + abs(d_h - def_d[0])
                                + abs(d_w - def_d[1])
                                + sym_bonus
                            )
                            candidates.append({
                                "params": {
                                    "stride": [s_h, s_w],
                                    "padding": [p_h, p_w],
                                    "dilation": [d_h, d_w],
                                },
                                "distance": dist,
                                "resulting_shape": [d_int(out_h), d_int(out_w)],
                            })

    candidates.sort(key=lambda c: c["distance"])
    top3 = candidates[:3]

    if not top3:
        nearest = [v[1] for v in sorted(near_map.values(), key=lambda x: x[0])[:3]]
        return {
            "status": "no_solution",
            "code": "SOLVE-002",
            "candidates": [],
            "nearest_shapes": nearest,
            "message": f"No integer (stride 1..4, padding 0..8, dilation 1..2) reaches {target_h}×{target_w} from {in_h}×{in_w} with k={k[0]}×{k[1]}",
        }

    if len(top3) >= 2 and top3[0]["distance"] == top3[1]["distance"]:
        return {
            "status": "ambiguous",
            "code": "SOLVE-001",
            "candidates": top3,
            "nearest_shapes": [],
            "message": f"Multiple equal-ranked parameter pairs reach {target_h}×{target_w}; choose one",
        }

    return {
        "status": "unique",
        "code": None,
        "candidates": top3,
        "nearest_shapes": [],
        "message": f"Found solution reaching {target_h}×{target_w}",
    }
