from __future__ import annotations

import json
from pathlib import Path

from hypothesis import given, strategies as st

from layerlab_api.engine import (
    IncrementalShapeEngine,
    d_add,
    d_floordiv,
    d_int,
    d_mul,
    d_sym,
    solve_output_shape,
)
from layerlab_api.engine.dim import dim_as_int, dim_equals

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_500.json"


def test_python_matches_all_golden_cases() -> None:
    payload = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert payload["count"] >= 500
    engine = IncrementalShapeEngine()

    for case in payload["cases"]:
        engine.clear_cache()
        res = engine.evaluate(case["graph"], case["task_card"])
        exp = case["expected"]

        assert res["valid"] == exp["valid"], f"{case['id']} ({case['name']}) valid mismatch"
        assert res["topo_order"] == exp["topo_order"], f"{case['id']} topo mismatch"
        assert res["total_params"] == exp["total_params"], f"{case['id']} params mismatch"
        assert res["total_flops"] == exp["total_flops"], f"{case['id']} flops mismatch"
        assert [i["code"] for i in res["issues"]] == exp["issue_codes"], f"{case['id']} issue codes mismatch"

        for nid, node_exp in exp["outputs"].items():
            assert res["nodes"][nid]["status"] == node_exp["status"], f"{case['id']}.{nid} status"
            assert res["nodes"][nid]["params_count"] == node_exp["params_count"], f"{case['id']}.{nid} params"
            assert res["nodes"][nid]["outputs"] == node_exp["outputs"], f"{case['id']}.{nid} outputs"


@given(a=st.integers(min_value=-100, max_value=100), b=st.integers(min_value=-100, max_value=100))
def test_symbolic_algebra_properties(a: int, b: int) -> None:
    b_sym = d_sym("B")
    lhs = d_add(d_add(b_sym, d_int(a)), d_int(b))
    rhs = d_add(d_int(a + b), b_sym)
    assert dim_equals(lhs, rhs)
    assert dim_equals(d_mul(b_sym, d_int(1)), b_sym)
    assert dim_as_int(d_mul(b_sym, d_int(0))) == 0
    assert dim_as_int(d_floordiv(d_int(224), d_int(2))) == 112


@given(
    h1=st.integers(min_value=16, max_value=256),
    delta=st.integers(min_value=0, max_value=64),
    k=st.integers(min_value=1, max_value=3),
    s=st.integers(min_value=1, max_value=2),
)
def test_conv2d_monotonicity(h1: int, delta: int, k: int, s: int) -> None:
    engine = IncrementalShapeEngine()
    h2 = h1 + delta

    def mk(h: int) -> dict:
        return {
            "nodes": [
                {"id": "in", "catalog_id": "input_image", "catalog_version": "1.0.0", "arch_params": {"channels": 3, "height": h, "width": h}, "position": {"x": 0, "y": 0}},
                {"id": "c", "catalog_id": "conv2d", "catalog_version": "1.0.0", "arch_params": {"out_channels": 16, "kernel_size": [k, k], "stride": [s, s], "padding": [1, 1]}, "position": {"x": 100, "y": 0}},
            ],
            "edges": [{"id": "e", "from_node": "in", "from_port": "out", "to_node": "c", "to_port": "in"}],
            "frames": [],
        }

    engine.clear_cache()
    r1 = engine.evaluate(mk(h1))
    engine.clear_cache()
    r2 = engine.evaluate(mk(h2))
    out1 = dim_as_int(r1["nodes"]["c"]["outputs"]["out"]["dims"][2])
    out2 = dim_as_int(r2["nodes"]["c"]["outputs"]["out"]["dims"][2])
    assert out1 is not None and out2 is not None and out2 >= out1


def test_inverse_solver_python() -> None:
    res = solve_output_shape({
        "layer_kind": "conv2d",
        "in_h": 56,
        "in_w": 56,
        "target_h": 28,
        "target_w": 28,
        "kernel_size": [3, 3],
        "current_stride": [1, 1],
        "current_padding": [1, 1],
    })
    assert len(res["candidates"]) > 0
    assert res["candidates"][0]["resulting_shape"][0]["value"] == 28
