from __future__ import annotations

import html
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from .engine.dim import dim_as_int, format_shape


def _load_emitted_module(model_code: str, preprocess_code: str, tmp_dir: Path) -> tuple[Any, Any]:
    (tmp_dir / "model.py").write_text(model_code, encoding="utf-8")
    (tmp_dir / "preprocess.py").write_text(preprocess_code, encoding="utf-8")

    spec_m = importlib.util.spec_from_file_location("layerlab_export_model", tmp_dir / "model.py")
    spec_p = importlib.util.spec_from_file_location("layerlab_export_prep", tmp_dir / "preprocess.py")
    assert spec_m and spec_m.loader and spec_p and spec_p.loader
    mod_m = importlib.util.module_from_spec(spec_m)
    mod_p = importlib.util.module_from_spec(spec_p)
    sys.modules[spec_m.name] = mod_m
    sys.modules[spec_p.name] = mod_p
    sys.modules["model"] = mod_m
    sys.modules["preprocess"] = mod_p
    spec_p.loader.exec_module(mod_p)
    spec_m.loader.exec_module(mod_m)
    return mod_m, mod_p


def export_onnx_and_weights(
    project: dict[str, Any],
    ladder: dict[str, Any],
    emitted: dict[str, Any],
    preprocess_py: str,
    run: dict[str, Any] | None = None,
    weights_bytes: bytes | None = None,
    opset_version: int = 17,
) -> dict[str, Any]:
    """Export validated PyTorch model to pinned ONNX (opset 17) + check shapes & safetensors init weights (FR-M06-05 / FR-M13-03)."""
    import onnx
    import torch
    from safetensors.torch import load as st_loads
    from safetensors.torch import save as st_saves

    ir = emitted["ir"]
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        mod_m, mod_p = _load_emitted_module(emitted["code"], preprocess_py, tdir)
        torch.manual_seed(42)
        net = mod_m.LayerLabModel()
        net.eval()

        if weights_bytes:
            sd = st_loads(weights_bytes)
            net.load_state_dict(sd, strict=False)
        elif run and run.get("artifact_dir"):
            ckpt = Path(run["artifact_dir"]) / "model_best.safetensors"
            if ckpt.exists():
                from safetensors.torch import load_file as st_load_file

                net.load_state_dict(st_load_file(str(ckpt), device="cpu"), strict=False)

        if weights_bytes is None:
            weights_bytes = st_saves({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()})

        inputs_dict, _ = mod_p.make_synthetic_batch(batch_size=2, seed=42)
        input_names = [inp["arg_name"] for inp in ir.get("inputs", [])] or list(inputs_dict.keys())
        args_tuple = tuple(inputs_dict[k] for k in input_names if k in inputs_dict) or tuple(inputs_dict.values())
        output_names = [f"output_{i}" for i in range(max(len(ir.get("outputs", [])), 1))]

        buf = io.BytesIO()
        torch.onnx.export(
            net,
            args_tuple,
            buf,
            opset_version=opset_version,
            dynamo=False,
            input_names=input_names[: len(args_tuple)],
            output_names=output_names,
            do_constant_folding=True,
        )
        onnx_bytes = buf.getvalue()
        model_proto = onnx.load_from_string(onnx_bytes)
        onnx.checker.check_model(model_proto)

        onnx_out_shapes: list[list[int]] = []
        for out_val in model_proto.graph.output:
            dims = [int(d.dim_value) for d in out_val.type.tensor_type.shape.dim]
            onnx_out_shapes.append(dims)

        expected_shapes = []
        for o in ir.get("outputs", []):
            sp = o.get("spec")
            if sp and sp.get("dims"):
                expected_shapes.append([2 if i == 0 else (dim_as_int(d) or 0) for i, d in enumerate(sp["dims"])])

        shape_matched = True
        for i, exp in enumerate(expected_shapes):
            if i < len(onnx_out_shapes):
                act = onnx_out_shapes[i]
                if len(act) != len(exp) or any(e > 0 and a > 0 and e != a for e, a in zip(exp[1:], act[1:], strict=False)):
                    shape_matched = False

        return {
            "onnx_bytes": onnx_bytes,
            "weights_bytes": weights_bytes,
            "opset_version": opset_version,
            "input_names": input_names[: len(args_tuple)],
            "output_shapes": onnx_out_shapes,
            "shape_matched": shape_matched,
            "checker_passed": True,
        }


def init_weights_safetensors(model_code: str, preprocess_py: str, run: dict[str, Any] | None = None) -> bytes:
    """Instantiate LayerLabModel in clean temp dir and serialize weights as safetensors."""
    import torch
    from safetensors.torch import save as st_saves

    with tempfile.TemporaryDirectory() as tmp:
        mod_m, _ = _load_emitted_module(model_code, preprocess_py, Path(tmp))
        torch.manual_seed(42)
        net = mod_m.LayerLabModel()
        if run and run.get("artifact_dir"):
            ckpt = Path(run["artifact_dir"]) / "model_best.safetensors"
            if ckpt.exists():
                from safetensors.torch import load_file as st_load_file

                net.load_state_dict(st_load_file(str(ckpt), device="cpu"), strict=False)
        return st_saves({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()})


def build_hf_folder_files(
    project: dict[str, Any],
    ir: dict[str, Any],
    emitted_code: str,
    weights_bytes: bytes,
    imp_prov: dict[str, Any] | None = None,
) -> dict[str, bytes]:
    """Emit HuggingFace Hub-compatible folder layout (config.json, modeling_layerlab.py, model.safetensors) (FR-M13-04)."""
    tc = project.get("task_card") or {}
    dd = project.get("dataset_draft") or {}
    num_labels = int(tc.get("num_classes") or dd.get("num_classes") or 10)
    in_spec = ir["inputs"][0]["spec"] if ir.get("inputs") and ir["inputs"][0].get("spec") else None
    in_shape = [1 if i == 0 else (dim_as_int(d) or 48) for i, d in enumerate(in_spec["dims"])] if in_spec else [1, 3, 48, 48]

    hf_config = {
        "architectures": ["LayerLabPreTrainedModel"],
        "model_type": "layerlab_custom",
        "auto_map": {
            "AutoConfig": "configuration_layerlab.LayerLabConfig",
            "AutoModel": "modeling_layerlab.LayerLabPreTrainedModel",
        },
        "project_id": project["id"],
        "project_name": project.get("name", "LayerLab Architecture"),
        "task": tc.get("task", "image_classification"),
        "modality": tc.get("modality", "image"),
        "num_labels": num_labels,
        "input_layout": in_spec["layout"] if in_spec else "NCHW",
        "input_shape": in_shape,
        "total_params": ir["total_params"],
        "license": (imp_prov or {}).get("license", "apache-2.0"),
        "source_model_id": (imp_prov or {}).get("model_id"),
        "layerlab_catalog_version": "1.0.0",
    }

    emitted_body = emitted_code.replace("from __future__ import annotations\n", "")
    modeling_src = f'''"""HuggingFace-compatible LayerLab PreTrained wrapper (supports standalone from_pretrained)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file

{emitted_body}


class LayerLabPreTrainedModel(nn.Module):
    """Standalone HF-folder loader (works with LayerLabPreTrainedModel.from_pretrained(dir))."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.config = config or {{}}
        self.backbone = LayerLabModel()

    def forward(self, *args: torch.Tensor, **kwargs: torch.Tensor):
        return self.backbone(*args, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **kwargs: Any) -> "LayerLabPreTrainedModel":
        folder = Path(pretrained_model_name_or_path)
        cfg_path = folder / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {{}}
        instance = cls(config=cfg)
        st_path = folder / "model.safetensors"
        if st_path.exists():
            sd = load_file(str(st_path), device="cpu")
            instance.backbone.load_state_dict(sd, strict=False)
        instance.eval()
        return instance
'''

    hf_readme = (
        f"---\n"
        f"library_name: layerlab\n"
        f"license: {(imp_prov or {}).get('license', 'apache-2.0')}\n"
        f"tags:\n"
        f"  - layerlab\n"
        f"  - {tc.get('task', 'neural-architecture')}\n"
        f"---\n\n"
        f"# {project.get('name', 'LayerLab Model')} (HF Folder Export)\n\n"
        f"Load locally in Python without network access:\n\n"
        f"```python\n"
        f"from modeling_layerlab import LayerLabPreTrainedModel\n"
        f"model = LayerLabPreTrainedModel.from_pretrained('.')\n"
        f"```\n"
    )

    return {
        "export/hf/config.json": json.dumps(hf_config, indent=2, sort_keys=True).encode("utf-8"),
        "export/hf/modeling_layerlab.py": modeling_src.encode("utf-8"),
        "export/hf/model.safetensors": weights_bytes,
        "export/hf/README.md": hf_readme.encode("utf-8"),
    }


def build_static_html_snapshot(
    project: dict[str, Any],
    ladder: dict[str, Any] | None = None,
    run: dict[str, Any] | None = None,
    dataset: dict[str, Any] | None = None,
) -> str:
    """Build zero-dependency offline static HTML snapshot of the architecture + run metrics (FR-M13-07)."""
    graph = project["graph"]
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])
    eval_nodes = ((ladder or {}).get("l1") or {}).get("eval", {}).get("nodes", {})

    # Normalize coordinates into SVG viewport
    xs = [float((n.get("position") or {}).get("x", i * 180)) for i, n in enumerate(nodes)] or [0.0]
    ys = [float((n.get("position") or {}).get("y", 0)) for n in nodes] or [0.0]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    pad = 90.0
    svg_w = max(900.0, (max_x - min_x) + 280.0)
    svg_h = max(360.0, (max_y - min_y) + 220.0)

    node_coords: dict[str, tuple[float, float]] = {}
    for idx, n in enumerate(nodes):
        pos = n.get("position") or {}
        nx = float(pos.get("x", idx * 180)) - min_x + pad
        ny = float(pos.get("y", 0)) - min_y + pad
        node_coords[n["id"]] = (nx, ny)

    edge_svg: list[str] = []
    for e in edges:
        p1 = node_coords.get(e["from_node"])
        p2 = node_coords.get(e["to_node"])
        if not p1 or not p2:
            continue
        x1, y1 = p1[0] + 150, p1[1] + 24
        x2, y2 = p2[0], p2[1] + 24
        cx = (x1 + x2) / 2.0
        edge_svg.append(
            f'<path d="M {x1:.1f} {y1:.1f} C {cx:.1f} {y1:.1f}, {cx:.1f} {y2:.1f}, {x2:.1f} {y2:.1f}" '
            f'fill="none" stroke="#2DD4BF" stroke-width="1.8" opacity="0.7" />'
        )

    node_svg: list[str] = []
    table_rows: list[str] = []
    for idx, n in enumerate(nodes):
        nid = n["id"]
        nx, ny = node_coords[nid]
        ev = eval_nodes.get(nid, {})
        outs = ev.get("outputs", {})
        first_out = next(iter(outs.values()), None) if isinstance(outs, dict) else None
        out_str = format_shape(first_out["dims"]) if first_out and first_out.get("dims") else "—"
        status = ev.get("status", "valid")
        stroke = "#3DDC97" if status == "valid" else ("#FF5C5C" if status == "error" else "#FFC53D")
        label = html.escape(str(n.get("label") or n["catalog_id"]))
        cid = html.escape(str(n["catalog_id"]))
        params = int(ev.get("params_count", 0))
        node_svg.append(
            f'<g transform="translate({nx:.1f},{ny:.1f})">'
            f'<rect width="150" height="48" rx="8" fill="#171B24" stroke="{stroke}" stroke-width="1.5"/>'
            f'<text x="10" y="19" fill="#EDF0F5" font-size="11" font-weight="600">{label[:20]}</text>'
            f'<text x="10" y="36" fill="#22D3EE" font-size="10" font-family="monospace">{html.escape(out_str[:22])}</text>'
            f"</g>"
        )
        table_rows.append(
            f"<tr data-q=\"{label.lower()} {cid.lower()} {html.escape(nid.lower())}\">"
            f"<td>{idx + 1}</td>"
            f"<td><code>{html.escape(nid)}</code></td>"
            f"<td><strong>{label}</strong><br><small>{cid}</small></td>"
            f"<td><code>{html.escape(out_str)}</code></td>"
            f"<td>{params:,}</td>"
            f"<td style=\"color:{stroke}\">{html.escape(status.upper())}</td>"
            f"</tr>"
        )

    eval_rep = (run or {}).get("eval_report") or {}
    run_block = "<p>No training run attached.</p>"
    if run:
        run_block = (
            f"<ul>"
            f"<li><strong>Run ID:</strong> <code>{html.escape(str(run.get('id', '')))}</code> ({html.escape(str(run.get('status', '')))})</li>"
            f"<li><strong>Accuracy / Metric:</strong> {html.escape(str(eval_rep.get('accuracy', eval_rep.get('rmse', 'N/A'))))}</li>"
            f"<li><strong>Macro F1:</strong> {html.escape(str(eval_rep.get('macro_f1', 'N/A')))}</li>"
            f"<li><strong>ECE:</strong> {html.escape(str(eval_rep.get('ece', 'N/A')))}</li>"
            f"</ul>"
        )

    proj_name = html.escape(str(project.get("name", "LayerLab Architecture")))
    ds_name = html.escape(str((dataset or {}).get("name") or (project.get("dataset_draft") or {}).get("name", "Draft Contract")))
    tier = html.escape(str((ladder or {}).get("highest_passed_tier", "L1")))
    total_params = (((ladder or {}).get("l1") or {}).get("eval") or {}).get("total_params", 0)
    total_flops = (((ladder or {}).get("l1") or {}).get("eval") or {}).get("total_flops", 0)

    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{proj_name} — LayerLab Offline Snapshot</title>
<style>
  body {{ margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif; background: #0A0C10; color: #EDF0F5; line-height: 1.5; }}
  header {{ padding: 18px 24px; background: #11141B; border-bottom: 1px solid #2A3140; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .badge {{ padding: 4px 10px; border-radius: 99px; background: #171B24; border: 1px solid #2A3140; font-size: 12px; }}
  main {{ max-width: 1280px; margin: 0 auto; padding: 20px 24px; display: grid; gap: 18px; }}
  section {{ background: #11141B; border: 1px solid #2A3140; border-radius: 12px; padding: 16px; }}
  .svg-wrap {{ overflow: auto; background: #0A0C10; border-radius: 8px; border: 1px solid #2A3140; padding: 8px; }}
  input[type=search] {{ width: 100%; max-width: 340px; padding: 7px 10px; border-radius: 6px; border: 1px solid #2A3140; background: #0A0C10; color: #EDF0F5; margin-bottom: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid #222938; }}
  code {{ font-family: ui-monospace, monospace; color: #22D3EE; }}
</style>
</head>
<body>
<header>
  <div>
    <h1 style="margin:0;font-size:18px;">{proj_name}</h1>
    <div style="font-size:12px;color:#A3ACBD;">Static Offline LayerLab Snapshot · Dataset: {ds_name}</div>
  </div>
  <div class="badges">
    <span class="badge">Nodes: {len(nodes)} · Edges: {len(edges)}</span>
    <span class="badge">Params: {int(total_params):,}</span>
    <span class="badge">FLOPs: {int(total_flops):,}</span>
    <span class="badge" style="color:#3DDC97;">Validated: {tier}</span>
  </div>
</header>
<main>
  <section>
    <h2 style="margin:0 0 10px 0;font-size:15px;">Architecture DAG</h2>
    <div class="svg-wrap">
      <svg width="{svg_w:.0f}" height="{svg_h:.0f}" viewBox="0 0 {svg_w:.0f} {svg_h:.0f}" role="img" aria-label="Architecture diagram">
        {"".join(edge_svg)}
        {"".join(node_svg)}
      </svg>
    </div>
  </section>
  <section>
    <h2 style="margin:0 0 10px 0;font-size:15px;">Selected Run Summary</h2>
    {run_block}
  </section>
  <section>
    <h2 style="margin:0 0 10px 0;font-size:15px;">Layer Specifications</h2>
    <input type="search" id="filter" placeholder="Filter layers by name, catalog ID, or node ID..." />
    <table>
      <thead><tr><th>#</th><th>Node ID</th><th>Layer</th><th>Output Shape</th><th>Params</th><th>Status</th></tr></thead>
      <tbody id="rows">{"".join(table_rows)}</tbody>
    </table>
  </section>
</main>
<script>
  const inp = document.getElementById("filter");
  const rows = Array.from(document.querySelectorAll("#rows tr"));
  inp.addEventListener("input", () => {{
    const q = inp.value.trim().toLowerCase();
    for (const r of rows) r.style.display = !q || (r.dataset.q || "").includes(q) ? "" : "none";
  }});
</script>
</body>
</html>
'''
