from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .codegen import emit_preprocess_module, emit_pytorch_module, emit_train_module
from .diagnostics import collect_diagnostics
from .exporter_ext import (
    build_hf_folder_files,
    build_static_html_snapshot,
    export_onnx_and_weights,
    init_weights_safetensors,
)
from .validation import run_validation_ladder


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _format_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M ({n:,})"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K ({n:,})"
    return f"{n:,}"


def build_export_bundle(
    project: dict[str, Any],
    seed: int = 42,
    run: dict[str, Any] | None = None,
    dataset: dict[str, Any] | None = None,
    lora_config: dict[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Build deterministic Export Bundle v1 ZIP archive after passing L1-L5 validation gate (FR-M13-01 / FR-M07-08 / FR-M06-08)."""
    graph = project["graph"]
    task_card = project.get("task_card")
    dataset_draft = project.get("dataset_draft")
    project_name = project.get("name", "LayerLab Architecture")
    prep_contract = (dataset or {}).get("preprocess")
    imp_prov = project.get("import_provenance") or {}
    eff_lora = lora_config or ((run or {}).get("config") or {}).get("lora")
    lora_on = bool(eff_lora and eff_lora.get("enabled"))
    merge_on_export = bool((eff_lora or {}).get("merge_on_export", True))

    ladder = run_validation_ladder(
        graph,
        task_card,
        dataset_draft=dataset_draft,
        max_tier="L5",
        preprocess_contract=prep_contract,
        lora_config=eff_lora if lora_on else None,
    )
    if not ladder["passed"]:
        raise ValueError(
            f"Export blocked by Validation Ladder (highest passed: {ladder['highest_passed_tier']}). "
            f"Ensure L1-L5 validation passes before exporting."
        )

    # Emit standalone clean model if merged, otherwise adapter-aware module
    emitted = emit_pytorch_module(
        graph,
        task_card=task_card,
        class_name="LayerLabModel",
        project_name=project_name,
        eval_res=ladder["l1"]["eval"],
        lora_config=None if (lora_on and merge_on_export) else (eff_lora if lora_on else None),
    )
    ir = emitted["ir"]
    preprocess_py = emit_preprocess_module(dataset_draft, task_card, ir, preprocess_contract=prep_contract)
    train_py = emit_train_module(task_card, ir)

    diag = collect_diagnostics()
    torch_ver = diag["packages"].get("torch") or "2.15.0"
    requirements_txt = f"torch=={torch_ver}\npillow>=11.0.0\nsafetensors>=0.5.0\nnumpy>=2.0.0\n"
    requirements_lock = (
        f"# LayerLab Export Bundle Lock\n"
        f"# Python {diag['python']} on {diag['os']}\n"
        f"torch=={torch_ver}\n"
        f"pillow>=11.0.0\n"
        f"safetensors>=0.5.0\n"
        f"numpy>=2.0.0\n"
    )

    config_json = json.dumps(
        {
            "project_id": project["id"],
            "project_name": project_name,
            "version_id": project.get("current_version_id"),
            "catalog_version": "1.0.0",
            "task_card": task_card,
            "dataset_draft": dataset_draft,
            "ir_summary": {
                "node_count": len(ir["nodes"]),
                "inputs": ir["inputs"],
                "outputs": ir["outputs"],
                "total_params": ir["total_params"],
                "total_flops": ir["total_flops"],
            },
        },
        indent=2,
        sort_keys=True,
    )

    layerlab_json = json.dumps(
        {
            "schema_version": 1,
            "id": project["id"],
            "name": project_name,
            "catalog_version": "1.0.0",
            "dataset_draft": dataset_draft,
            "task_card": task_card,
            "graph": graph,
            "created_at": project.get("created_at", datetime.now(UTC).isoformat()),
            "updated_at": project.get("updated_at", datetime.now(UTC).isoformat()),
        },
        indent=2,
    )

    task_name = (task_card or {}).get("task", "custom_task")
    modality = (task_card or {}).get("modality", "tensor")
    losses = ", ".join((task_card or {}).get("losses", ["cross_entropy"]))
    metrics = ", ".join((task_card or {}).get("metrics", ["accuracy"]))
    in_desc = ", ".join(
        f"`{inp['arg_name']}` ({inp['spec']['layout']} {inp['spec']['dims']})"
        for inp in ir["inputs"]
        if inp.get("spec")
    ) or "tensor input"
    out_desc = ", ".join(
        f"`{out['var_name']}` ({out['spec']['layout']} {out['spec']['dims']})"
        for out in ir["outputs"]
        if out.get("spec")
    ) or "logits"

    readme_md = (
        f"# {project_name}\n\n"
        f"Exported from **LayerLab** (catalog `v1.0.0`, L1–L5 validated).\n\n"
        f"## Quickstart\n\n"
        f"```bash\n"
        f"pip install -r requirements.txt\n"
        f"python train.py\n"
        f"```\n\n"
        f"## Files\n\n"
        f"- `model.py`: Deterministic PyTorch `nn.Module` (`LayerLabModel`)\n"
        f"- `preprocess.py`: Versioned preprocessing contract matching the Dataset Draft\n"
        f"- `train.py`: One-step training smoke harness using `model.py` and `preprocess.py`\n"
        f"- `config.json`: Architecture config, Task Card, and IR summary\n"
        f"- `manifest.json`: SHA-256 hashes, versions, seeds, and host diagnostics\n"
        f"- `report/validation_report.json`: L1–L5 validation artifacts\n"
    )

    eval_summary = ""
    if run and run.get("eval_report"):
        ev_rep = run["eval_report"]
        if ev_rep.get("task_type") == "classification":
            eval_summary = f"- **Validation Accuracy:** {ev_rep['accuracy']:.4f} | **Macro F1:** {ev_rep['macro_f1']:.4f} | **ECE:** {ev_rep['ece']:.4f}\n"
        else:
            eval_summary = f"- **Validation RMSE:** {ev_rep.get('rmse', 0.0):.4f} | **MAE:** {ev_rep.get('mae', 0.0):.4f} | **R2:** {ev_rep.get('r2', 0.0):.4f}\n"

    trained_status = (
        f"Includes trained `weights/model.safetensors` from run `{run['id']}` (test_eval_count={run.get('test_eval_count', 0)})."
        if run and (Path(run["artifact_dir"]) / "model_best.safetensors").exists()
        else "Untrained random initialization; train on verified domain splits before deployment and audit class balance and calibration."
    )

    prov_section = ""
    if imp_prov:
        rt = imp_prov.get("roundtrip_report") or {}
        rt_str = (
            f"Passed (`max_abs_diff={rt.get('max_abs_diff'):.2e}` <= `1e-4`)"
            if rt.get("passed")
            else ("Not claimed / Failed" if rt.get("attempted") else "Not run")
        )
        prov_section = (
            f"\n## Pretrained Provenance & License (FR-M08-10)\n\n"
            f"- **Source Model:** `{imp_prov.get('model_id', 'unknown')}` ({imp_prov.get('source_format', 'unknown')})\n"
            f"- **Fidelity Tier:** `{imp_prov.get('fidelity_tier', 'unknown')}`\n"
            f"- **License:** `{imp_prov.get('license', 'Unknown')}`\n"
            f"- **Round-Trip Proof:** {rt_str}\n"
        )
    if lora_on:
        prov_section += (
            f"\n## PEFT / LoRA Configuration\n\n"
            f"- **Rank (r):** `{eff_lora.get('rank', 8)}` | **Alpha:** `{eff_lora.get('alpha', 16)}` | **Merge on Export:** `{merge_on_export}`\n"
            f"- **Targets:** `{', '.join(eff_lora.get('target_modules', ['linear', 'attention']))}`\n"
        )

    model_card_md = (
        f"# Model Card: {project_name}\n\n"
        f"## Overview\n\n"
        f"- **Architecture Class:** `LayerLabModel`\n"
        f"- **Task / Modality:** `{task_name}` (`{modality}`)\n"
        f"- **Validation Gate:** Passed `{ladder['highest_passed_tier']}` on runtime `{ladder['l3']['runtime']}`\n"
        f"- **Parameters:** {_format_params(ir['total_params'])}\n"
        f"- **Estimated FLOPs:** {_format_params(ir['total_flops'])}\n"
        f"{eval_summary}"
        f"{prov_section}\n"
        f"## Inputs & Outputs\n\n"
        f"- **Inputs:** {in_desc}\n"
        f"- **Outputs:** {out_desc}\n\n"
        f"## Training & Evaluation Contract\n\n"
        f"- **Losses:** {losses}\n"
        f"- **Metrics:** {metrics}\n"
        f"- **Dataset Source:** {(dataset or {}).get('name') or (dataset_draft or {}).get('name', 'Draft specification')}\n\n"
        f"## Intended Use & Limitations\n\n"
        f"Intended for local research and reproducible training workflows built in LayerLab. "
        f"{trained_status}\n"
    )

    validation_report_json = json.dumps(
        {
            "graph_hash": ladder["graph_hash"],
            "highest_passed_tier": ladder["highest_passed_tier"],
            "l1": {"passed": ladder["l1"]["passed"], "total_params": ir["total_params"], "total_flops": ir["total_flops"]},
            "l2": ladder["l2"],
            "l3": {k: v for k, v in (ladder["l3"] or {}).items() if k != "instantiated"},
            "l4": ladder["l4"],
            "l5": {k: v for k, v in (ladder["l5"] or {}).items() if k != "node_stats"},
        },
        indent=2,
    )

    raw_files: dict[str, bytes] = {
        "export/model.py": emitted["code"].encode("utf-8"),
        "export/preprocess.py": preprocess_py.encode("utf-8"),
        "export/train.py": train_py.encode("utf-8"),
        "export/config.json": config_json.encode("utf-8"),
        "export/requirements.txt": requirements_txt.encode("utf-8"),
        "export/requirements.lock": requirements_lock.encode("utf-8"),
        "export/README.md": readme_md.encode("utf-8"),
        "export/MODEL_CARD.md": model_card_md.encode("utf-8"),
        "export/graph.layerlab.json": layerlab_json.encode("utf-8"),
        "export/report/validation_report.json": validation_report_json.encode("utf-8"),
    }

    if run:
        ckpt_path = Path(run["artifact_dir"]) / "model_best.safetensors"
        merged_path = Path(run["artifact_dir"]) / "model_merged.safetensors"
        adapter_path = Path(run["artifact_dir"]) / "adapter_model.safetensors"
        adapter_cfg_path = Path(run["artifact_dir"]) / "adapter_config.json"
        if lora_on and merge_on_export and merged_path.exists():
            # Pack merged weights so standalone LayerLabModel loads merged base weights directly
            import tempfile

            import torch
            from safetensors.torch import load_file as st_load
            from safetensors.torch import save_file as st_save
            msd = st_load(str(merged_path), device="cpu")
            packed: dict[str, torch.Tensor] = {}
            attn_groups: dict[str, dict[str, torch.Tensor]] = {}
            for k, v in msd.items():
                if ".lora_A" in k or ".lora_B" in k or ".lora_bias" in k:
                    continue
                if ".q_proj.base." in k or ".k_proj." in k or ".v_proj.base." in k or ".out_proj.base." in k:
                    attr = k.split(".")[0]
                    sub = ".".join(k.split(".")[1:])
                    attn_groups.setdefault(attr, {})[sub] = v
                elif ".base." in k:
                    packed[k.replace(".base.", ".")] = v
                else:
                    packed[k] = v
            for attr, grp in attn_groups.items():
                if "q_proj.base.weight" in grp and "k_proj.weight" in grp and "v_proj.base.weight" in grp:
                    packed[f"{attr}.mha.in_proj_weight"] = torch.cat(
                        [grp["q_proj.base.weight"], grp["k_proj.weight"], grp["v_proj.base.weight"]], dim=0
                    ).contiguous()
                if "q_proj.base.bias" in grp and "k_proj.bias" in grp and "v_proj.base.bias" in grp:
                    packed[f"{attr}.mha.in_proj_bias"] = torch.cat(
                        [grp["q_proj.base.bias"], grp["k_proj.bias"], grp["v_proj.base.bias"]], dim=0
                    ).contiguous()
                if "out_proj.base.weight" in grp:
                    packed[f"{attr}.mha.out_proj.weight"] = grp["out_proj.base.weight"].contiguous()
                if "out_proj.base.bias" in grp:
                    packed[f"{attr}.mha.out_proj.bias"] = grp["out_proj.base.bias"].contiguous()
            with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
                tmp_st = Path(tf.name)
            try:
                st_save(packed, str(tmp_st))
                raw_files["export/weights/model.safetensors"] = tmp_st.read_bytes()
            finally:
                tmp_st.unlink(missing_ok=True)
        elif ckpt_path.exists():
            raw_files["export/weights/model.safetensors"] = ckpt_path.read_bytes()
        if lora_on and adapter_path.exists():
            raw_files["export/adapter/adapter_model.safetensors"] = adapter_path.read_bytes()
            if adapter_cfg_path.exists():
                raw_files["export/adapter/adapter_config.json"] = adapter_cfg_path.read_bytes()
        if run.get("eval_report"):
            raw_files["export/report/evaluation_report.json"] = json.dumps(run["eval_report"], indent=2).encode("utf-8")

    # P7: Export ONNX (FR-M06-05 / FR-M13-03), HF Folder (FR-M13-04), and Static HTML Snapshot (FR-M13-07)
    existing_weights = raw_files.get("export/weights/model.safetensors")
    onnx_meta: dict[str, Any] = {"exported": False}
    try:
        onnx_res = export_onnx_and_weights(
            project,
            ladder=ladder,
            emitted=emitted,
            preprocess_py=preprocess_py,
            run=run,
            weights_bytes=existing_weights,
            opset_version=17,
        )
        raw_files["export/onnx/model.onnx"] = onnx_res["onnx_bytes"]
        existing_weights = onnx_res["weights_bytes"]
        onnx_meta = {
            "exported": True,
            "opset_version": onnx_res["opset_version"],
            "checker_passed": onnx_res["checker_passed"],
            "shape_matched": onnx_res["shape_matched"],
            "output_shapes": onnx_res["output_shapes"],
        }
    except (RuntimeError, ValueError, OSError, ImportError) as exc:
        onnx_meta = {"exported": False, "error": str(exc)}
        if existing_weights is None:
            try:
                existing_weights = init_weights_safetensors(emitted["code"], preprocess_py, run=run)
            except (RuntimeError, ValueError, OSError, ImportError):
                existing_weights = None

    if existing_weights is not None:
        hf_files = build_hf_folder_files(
            project,
            ir=ir,
            emitted_code=emitted["code"],
            weights_bytes=existing_weights,
            imp_prov=imp_prov,
        )
        raw_files.update(hf_files)

    raw_files["export/snapshot.html"] = build_static_html_snapshot(
        project,
        ladder=ladder,
        run=run,
        dataset=dataset,
    ).encode("utf-8")

    manifest = {
        "bundle_version": "1.0.0",
        "project_id": project["id"],
        "project_name": project_name,
        "graph_hash": ladder["graph_hash"],
        "validation_tier": ladder["highest_passed_tier"],
        "dataset_snapshot_hash": dataset.get("snapshot_hash") if dataset else None,
        "run_id": run["id"] if run else None,
        "test_eval_count": run.get("test_eval_count", 0) if run else 0,
        "seed": seed,
        "lora_enabled": lora_on,
        "lora_merged": lora_on and merge_on_export,
        "onnx": onnx_meta,
        "hf_exported": existing_weights is not None,
        "html_snapshot": "export/snapshot.html",
        "source_provenance": {
            "model_id": imp_prov.get("model_id"),
            "source_format": imp_prov.get("source_format"),
            "fidelity_tier": imp_prov.get("fidelity_tier"),
            "license": imp_prov.get("license"),
            "roundtrip_claimed": imp_prov.get("roundtrip_claimed", False),
        } if imp_prov else None,
        "generated_at": datetime.now(UTC).isoformat(),
        "hardware": {
            "os": diag["os"],
            "python": diag["python"],
            "cpu_count": diag["cpu_count"],
            "gpus": diag["gpus"],
        },
        "files_sha256": {path: _sha256_bytes(content) for path, content in sorted(raw_files.items())},
    }
    raw_files["export/manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, data in sorted(raw_files.items()):
            info = zipfile.ZipInfo(filename=path, date_time=(2026, 1, 1, 0, 0, 0))
            zf.writestr(info, data)
    return buf.getvalue(), manifest


def build_project_onnx_export(
    project: dict[str, Any],
    run: dict[str, Any] | None = None,
    dataset: dict[str, Any] | None = None,
    opset_version: int = 17,
) -> dict[str, Any]:
    """Gate with L1-L5 then emit and verify pinned ONNX artifact (FR-M06-05 / FR-M13-03)."""
    prep_contract = (dataset or {}).get("preprocess")
    ladder = run_validation_ladder(
        project["graph"],
        project.get("task_card"),
        dataset_draft=project.get("dataset_draft"),
        max_tier="L5",
        preprocess_contract=prep_contract,
    )
    if not ladder["passed"]:
        raise ValueError(f"ONNX export blocked at {ladder['highest_passed_tier']}")
    emitted = emit_pytorch_module(
        project["graph"],
        task_card=project.get("task_card"),
        project_name=project.get("name", "LayerLab Architecture"),
        eval_res=ladder["l1"]["eval"],
    )
    preprocess_py = emit_preprocess_module(
        project.get("dataset_draft"),
        project.get("task_card"),
        emitted["ir"],
        preprocess_contract=prep_contract,
    )
    return export_onnx_and_weights(
        project,
        ladder=ladder,
        emitted=emitted,
        preprocess_py=preprocess_py,
        run=run,
        opset_version=opset_version,
    )


def build_project_html_snapshot(
    project: dict[str, Any],
    run: dict[str, Any] | None = None,
    dataset: dict[str, Any] | None = None,
) -> str:
    """Build static offline HTML snapshot from L1 static analysis + optional run metrics (FR-M13-07)."""
    ladder = run_validation_ladder(
        project["graph"],
        project.get("task_card"),
        dataset_draft=project.get("dataset_draft"),
        max_tier="L1",
    )
    return build_static_html_snapshot(project, ladder=ladder, run=run, dataset=dataset)
