from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from .baselines import suggest_baselines
from .codegen import (
    compute_unified_diff,
    emit_preprocess_module,
    emit_pytorch_module,
    emit_train_module,
)
from .datasets import (
    bind_dataset_to_project,
    create_sample_dataset,
    get_dataset_media_bytes,
    get_dataset_preview,
    ingest_local_dataset,
    ingest_uploaded_dataset,
    reprofile_dataset,
)
from .db import ProjectDatabase
from .diagnostics import collect_diagnostics
from .engine import default_catalog, solve_output_shape
from .exporter import build_export_bundle
from .importer import (
    ImportSecurityError,
    ModelCacheManager,
    analyze_edit_impact,
    apply_finetune_preset,
    detect_and_adapt_head,
    import_hf_bundle_files,
    import_keras_archive,
    import_onnx_bytes,
    import_torch_checkpoint_bytes,
    import_zoo_model,
    inspect_checkpoint_security,
    structure_and_layout_graph,
)
from .models import (
    BindDatasetRequest,
    CacheSettingsRequest,
    CodeDiffRequest,
    CodeEmitRequest,
    DatasetDraftModel,
    DatasetUpdateRequest,
    DraftAutosaveRequest,
    EditImpactRequest,
    GhostCommitRequest,
    GhostSuggestRequest,
    GraphDocumentModel,
    HeadAdaptRequest,
    ImportZooRequest,
    InverseSolveRequestModel,
    LayerLabProjectFile,
    LocalDatasetRequest,
    PresetsApplyRequest,
    ProjectCreateRequest,
    ProjectUpdateRequest,
    PropagationProbeRequest,
    ReprofileDatasetRequest,
    SampleDatasetRequest,
    StartRunRequest,
    TestBenchCorrectionRequest,
    TestBenchQuickRequest,
    ValidateRequest,
    VersionSnapshotRequest,
    VramEstimateRequest,
)
from .propagation import probe_forward_backward
from .suggestions import commit_ghost_chain, suggest_ghosts
from .templates import TEMPLATES, build_task_card
from .testbench import run_testbench_batch, run_testbench_quick_sample
from .training import RunManager, estimate_vram_mb
from .validation import (
    run_l1_validation,
    run_l2_validation,
    run_l3_validation,
    run_validation_ladder,
)

app = FastAPI(
    title="LayerLab API",
    version="0.3.0",
    description="Local-first visual neural-architecture studio API (P0+P1+P2+P3)",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = ProjectDatabase()
run_manager = RunManager(db)
model_cache = ModelCacheManager(db.db_path.parent)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "0.1.0", "catalog_version": default_catalog.version}


@app.get("/api/diagnostics")
def diagnostics() -> dict:
    return collect_diagnostics()


@app.get("/api/auth/me")
def auth_me() -> dict:
    return db.get_local_user()


@app.get("/api/catalog")
def get_catalog() -> dict:
    return {"catalog_version": default_catalog.version, "layers": default_catalog.layers}


@app.get("/api/templates")
def get_templates() -> list[dict]:
    return [
        {
            "id": t["id"],
            "name": t["name"],
            "description": t["description"],
            "dataset_draft": t["dataset_draft"],
            "task_card": build_task_card(t["dataset_draft"]),
            "node_count": len(t["graph"]["nodes"]),
        }
        for t in TEMPLATES.values()
    ]


@app.get("/api/projects")
def list_projects() -> list[dict]:
    return db.list_projects()


@app.post("/api/projects")
def create_project(req: ProjectCreateRequest) -> dict:
    return db.create_project(
        name=req.name,
        template_id=req.template_id,
        dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else None,
    )


@app.get("/api/projects/{project_id}")
def get_project(project_id: str) -> dict:
    proj = db.get_project(project_id)
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return proj


@app.patch("/api/projects/{project_id}")
def update_project(project_id: str, req: ProjectUpdateRequest) -> dict:
    proj = db.update_project(
        project_id,
        name=req.name,
        dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else None,
    )
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return proj


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str) -> dict[str, bool]:
    ok = db.delete_project(project_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Project not found")
    return {"deleted": True}


@app.get("/api/projects/{project_id}/export")
def export_project(project_id: str) -> dict:
    payload = db.export_layerlab_file(project_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return payload


@app.post("/api/projects/import")
def import_project(file: LayerLabProjectFile) -> dict:
    try:
        return db.import_layerlab_file(file.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc



@app.post("/api/projects/{project_id}/versions")
def create_snapshot(project_id: str, req: VersionSnapshotRequest) -> dict:
    proj = db.create_snapshot(
        project_id,
        graph=req.graph.model_dump(),
        note=req.note,
        dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else None,
    )
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return proj


@app.put("/api/graphs/{version_id}/draft")
def autosave_draft(version_id: str, req: DraftAutosaveRequest) -> dict:
    res = db.autosave_draft(
        version_id,
        graph=req.graph.model_dump(),
        dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else None,
    )
    if res is None:
        raise HTTPException(status_code=404, detail="Project version not found")
    return res


@app.post("/api/datasets/draft")
def derive_task_card(draft: DatasetDraftModel) -> dict:
    d = draft.model_dump()
    return {"dataset_draft": d, "task_card": build_task_card(d)}


@app.post("/api/graph/auto-layout")
def auto_layout_graph(graph: GraphDocumentModel, collapse_large: bool = True, max_cols: int = 6) -> dict:
    return structure_and_layout_graph(
        graph.model_dump(),
        max_cols=max(2, min(int(max_cols), 12)),
        collapse_large=collapse_large,
    )


@app.post("/api/validate/l1")
def validate_l1(req: ValidateRequest) -> dict:
    rep = run_l1_validation(req.graph.model_dump(), req.task_card.model_dump() if req.task_card else None)
    if req.version_id:
        db.save_validation_report(req.version_id, "L1", rep["graph_hash"], rep)
    return rep


@app.post("/api/validate/l2")
def validate_l2(req: ValidateRequest) -> dict:
    rep = run_l2_validation(
        req.graph.model_dump(),
        req.task_card.model_dump() if req.task_card else None,
        dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else None,
        lora_config=req.lora_config.model_dump() if req.lora_config else None,
    )
    out = {
        "tier": "L2",
        "graph_hash": rep["graph_hash"],
        "passed": rep["passed"],
        "duration_ms": rep["duration_ms"],
        "ast_stats": rep["ast_stats"],
        "errors": rep["errors"],
    }
    if req.version_id:
        db.save_validation_report(req.version_id, "L2", rep["graph_hash"], out)
    return out


@app.post("/api/validate/l3")
def validate_l3(req: ValidateRequest) -> dict:
    rep = run_l3_validation(
        req.graph.model_dump(),
        req.task_card.model_dump() if req.task_card else None,
        dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else None,
    )
    if req.version_id:
        db.save_validation_report(req.version_id, "L3", rep["graph_hash"], rep)
    return rep


@app.post("/api/validate/ladder")
def validate_ladder(req: ValidateRequest) -> dict:
    prep_contract = None
    if req.project_id:
        proj = db.get_project(req.project_id)
        if proj and proj.get("dataset_id"):
            ds = db.get_dataset(proj["dataset_id"])
            if ds:
                prep_contract = ds["preprocess"]
    rep = run_validation_ladder(
        req.graph.model_dump(),
        req.task_card.model_dump() if req.task_card else None,
        dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else None,
        max_tier=req.max_tier,
        smoke_steps=req.smoke_steps,
        preprocess_contract=prep_contract,
        lora_config=req.lora_config.model_dump() if req.lora_config else None,
    )
    if req.version_id:
        db.save_validation_report(req.version_id, rep["highest_passed_tier"], rep["graph_hash"], rep)
    return rep


@app.post("/api/codegen/emit")
def codegen_emit(req: CodeEmitRequest) -> dict:
    graph_dict = req.graph.model_dump()
    tc_dict = req.task_card.model_dump() if req.task_card else None
    dd_dict = req.dataset_draft.model_dump() if req.dataset_draft else None
    emitted = emit_pytorch_module(
        graph_dict,
        task_card=tc_dict,
        class_name=req.class_name,
        project_name=req.project_name,
        lora_config=req.lora_config.model_dump() if req.lora_config else None,
    )
    preprocess_code = emit_preprocess_module(dd_dict, tc_dict, emitted["ir"])
    train_code = emit_train_module(tc_dict, emitted["ir"])
    return {
        **emitted,
        "preprocess_code": preprocess_code,
        "train_code": train_code,
    }


@app.post("/api/codegen/diff")
def codegen_diff(req: CodeDiffRequest) -> dict:
    emitted = emit_pytorch_module(
        req.graph.model_dump(),
        task_card=req.task_card.model_dump() if req.task_card else None,
        project_name=req.project_name,
    )
    return {
        "current_code": emitted["code"],
        "diff": compute_unified_diff(req.previous_code, emitted["code"]),
    }


@app.get("/api/suggestions/profiles")
def get_suggestion_profiles() -> dict[str, Any]:
    return {"catalog_version": default_catalog.version, "profiles": default_catalog.scoring_profiles}


@app.post("/api/suggestions/ghosts")
def suggestions_ghosts(req: GhostSuggestRequest) -> dict[str, Any]:
    try:
        return suggest_ghosts(
            graph=req.graph.model_dump(),
            anchor=req.anchor.model_dump(),
            task_card=req.task_card.model_dump() if req.task_card else None,
            budget=req.budget.model_dump() if req.budget else None,
            max_depth=req.max_depth,
            beam_width=req.beam_width,
            scoring_profile_override=req.scoring_profile_override,
            recent_layer_ids=req.recent_layer_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc



@app.post("/api/suggestions/commit")
def suggestions_commit(req: GhostCommitRequest) -> dict[str, Any]:
    return commit_ghost_chain(
        graph=req.graph.model_dump(exclude_unset=True),
        anchor=req.anchor.model_dump(exclude_unset=True),
        chain=[s.model_dump() for s in req.chain],
        task_card=req.task_card.model_dump(exclude_unset=True) if req.task_card else None,
        budget=req.budget.model_dump(exclude_unset=True) if req.budget else None,
        expected_out_shape=req.expected_out_shape,
    )


@app.post("/api/projects/{project_id}/export-bundle")
def export_bundle(project_id: str, run_id: str | None = None) -> Response:
    proj = db.get_project(project_id)
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found")
    ds = db.get_dataset(proj["dataset_id"]) if proj.get("dataset_id") else None
    run_obj = db.get_run(run_id) if run_id else None
    if run_obj is None:
        runs = [r for r in db.list_runs(project_id) if r["status"] == "completed"]
        run_obj = runs[0] if runs else None
    try:
        zip_bytes, _manifest = build_export_bundle(proj, run=run_obj, dataset=ds)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    safe_name = proj["name"].lower().replace(" ", "_")
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_export_v1.zip"'},
    )


@app.get("/api/validate/reports/{version_id}")
def get_validation_reports(version_id: str) -> list[dict]:
    return db.get_validation_reports(version_id)


@app.post("/api/solve/inverse")
def solve_inverse(req: InverseSolveRequestModel) -> dict:
    return solve_output_shape(req.model_dump())


# ── Phase 3: Dataset Studio (M10), Baselines (M05), Training & Eval (M11), Test Bench (M12) ──


@app.get("/api/datasets")
def list_datasets() -> list[dict]:
    return db.list_datasets()


@app.post("/api/datasets/sample")
def create_sample_ds(req: SampleDatasetRequest) -> dict:
    try:
        return create_sample_dataset(db, req.kind)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc



@app.post("/api/datasets/upload")
async def upload_dataset(
    files: Annotated[list[UploadFile], File(...)],
    name: Annotated[str, Form()] = "Uploaded Dataset",
    override_modality: Annotated[str | None, Form()] = None,
    override_task: Annotated[str | None, Form()] = None,
    split_strategy: Annotated[str, Form()] = "stratified",
    split_ratios: Annotated[str | None, Form()] = None,
    seed: Annotated[int, Form()] = 42,
    target_image_size: Annotated[int, Form()] = 48,
    max_seq_len: Annotated[int, Form()] = 64,
    window_size: Annotated[int, Form()] = 32,
    window_stride: Annotated[int, Form()] = 8,
    label_column: Annotated[str | None, Form()] = None,
    text_column: Annotated[str | None, Form()] = None,
    group_column: Annotated[str | None, Form()] = None,
) -> dict:
    parsed_ratios: list[float] | None = None
    if split_ratios and split_ratios.strip():
        raw_sr = split_ratios.strip()
        try:
            parsed_ratios = [float(x) for x in (json.loads(raw_sr) if raw_sr.startswith("[") else raw_sr.split(","))]
        except (ValueError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid split_ratios format") from exc
    file_tuples: list[tuple[str, bytes]] = []
    for f in files:
        content = await f.read()
        file_tuples.append((f.filename or "upload.bin", content))
    try:
        return ingest_uploaded_dataset(
            db,
            name=name,
            files=file_tuples,
            override_modality=override_modality or None,
            override_task=override_task or None,
            split_strategy=split_strategy,
            split_ratios=parsed_ratios,
            seed=seed,
            target_image_size=target_image_size,
            max_seq_len=max_seq_len,
            window_size=window_size,
            window_stride=window_stride,
            label_column=label_column or None,
            text_column=text_column or None,
            group_column=group_column or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/local")
def ingest_local_dataset_route(req: LocalDatasetRequest) -> dict:
    try:
        return ingest_local_dataset(
            db,
            local_path=req.path,
            name=req.name,
            override_modality=req.override_modality,
            override_task=req.override_task,
            split_strategy=req.split_strategy,
            split_ratios=req.split_ratios,
            seed=req.seed,
            target_image_size=req.target_image_size,
            max_seq_len=req.max_seq_len,
            window_size=req.window_size,
            window_stride=req.window_stride,
            label_column=req.label_column,
            text_column=req.text_column,
            group_column=req.group_column,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset_id}")
def get_dataset(dataset_id: str) -> dict:
    ds = db.get_dataset(dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return ds


@app.get("/api/datasets/{dataset_id}/preview")
def preview_dataset_route(
    dataset_id: str,
    split: str = "all",
    class_filter: str | None = None,
    quality_filter: str = "all",
    offset: int = 0,
    limit: int = 24,
) -> dict:
    try:
        return get_dataset_preview(
            db,
            dataset_id,
            split=split,
            class_filter=class_filter or None,
            quality_filter=quality_filter,
            offset=max(0, offset),
            limit=max(1, min(limit, 100)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset_id}/media/{item_id}")
def dataset_media_route(dataset_id: str, item_id: str, size: int = 180, overlay: bool = True) -> Response:
    try:
        raw, mime = get_dataset_media_bytes(db, dataset_id, item_id, max_size=max(32, min(size, 640)), overlay=overlay)
        return Response(content=raw, media_type=mime)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/datasets/{dataset_id}/profile")
def profile_dataset(dataset_id: str, req: ReprofileDatasetRequest) -> dict:
    try:
        return reprofile_dataset(
            db,
            dataset_id,
            override_modality=req.override_modality,
            override_task=req.override_task,
            split_strategy=req.split_strategy,
            split_ratios=req.split_ratios,
            seed=req.seed,
            target_image_size=req.target_image_size,
            max_seq_len=req.max_seq_len,
            window_size=req.window_size,
            window_stride=req.window_stride,
            label_column=req.label_column,
            text_column=req.text_column,
            group_column=req.group_column,
            dedupe=req.dedupe,
            dedupe_mode=req.dedupe_mode,
            phash_threshold=req.phash_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/probe/propagation")
def probe_propagation_route(req: PropagationProbeRequest) -> dict:
    try:
        return probe_forward_backward(
            db,
            graph=req.graph.model_dump(),
            task_card=req.task_card.model_dump() if req.task_card else None,
            project_id=req.project_id,
            dataset_id=req.dataset_id,
            split=req.split,
            sample_index=req.sample_index,
            batch_size=req.batch_size,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc



@app.patch("/api/datasets/{dataset_id}")
def rename_dataset_route(dataset_id: str, req: DatasetUpdateRequest) -> dict:
    cleaned = req.name.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Dataset name cannot be empty")
    ds = db.rename_dataset(dataset_id, cleaned)
    if ds is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return ds


@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict[str, bool]:
    ok = db.delete_dataset(dataset_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return {"deleted": True}


@app.post("/api/projects/{project_id}/bind-dataset")
def bind_project_dataset(project_id: str, req: BindDatasetRequest) -> dict:
    try:
        return bind_dataset_to_project(db, project_id, req.dataset_id, allow_cross_task=req.allow_cross_task)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc



@app.get("/api/projects/{project_id}/baselines")
def get_project_baselines(project_id: str) -> list[dict]:
    proj = db.get_project(project_id)
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return suggest_baselines(task_card=proj.get("task_card"), profile=proj.get("dataset_profile"))


@app.post("/api/runs/vram-estimate")
def vram_estimate(req: VramEstimateRequest) -> dict:
    return estimate_vram_mb(
        req.graph.model_dump(),
        req.task_card.model_dump() if req.task_card else None,
        batch_size=req.batch_size,
        amp=req.amp,
    )


@app.post("/api/runs")
def start_run(req: StartRunRequest) -> dict:
    try:
        return run_manager.start_run(req.project_id, req.config.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/runs")
def list_runs(project_id: str | None = None) -> list[dict]:
    return db.list_runs(project_id=project_id)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return run


@app.get("/api/runs/{run_id}/propagation")
def get_run_propagation(run_id: str) -> dict:
    rep = run_manager.get_run_propagation(run_id)
    if rep is None:
        raise HTTPException(status_code=404, detail="No propagation snapshot available for this run")
    return rep


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str) -> dict:
    try:
        return run_manager.cancel_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/runs/{run_id}/evaluate-test")
def evaluate_test(run_id: str) -> dict:
    try:
        return run_manager.evaluate_test_split(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.websocket("/ws/runs/{run_id}")
async def ws_run_metrics(websocket: WebSocket, run_id: str) -> None:
    await websocket.accept()
    loop = asyncio.get_running_loop()
    q = run_manager.subscribe(run_id, loop)
    try:
        cur = db.get_run(run_id)
        if cur:
            await websocket.send_json({"type": "snapshot", "run": cur})
        while True:
            try:
                ev = await asyncio.wait_for(q.get(), timeout=1.0)
                await websocket.send_json(ev)
                if ev.get("type") == "status" and ev.get("status") in {"completed", "failed", "cancelled"}:
                    break
            except TimeoutError:
                cur = db.get_run(run_id)
                if cur and cur["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                    await websocket.send_json({"type": "snapshot", "run": cur})
                    break
    except WebSocketDisconnect:
        pass
    finally:
        run_manager.unsubscribe(run_id, q)


@app.post("/api/testbench/{run_id}/predict")
async def testbench_predict(run_id: str, files: Annotated[list[UploadFile], File(...)]) -> dict:
    file_tuples = [(f.filename or f"sample_{i}", await f.read()) for i, f in enumerate(files)]
    try:
        return run_testbench_batch(db, run_id, file_tuples)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/testbench/{run_id}/quick")
async def testbench_quick(run_id: str, req: TestBenchQuickRequest) -> dict:
    try:
        return run_testbench_quick_sample(db, run_id, text=req.text, features=req.features)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc



@app.post("/api/testbench/{run_id}/corrections")
def testbench_add_correction(run_id: str, req: TestBenchCorrectionRequest) -> dict[str, Any]:
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return db.add_testbench_correction(
        run_id,
        filename=req.filename,
        predicted_label=req.predicted_label,
        corrected_label=req.corrected_label,
        confidence=req.confidence,
        notes=req.notes,
    )


# ── Phase 5: M08 Pretrained Import, Model Zoo Cache, Head Adaptation, & LoRA Presets ──


@app.get("/api/import/zoo")
def list_model_zoo(q: str = "", offline_only: bool = False) -> dict[str, Any]:
    return {
        "settings": model_cache.get_settings(),
        "models": model_cache.list_zoo(query=q, offline_only=offline_only),
    }


@app.get("/api/import/cache")
def list_model_cache() -> dict[str, Any]:
    return {
        "settings": model_cache.get_settings(),
        "entries": model_cache.list_entries(),
    }


@app.patch("/api/import/cache/settings")
def update_cache_settings(req: CacheSettingsRequest) -> dict[str, Any]:
    return model_cache.update_settings(offline_mode=req.offline_mode)


@app.post("/api/import/cache/{model_id:path}/verify")
def verify_cached_model(model_id: str) -> dict[str, Any]:
    try:
        return model_cache.verify_integrity(model_id)
    except (ValueError, ImportSecurityError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/import/cache/{model_id:path}")
def prune_cached_model(model_id: str) -> dict[str, Any]:
    removed = model_cache.prune_entry(model_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Model not found in local cache")
    return {"deleted": True, "model_id": model_id}


@app.post("/api/import/zoo")
def import_from_zoo(req: ImportZooRequest) -> dict[str, Any]:
    try:
        result = import_zoo_model(
            model_cache,
            model_id=req.model_id,
            offline_mode=req.offline_mode,
            adapt_head=req.adapt_head,
            target_num_classes=req.target_num_classes,
            run_roundtrip=req.run_roundtrip,
        )
    except (ValueError, ImportSecurityError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    provenance = {
        "source_format": result["source_format"],
        "model_id": result["model_id"],
        "family": result["family"],
        "license": result["license"],
        "fidelity_tier": result["fidelity_tier"],
        "roundtrip_claimed": result["roundtrip_claimed"],
        "roundtrip_report": result["roundtrip_report"],
        "checkpoint_path": result["checkpoint_path"],
        "weight_key_map": result["weight_key_map"],
        "weight_map": result["weight_map"],
        "warnings": result["warnings"],
        "imported_at": db.get_local_user().get("created_at", ""),
    }
    proj = db.create_imported_project(
        name=req.project_name or f"Imported {req.model_id.split('/')[-1]}",
        graph=result["graph"],
        dataset_draft=result["dataset_draft"],
        import_provenance=provenance,
    )
    return {"project": proj, "import_report": result}


@app.post("/api/import/upload")
async def import_uploaded_model(
    files: Annotated[list[UploadFile], File(...)],
    project_name: Annotated[str | None, Form()] = None,
    source_format: Annotated[str | None, Form()] = None,
) -> dict[str, Any]:
    file_map: dict[str, bytes] = {}
    for f in files:
        fname = f.filename or "upload.bin"
        raw = await f.read()
        try:
            inspect_checkpoint_security(fname, raw)
        except ImportSecurityError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        file_map[fname.split("/")[-1]] = raw

    names_lower = {k.lower(): k for k in file_map}
    try:
        onnx_key = next((v for k, v in names_lower.items() if k.endswith(".onnx")), None)
        keras_key = next((v for k, v in names_lower.items() if k.endswith(".keras")), None)
        pt_key = next((v for k, v in names_lower.items() if k.endswith((".pt", ".pth"))), None)
        has_config = "config.json" in names_lower
        st_only_key = next((v for k, v in names_lower.items() if k.endswith(".safetensors")), None)
        if onnx_key or source_format == "onnx":
            k = onnx_key or next(iter(file_map))
            result = import_onnx_bytes(file_map[k], model_name=project_name or k)
        elif keras_key or source_format == "keras":
            k = keras_key or next(iter(file_map))
            result = import_keras_archive(file_map[k], model_name=project_name or k)
        elif pt_key or source_format == "pytorch" or (st_only_key and not has_config):
            k = pt_key or st_only_key or next(iter(file_map))
            result = import_torch_checkpoint_bytes(
                file_map[k],
                model_name=project_name or k,
                is_safetensors=k.lower().endswith(".safetensors"),
            )
        else:
            result = import_hf_bundle_files(file_map, model_name=project_name or "HF Model")
    except ImportSecurityError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


    provenance = {
        "source_format": result["source_format"],
        "model_id": result["model_id"],
        "family": result["family"],
        "license": result["license"],
        "fidelity_tier": result["fidelity_tier"],
        "roundtrip_claimed": result["roundtrip_claimed"],
        "roundtrip_report": result.get("roundtrip_report"),
        "checkpoint_path": result.get("checkpoint_path"),
        "weight_key_map": result.get("weight_key_map", {}),
        "weight_map": result.get("weight_map", []),
        "warnings": result.get("warnings", []),
        "imported_at": "",
    }
    proj = db.create_imported_project(
        name=project_name or f"Imported {result['model_id']}",
        graph=result["graph"],
        dataset_draft=result["dataset_draft"],
        import_provenance=provenance,
    )
    return {"project": proj, "import_report": result}


@app.post("/api/import/head-adapt")
def adapt_imported_head(req: HeadAdaptRequest) -> dict[str, Any]:
    return detect_and_adapt_head(
        graph=req.graph.model_dump(),
        task_card=req.task_card.model_dump() if req.task_card else None,
        target_num_classes=req.target_num_classes,
        weight_map=req.weight_map,
        apply=req.apply,
    )


@app.post("/api/import/edit-impact")
def compute_edit_impact(req: EditImpactRequest) -> dict[str, Any]:
    try:
        return analyze_edit_impact(
            graph=req.graph.model_dump(),
            node_id=req.node_id,
            new_arch_params=req.new_arch_params,
            action=req.action,
            weight_map=req.weight_map,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/finetune/apply-preset")
def finetune_apply_preset(req: PresetsApplyRequest) -> dict[str, Any]:
    return apply_finetune_preset(req.graph.model_dump(), req.preset, freeze_depth=req.freeze_depth)
