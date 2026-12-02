from __future__ import annotations

import asyncio
import json
import secrets
import time
from typing import Annotated, Any

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .baselines import suggest_baselines
from .codegen import (
    compute_unified_diff,
    emit_preprocess_module,
    emit_target_module,
    emit_train_module,
)
from .copilot import (
    TOOL_SCHEMAS,
    apply_json_patch_to_graph,
    run_copilot_chat,
    stream_copilot_events,
    test_llm_connection,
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
from .exporter import build_export_bundle, build_project_html_snapshot, build_project_onnx_export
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
    AdminSettingsRequest,
    BindDatasetRequest,
    CacheSettingsRequest,
    CodeDiffRequest,
    CodeEmitRequest,
    CopilotChatRequest,
    CopilotOptOutRequest,
    CopilotPatchRequest,
    CopilotTestConnectionRequest,
    DatasetDraftModel,
    DatasetUpdateRequest,
    DownloadCacheRequest,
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
    LoginRequest,
    PresetsApplyRequest,
    ProjectCreateRequest,
    ProjectForkRequest,
    ProjectShareRequest,
    ProjectUpdateRequest,
    PropagationProbeRequest,
    QueuePriorityRequest,
    RefreshRequest,
    RegisterRequest,
    ReprofileDatasetRequest,
    RunsCompareRequest,
    SampleDatasetRequest,
    StartRunRequest,
    TestBenchCorrectionRequest,
    TestBenchQuickRequest,
    UserUpdateRequest,
    ValidateRequest,
    VersionSnapshotRequest,
    VramEstimateRequest,
    WorkspaceWriteRequest,
)
from .propagation import probe_forward_backward
from .security import (
    ACCESS_TTL_SEC,
    ISOLATION_RESIDUAL_RISK,
    REFRESH_TTL_SEC,
    PathJailError,
    QuotaExceededError,
    assert_project_access,
    assert_project_write_lock,
    check_rate_limit,
    compute_user_usage_bytes,
    enforce_user_quota,
    get_isolation_hardening_spec,
    get_masked_settings,
    hash_password,
    hash_token,
    is_admin,
    issue_access_token,
    issue_refresh_token,
    resolve_request_user,
    run_garbage_collection,
    safe_resolve_under,
    update_settings,
    user_workspace_dir,
    verify_password,
)
from .suggestions import commit_ghost_chain, suggest_ghosts
from .templates import TEMPLATES, build_task_card
from .testbench import run_testbench_batch, run_testbench_quick_sample
from .training import RunManager, compare_runs, comparison_to_markdown, estimate_vram_mb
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


def _current_user(request: Request) -> dict[str, Any]:
    return resolve_request_user(request, db)


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "0.1.0", "catalog_version": default_catalog.version}


@app.get("/api/diagnostics")
def diagnostics() -> dict:
    return collect_diagnostics()


@app.get("/api/auth/me")
def auth_me(user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    return {
        **user,
        "storage": compute_user_usage_bytes(db, user["id"]),
        "isolation_policy": ISOLATION_RESIDUAL_RISK,
    }


def _issue_session(response: Response, user: dict[str, Any]) -> dict[str, Any]:
    access_tok = issue_access_token(db.data_dir, user["id"], user["role"], ttl_sec=ACCESS_TTL_SEC)
    raw_ref, ref_hash = issue_refresh_token()
    csrf_tok = secrets.token_urlsafe(24)
    db.save_refresh_token(ref_hash, user["id"], time.time() + REFRESH_TTL_SEC)
    response.set_cookie("layerlab_access", access_tok, httponly=True, samesite="lax", max_age=ACCESS_TTL_SEC)
    response.set_cookie("layerlab_refresh", raw_ref, httponly=True, samesite="lax", max_age=REFRESH_TTL_SEC)
    response.set_cookie("layerlab_csrf", csrf_tok, httponly=False, samesite="lax", max_age=REFRESH_TTL_SEC)
    safe_user = {k: v for k, v in user.items() if k != "password_hash"}
    return {
        "user": safe_user,
        "access_token": access_tok,
        "refresh_token": raw_ref,
        "csrf_token": csrf_tok,
        "expires_in": ACCESS_TTL_SEC,
        "storage": compute_user_usage_bytes(db, user["id"]),
    }


@app.post("/api/auth/register")
def auth_register(req: RegisterRequest, request: Request, response: Response) -> dict:
    check_rate_limit("register", _client_ip(request), max_calls=20, window_sec=60.0)
    if db.get_user_auth(req.email):
        raise HTTPException(status_code=409, detail="Email is already registered")
    try:
        pw_hash = hash_password(req.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    role = req.role if req.role in ("admin", "member") else "member"
    user = db.create_user(req.email, req.display_name, pw_hash, role=role)
    db.add_audit(user["id"], "auth_register", user["id"], {"email": user["email"], "role": role}, ip=_client_ip(request))
    return _issue_session(response, user)


@app.post("/api/auth/login")
def auth_login(req: LoginRequest, request: Request, response: Response) -> dict:
    ip = _client_ip(request)
    check_rate_limit("login", f"{ip}:{req.email.lower()}", max_calls=20, window_sec=60.0)
    u = db.get_user_auth(req.email)
    if not u or not verify_password(u.get("password_hash"), req.password):
        db.add_audit(u["id"] if u else None, "auth_failed", req.email, {"reason": "invalid_credentials"}, ip=ip)
        raise HTTPException(status_code=401, detail="Invalid email or password")
    if not u.get("is_active", 1):
        raise HTTPException(status_code=403, detail="Account disabled by administrator")
    db.add_audit(u["id"], "auth_login", u["id"], {"email": u["email"]}, ip=ip)
    return _issue_session(response, u)


@app.post("/api/auth/refresh")
def auth_refresh(request: Request, response: Response, req: RefreshRequest | None = None) -> dict:
    raw_ref = (req.refresh_token if req else None) or request.cookies.get("layerlab_refresh")
    if not raw_ref:
        raise HTTPException(status_code=401, detail="Refresh token required")
    rec = db.get_refresh_token(hash_token(raw_ref))
    if not rec or rec["revoked"] or float(rec["expires_at"]) < time.time():
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")
    u = db.get_user(rec["user_id"])
    if not u or not u.get("is_active", True):
        raise HTTPException(status_code=401, detail="User missing or disabled")
    db.revoke_refresh_token(rec["token_hash"])
    return _issue_session(response, u)


@app.post("/api/auth/logout")
def auth_logout(request: Request, response: Response, req: RefreshRequest | None = None) -> dict:
    raw_ref = (req.refresh_token if req else None) or request.cookies.get("layerlab_refresh")
    if raw_ref:
        db.revoke_refresh_token(hash_token(raw_ref))
    response.delete_cookie("layerlab_access")
    response.delete_cookie("layerlab_refresh")
    response.delete_cookie("layerlab_csrf")
    return {"logged_out": True}


@app.get("/api/users")
def list_users_route(user: Annotated[dict[str, Any], Depends(_current_user)]) -> list[dict]:
    if not is_admin(user):
        raise HTTPException(status_code=403, detail="Admin role required to list accounts")
    return [
        {**u, "storage": compute_user_usage_bytes(db, u["id"])}
        for u in db.list_users()
    ]


@app.patch("/api/users/{user_id}")
def update_user_route(user_id: str, req: UserUpdateRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    if not is_admin(user):
        raise HTTPException(status_code=403, detail="Admin role required to modify accounts/quotas")
    updated = db.update_user(
        user_id,
        display_name=req.display_name,
        role=req.role,
        quota_bytes=req.quota_bytes,
        concurrency_limit=req.concurrency_limit,
        is_active=req.is_active,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="User not found")
    db.add_audit(user["id"], "admin_user_update", user_id, req.model_dump(exclude_none=True), ip=_client_ip(request))
    return {**updated, "storage": compute_user_usage_bytes(db, user_id)}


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
def list_projects(user: Annotated[dict[str, Any], Depends(_current_user)]) -> list[dict]:
    return db.list_projects(user_id=user["id"], is_admin=is_admin(user))


@app.post("/api/projects")
def create_project(req: ProjectCreateRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    proj = db.create_project(
        name=req.name,
        template_id=req.template_id,
        dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else None,
        owner_id=user["id"],
    )
    db.add_audit(user["id"], "project_create", proj["id"], {"name": proj["name"]}, ip=_client_ip(request))
    return proj


@app.get("/api/projects/{project_id}")
def get_project(project_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    proj = db.get_project(project_id)
    assert_project_access(proj, user, "viewer", db=db, ip=_client_ip(request))
    return proj  # type: ignore[return-value]


@app.patch("/api/projects/{project_id}")
def update_project(project_id: str, req: ProjectUpdateRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    proj = db.get_project(project_id)
    assert_project_access(proj, user, "editor", db=db, ip=_client_ip(request))
    assert_project_write_lock(db, proj, user, ip=_client_ip(request))  # type: ignore[arg-type]
    updated = db.update_project(
        project_id,
        name=req.name,
        dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else None,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return updated


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict[str, bool]:
    proj = db.get_project(project_id)
    assert_project_access(proj, user, "owner", db=db, ip=_client_ip(request))
    ok = db.delete_project(project_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Project not found")
    db.add_audit(user["id"], "project_delete", project_id, {}, ip=_client_ip(request))
    return {"deleted": True}


@app.post("/api/projects/{project_id}/share")
def share_project(project_id: str, req: ProjectShareRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    proj = db.get_project(project_id)
    assert_project_access(proj, user, "owner", db=db, ip=_client_ip(request))
    target = db.get_user(req.user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="Target user not found")
    updated = db.set_project_acl(project_id, req.user_id, req.role)
    db.add_audit(user["id"], "project_share", project_id, {"target_user_id": req.user_id, "role": req.role}, ip=_client_ip(request))
    return updated  # type: ignore[return-value]


@app.post("/api/projects/{project_id}/lock/acquire")
def acquire_lock_route(project_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    proj = db.get_project(project_id)
    assert_project_access(proj, user, "editor", db=db, ip=_client_ip(request))
    lock_info = assert_project_write_lock(db, proj, user, ip=_client_ip(request))  # type: ignore[arg-type]
    db.add_audit(user["id"], "lock_acquire", project_id, {}, ip=_client_ip(request))
    return {"locked": True, "lock": lock_info}


@app.post("/api/projects/{project_id}/lock/heartbeat")
def heartbeat_lock_route(project_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    proj = db.get_project(project_id)
    assert_project_access(proj, user, "editor", db=db, ip=_client_ip(request))
    lock_info = assert_project_write_lock(db, proj, user, ip=_client_ip(request))  # type: ignore[arg-type]
    return {"locked": True, "lock": lock_info}


@app.delete("/api/projects/{project_id}/lock")
def release_lock_route(project_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    proj = db.get_project(project_id)
    assert_project_access(proj, user, "viewer", db=db, ip=_client_ip(request))
    ok = db.release_project_lock(project_id, user["id"], force=is_admin(user))
    if not ok:
        raise HTTPException(status_code=403, detail="Only lock holder or admin can release edit lock")
    db.add_audit(user["id"], "lock_release", project_id, {}, ip=_client_ip(request))
    return {"released": True}


@app.post("/api/projects/{project_id}/fork")
def fork_project_route(project_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)], req: ProjectForkRequest | None = None) -> dict:
    proj = db.get_project(project_id)
    assert_project_access(proj, user, "viewer", db=db, ip=_client_ip(request))
    forked = db.fork_project(project_id, user["id"], req.name if req else None)
    if forked is None:
        raise HTTPException(status_code=404, detail="Project not found")
    db.add_audit(user["id"], "project_fork", forked["id"], {"source_project_id": project_id}, ip=_client_ip(request))
    return forked


@app.get("/api/projects/{project_id}/export")
def export_project(project_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    proj = db.get_project(project_id)
    assert_project_access(proj, user, "viewer", db=db, ip=_client_ip(request))
    payload = db.export_layerlab_file(project_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Project not found")
    db.add_audit(user["id"], "export_layerlab", project_id, {}, ip=_client_ip(request))
    return payload


@app.post("/api/projects/import")
def import_project(file: LayerLabProjectFile, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    try:
        proj = db.import_layerlab_file(file.model_dump(), owner_id=user["id"])
        db.add_audit(user["id"], "project_import", proj["id"], {}, ip=_client_ip(request))
        return proj
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/projects/{project_id}/versions")
def create_snapshot(project_id: str, req: VersionSnapshotRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    proj = db.get_project(project_id)
    assert_project_access(proj, user, "editor", db=db, ip=_client_ip(request))
    assert_project_write_lock(db, proj, user, ip=_client_ip(request))  # type: ignore[arg-type]
    updated = db.create_snapshot(
        project_id,
        graph=req.graph.model_dump(),
        note=req.note,
        dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else None,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return updated


@app.put("/api/graphs/{version_id}/draft")
def autosave_draft(version_id: str, req: DraftAutosaveRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    proj = db.get_project_by_version(version_id)
    assert_project_access(proj, user, "editor", db=db, ip=_client_ip(request))
    assert_project_write_lock(db, proj, user, ip=_client_ip(request))  # type: ignore[arg-type]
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
        target=req.target,
    )
    out = {
        "tier": "L2",
        "target": req.target,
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
    if req.target != "pytorch":
        ladder = run_validation_ladder(
            req.graph.model_dump(),
            req.task_card.model_dump() if req.task_card else None,
            dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else None,
            max_tier="L3",
            target=req.target,
        )
        rep = ladder["l3"] or {"tier": "L3", "passed": False, "errors": [{"node_id": None, "error": ladder.get("blocked_reason", "Blocked")}]}
        rep["target"] = req.target
        rep["l1"] = ladder["l1"]
        return rep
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
        target=req.target,
    )
    if req.version_id:
        db.save_validation_report(req.version_id, rep["highest_passed_tier"], rep["graph_hash"], rep)
    return rep


@app.post("/api/codegen/emit")
def codegen_emit(req: CodeEmitRequest) -> dict:
    graph_dict = req.graph.model_dump()
    tc_dict = req.task_card.model_dump() if req.task_card else None
    dd_dict = req.dataset_draft.model_dump() if req.dataset_draft else None
    emitted = emit_target_module(
        graph_dict,
        target=req.target,
        task_card=tc_dict,
        class_name=req.class_name,
        project_name=req.project_name,
        lora_config=req.lora_config.model_dump() if req.lora_config else None,
    )
    preprocess_code = emit_preprocess_module(dd_dict, tc_dict, emitted["ir"])
    train_code = emit_train_module(tc_dict, emitted["ir"])
    return {
        **emitted,
        "target": req.target,
        "preprocess_code": preprocess_code,
        "train_code": train_code,
    }


@app.post("/api/codegen/diff")
def codegen_diff(req: CodeDiffRequest) -> dict:
    emitted = emit_target_module(
        req.graph.model_dump(),
        target=req.target,
        task_card=req.task_card.model_dump() if req.task_card else None,
        project_name=req.project_name,
    )
    return {
        "target": req.target,
        "current_code": emitted["code"],
        "diff": compute_unified_diff(req.previous_code, emitted["code"], tofile=f"current/model_{req.target}.py"),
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


@app.post("/api/projects/{project_id}/export-onnx")
def export_project_onnx(project_id: str, run_id: str | None = None, opset_version: int = 17) -> Response:
    proj = db.get_project(project_id)
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found")
    ds = db.get_dataset(proj["dataset_id"]) if proj.get("dataset_id") else None
    run_obj = db.get_run(run_id) if run_id else None
    try:
        res = build_project_onnx_export(proj, run=run_obj, dataset=ds, opset_version=opset_version)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    safe_name = proj["name"].lower().replace(" ", "_")
    return Response(
        content=res["onnx_bytes"],
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}.onnx"',
            "X-ONNX-Opset": str(res["opset_version"]),
            "X-ONNX-Shape-Matched": str(res["shape_matched"]).lower(),
        },
    )


@app.post("/api/projects/{project_id}/export-html")
def export_project_html(project_id: str, run_id: str | None = None) -> Response:
    proj = db.get_project(project_id)
    if proj is None:
        raise HTTPException(status_code=404, detail="Project not found")
    ds = db.get_dataset(proj["dataset_id"]) if proj.get("dataset_id") else None
    run_obj = db.get_run(run_id) if run_id else None
    if run_obj is None:
        runs = [r for r in db.list_runs(project_id) if r["status"] == "completed"]
        run_obj = runs[0] if runs else None
    html_str = build_project_html_snapshot(proj, run=run_obj, dataset=ds)
    safe_name = proj["name"].lower().replace(" ", "_")
    return Response(
        content=html_str,
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_snapshot.html"'},
    )


@app.get("/api/validate/reports/{version_id}")
def get_validation_reports(version_id: str) -> list[dict]:
    return db.get_validation_reports(version_id)


@app.post("/api/solve/inverse")
def solve_inverse(req: InverseSolveRequestModel) -> dict:
    return solve_output_shape(req.model_dump())


# ── Phase 3: Dataset Studio (M10), Baselines (M05), Training & Eval (M11), Test Bench (M12) ──


@app.get("/api/datasets")
def list_datasets(user: Annotated[dict[str, Any], Depends(_current_user)]) -> list[dict]:
    return db.list_datasets(user_id=user["id"], is_admin=is_admin(user))


@app.post("/api/datasets/sample")
def create_sample_ds(req: SampleDatasetRequest, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    try:
        enforce_user_quota(db, user["id"], 64 * 1024)
        return create_sample_dataset(db, req.kind, owner_id=user["id"])
    except QuotaExceededError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/upload")
async def upload_dataset(
    request: Request,
    user: Annotated[dict[str, Any], Depends(_current_user)],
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
    total_bytes = 0
    for f in files:
        content = await f.read()
        total_bytes += len(content)
        file_tuples.append((f.filename or "upload.bin", content))
    try:
        enforce_user_quota(db, user["id"], total_bytes, ip=_client_ip(request))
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
            owner_id=user["id"],
        )
    except QuotaExceededError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/local")
def ingest_local_dataset_route(req: LocalDatasetRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    try:
        enforce_user_quota(db, user["id"], 0, ip=_client_ip(request))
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
            owner_id=user["id"],
        )
    except QuotaExceededError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _assert_dataset_access(dataset_id: str, user: dict[str, Any], request: Request) -> dict[str, Any]:
    ds = db.get_dataset(dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    if ds.get("owner_id") != user["id"] and not is_admin(user):
        db.add_audit(user["id"], "acl_denied", dataset_id, {"resource": "dataset"}, ip=_client_ip(request))
        raise HTTPException(status_code=403, detail="Access denied: dataset belongs to another user")
    return ds


@app.get("/api/datasets/{dataset_id}")
def get_dataset(dataset_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    return _assert_dataset_access(dataset_id, user, request)


@app.get("/api/datasets/{dataset_id}/preview")
def preview_dataset_route(
    dataset_id: str,
    request: Request,
    user: Annotated[dict[str, Any], Depends(_current_user)],
    split: str = "all",
    class_filter: str | None = None,
    quality_filter: str = "all",
    offset: int = 0,
    limit: int = 24,
) -> dict:
    _assert_dataset_access(dataset_id, user, request)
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
def dataset_media_route(dataset_id: str, item_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)], size: int = 180, overlay: bool = True) -> Response:
    _assert_dataset_access(dataset_id, user, request)
    try:
        raw, mime = get_dataset_media_bytes(db, dataset_id, item_id, max_size=max(32, min(size, 640)), overlay=overlay)
        return Response(content=raw, media_type=mime)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/datasets/{dataset_id}/profile")
def profile_dataset(dataset_id: str, req: ReprofileDatasetRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    _assert_dataset_access(dataset_id, user, request)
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
def rename_dataset_route(dataset_id: str, req: DatasetUpdateRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    _assert_dataset_access(dataset_id, user, request)
    cleaned = req.name.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Dataset name cannot be empty")
    ds = db.rename_dataset(dataset_id, cleaned)
    if ds is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return ds


@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict[str, bool]:
    _assert_dataset_access(dataset_id, user, request)
    ok = db.delete_dataset(dataset_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return {"deleted": True}


@app.post("/api/projects/{project_id}/bind-dataset")
def bind_project_dataset(project_id: str, req: BindDatasetRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    proj = db.get_project(project_id)
    assert_project_access(proj, user, "editor", db=db, ip=_client_ip(request))
    assert_project_write_lock(db, proj, user, ip=_client_ip(request))  # type: ignore[arg-type]
    _assert_dataset_access(req.dataset_id, user, request)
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
def start_run(req: StartRunRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    check_rate_limit("runs", user["id"], max_calls=60, window_sec=60.0)
    proj = db.get_project(req.project_id)
    assert_project_access(proj, user, "editor", db=db, ip=_client_ip(request))
    try:
        enforce_user_quota(db, user["id"], 0, ip=_client_ip(request))
        prio = 10 if is_admin(user) else 0
        run = run_manager.start_run(req.project_id, req.config.model_dump(), owner_id=user["id"], priority=prio)
        db.add_audit(user["id"], "run_start", run["id"], {"project_id": req.project_id}, ip=_client_ip(request))
        return run
    except QuotaExceededError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/runs")
def list_runs(user: Annotated[dict[str, Any], Depends(_current_user)], project_id: str | None = None) -> list[dict]:
    runs = db.list_runs(project_id=project_id)
    if is_admin(user):
        return runs
    visible_pids = {p["id"] for p in db.list_projects(user_id=user["id"], is_admin=False)}
    return [r for r in runs if r.get("owner_id") == user["id"] or r["project_id"] in visible_pids]


@app.post("/api/runs/compare")
def compare_runs_route(req: RunsCompareRequest, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    try:
        if not is_admin(user):
            visible_pids = {p["id"] for p in db.list_projects(user_id=user["id"], is_admin=False)}
            for rid in req.run_ids:
                r = db.get_run(rid)
                if r and r.get("owner_id") != user["id"] and r["project_id"] not in visible_pids:
                    raise HTTPException(status_code=403, detail=f"Access denied to run {rid}")
        return compare_runs(db, req.run_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/runs/compare/export")
def export_runs_comparison_route(run_ids: str, user: Annotated[dict[str, Any], Depends(_current_user)], format: str = "markdown") -> Response:
    ids = [s.strip() for s in run_ids.split(",") if s.strip()]
    try:
        comp = compare_runs(db, ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    db.add_audit(user["id"], "export_comparison", ",".join(ids[:10]), {"format": format})
    if format == "json":
        return Response(content=json.dumps(comp, indent=2), media_type="application/json")
    return Response(content=comparison_to_markdown(comp), media_type="text/markdown")


@app.get("/api/runs/{run_id}")
def get_run(run_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    if not is_admin(user) and run.get("owner_id") != user["id"]:
        proj = db.get_project(run["project_id"])
        assert_project_access(proj, user, "viewer", db=db, ip=_client_ip(request))
    return run


@app.get("/api/queue")
def get_queue_route(user: Annotated[dict[str, Any], Depends(_current_user)]) -> list[dict]:
    jobs = db.list_queue_jobs()
    if is_admin(user):
        return jobs
    return [j for j in jobs if j["user_id"] == user["id"] or j["state"] in ("running", "queued")]


@app.post("/api/queue/{job_id}/priority")
def set_queue_priority_route(job_id: str, req: QueuePriorityRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    if not is_admin(user):
        raise HTTPException(status_code=403, detail="Admin role required to change queue priority")
    job = run_manager.set_job_priority(job_id, req.priority)
    if job is None:
        raise HTTPException(status_code=404, detail="Queue job not found")
    db.add_audit(user["id"], "queue_priority", job_id, {"priority": req.priority}, ip=_client_ip(request))
    return job


# --- Path-Jailed Per-User Workspace Files (FR-M14-02 / FR-M14-06 / T6) ---


@app.get("/api/workspace/files")
def list_workspace_files(user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    ws = user_workspace_dir(db.data_dir, user["id"])
    files = [
        {"path": str(p.relative_to(ws)).replace("\\", "/"), "bytes": p.stat().st_size}
        for p in sorted(ws.rglob("*"))
        if p.is_file()
    ]
    return {"workspace": user["id"], "files": files, "storage": compute_user_usage_bytes(db, user["id"])}


@app.get("/api/workspace/read")
def read_workspace_file(path: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    ws = user_workspace_dir(db.data_dir, user["id"])
    try:
        resolved = safe_resolve_under(ws, path, db=db, user_id=user["id"], ip=_client_ip(request))
    except PathJailError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(status_code=404, detail="File not found in workspace")
    return {"path": path, "content": resolved.read_text(encoding="utf-8", errors="replace")}


@app.post("/api/workspace/write")
def write_workspace_file(req: WorkspaceWriteRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    ws = user_workspace_dir(db.data_dir, user["id"])
    ip = _client_ip(request)
    try:
        resolved = safe_resolve_under(ws, req.path, db=db, user_id=user["id"], ip=ip)
        raw = req.content.encode("utf-8")
        enforce_user_quota(db, user["id"], len(raw), ip=ip)
    except PathJailError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except QuotaExceededError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_bytes(raw)
    return {"path": req.path, "bytes": len(raw)}


# --- Admin Audit Log, Encrypted Settings & GC (FR-M14-05 / FR-M14-07 / FR-M14-08) ---


@app.get("/api/admin/audit")
def get_admin_audit(
    user: Annotated[dict[str, Any], Depends(_current_user)],
    action: str | None = None,
    user_id: str | None = None,
    limit: int = 100,
) -> list[dict]:
    if not is_admin(user):
        raise HTTPException(status_code=403, detail="Admin role required")
    return db.query_audit(action=action or None, user_id=user_id or None, limit=limit)


@app.get("/api/admin/settings")
def get_admin_settings_route(user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    if not is_admin(user):
        raise HTTPException(status_code=403, detail="Admin role required")
    return get_masked_settings(db)


@app.patch("/api/admin/settings")
def patch_admin_settings_route(req: AdminSettingsRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    if not is_admin(user):
        raise HTTPException(status_code=403, detail="Admin role required")
    return update_settings(db, user["id"], req.model_dump(exclude_none=True), ip=_client_ip(request))


@app.post("/api/admin/gc")
def admin_gc_route(user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    if not is_admin(user):
        raise HTTPException(status_code=403, detail="Admin role required")
    return run_garbage_collection(db, user["id"])


@app.get("/api/admin/isolation-hardening")
def admin_isolation_hardening_route(user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    if not is_admin(user):
        raise HTTPException(status_code=403, detail="Admin role required")
    return get_isolation_hardening_spec(db.data_dir)


# --- Phase 7: AI Copilot (M09 / §14) ---


@app.get("/api/copilot/tools")
def copilot_tools() -> dict[str, Any]:
    return {"tools": TOOL_SCHEMAS}


@app.post("/api/copilot/test-connection")
def copilot_test_connection_route(
    req: CopilotTestConnectionRequest,
    user: Annotated[dict[str, Any], Depends(_current_user)],
) -> dict[str, Any]:
    return test_llm_connection(db, endpoint=req.llm_endpoint, model=req.llm_model, api_key=req.llm_api_key)


@app.post("/api/copilot/chat")
def copilot_chat_route(
    req: CopilotChatRequest,
    request: Request,
    user: Annotated[dict[str, Any], Depends(_current_user)],
) -> dict[str, Any]:
    proj = db.get_project(req.project_id) if req.project_id else None
    if proj:
        assert_project_access(proj, user, "viewer", db=db, ip=_client_ip(request))
    return run_copilot_chat(
        db,
        user=user,
        project_id=req.project_id,
        graph=req.graph.model_dump(),
        task_card=req.task_card.model_dump() if req.task_card else (proj or {}).get("task_card"),
        dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else (proj or {}).get("dataset_draft"),
        prompt=req.prompt,
        preset=req.preset,
        selected_node_id=req.selected_node_id,
        target=req.target,
        offline_only=req.offline_only,
        pasted_excerpt=req.pasted_excerpt,
        project_name=(proj or {}).get("name", "LayerLab Architecture"),
    )


@app.post("/api/copilot/stream")
def copilot_stream_route(
    req: CopilotChatRequest,
    request: Request,
    user: Annotated[dict[str, Any], Depends(_current_user)],
) -> StreamingResponse:
    proj = db.get_project(req.project_id) if req.project_id else None
    if proj:
        assert_project_access(proj, user, "viewer", db=db, ip=_client_ip(request))
    result = run_copilot_chat(
        db,
        user=user,
        project_id=req.project_id,
        graph=req.graph.model_dump(),
        task_card=req.task_card.model_dump() if req.task_card else (proj or {}).get("task_card"),
        dataset_draft=req.dataset_draft.model_dump() if req.dataset_draft else (proj or {}).get("dataset_draft"),
        prompt=req.prompt,
        preset=req.preset,
        selected_node_id=req.selected_node_id,
        target=req.target,
        offline_only=req.offline_only,
        pasted_excerpt=req.pasted_excerpt,
        project_name=(proj or {}).get("name", "LayerLab Architecture"),
    )
    return StreamingResponse(stream_copilot_events(result), media_type="text/event-stream")


@app.websocket("/ws/copilot/{project_id}")
async def ws_copilot(ws: WebSocket, project_id: str) -> None:
    await ws.accept()
    user = db.get_local_user()
    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            proj = db.get_project(project_id)
            if not proj:
                await ws.send_json({"event": "error", "error": "Project not found"})
                continue
            res = run_copilot_chat(
                db,
                user=user,
                project_id=project_id,
                graph=msg.get("graph") or proj["graph"],
                task_card=msg.get("task_card") or proj.get("task_card"),
                dataset_draft=msg.get("dataset_draft") or proj.get("dataset_draft"),
                prompt=str(msg.get("prompt") or "Explain architecture"),
                preset=msg.get("preset"),
                selected_node_id=msg.get("selected_node_id"),
                target=str(msg.get("target") or "keras"),
                offline_only=bool(msg.get("offline_only", False)),
                project_name=proj.get("name", "LayerLab Architecture"),
            )
            for ev in stream_copilot_events(res):
                await ws.send_text(ev)
    except WebSocketDisconnect:
        return


@app.post("/api/copilot/patch/validate")
def copilot_validate_patch_route(
    req: CopilotPatchRequest,
    user: Annotated[dict[str, Any], Depends(_current_user)],
) -> dict[str, Any]:
    try:
        res = apply_json_patch_to_graph(
            req.graph.model_dump(),
            req.patch,
            task_card=req.task_card.model_dump() if req.task_card else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "valid": res["valid"],
        "errors": res["errors"],
        "warnings": res["warnings"],
        "candidate_graph": res["candidate_graph"],
    }


@app.post("/api/copilot/patch/apply")
def copilot_apply_patch_route(
    req: CopilotPatchRequest,
    request: Request,
    user: Annotated[dict[str, Any], Depends(_current_user)],
) -> dict[str, Any]:
    try:
        res = apply_json_patch_to_graph(
            req.graph.model_dump(),
            req.patch,
            task_card=req.task_card.model_dump() if req.task_card else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not res["valid"]:
        raise HTTPException(status_code=422, detail="Patch failed engine validation and cannot be accepted (FR-M09-06)")

    if req.project_id:
        proj = db.get_project(req.project_id)
        if proj:
            assert_project_access(proj, user, "editor", db=db, ip=_client_ip(request))
            assert_project_write_lock(db, proj, user, ip=_client_ip(request))
            if proj.get("current_version_id"):
                db.autosave_draft(proj["current_version_id"], res["candidate_graph"], proj.get("dataset_draft"))
    if req.audit_id:
        db.mark_copilot_patch_accepted(req.audit_id, user["id"], True)
    db.add_audit(user["id"], "copilot_patch_accept", req.project_id or "draft", {"ops": len(req.patch)}, ip=_client_ip(request))
    return {"accepted": True, "graph": res["candidate_graph"], "eval": res["eval"]}


@app.get("/api/copilot/audit")
def list_copilot_audit_route(
    user: Annotated[dict[str, Any], Depends(_current_user)],
    project_id: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    return db.list_copilot_audit(user_id=user["id"], project_id=project_id, limit=limit)


@app.delete("/api/copilot/audit")
def clear_copilot_audit_route(
    user: Annotated[dict[str, Any], Depends(_current_user)],
    project_id: str | None = None,
) -> dict[str, int]:
    deleted = db.clear_copilot_audit(user_id=user["id"], project_id=project_id)
    return {"deleted": deleted}


@app.patch("/api/projects/{project_id}/copilot-opt-out")
def set_project_copilot_opt_out_route(
    project_id: str,
    req: CopilotOptOutRequest,
    request: Request,
    user: Annotated[dict[str, Any], Depends(_current_user)],
) -> dict[str, Any]:
    proj = db.get_project(project_id)
    assert_project_access(proj, user, "editor", db=db, ip=_client_ip(request))
    db.set_project_copilot_opt_out(project_id, req.opt_out)
    return {"project_id": project_id, "copilot_audit_opt_out": req.opt_out}


@app.get("/api/runs/{run_id}/propagation")
def get_run_propagation(run_id: str) -> dict:
    rep = run_manager.get_run_propagation(run_id)
    if rep is None:
        raise HTTPException(status_code=404, detail="No propagation snapshot available for this run")
    return rep


@app.post("/api/runs/{run_id}/stop")
def stop_run(run_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    if not is_admin(user) and run.get("owner_id") != user["id"]:
        proj = db.get_project(run["project_id"])
        assert_project_access(proj, user, "editor", db=db, ip=_client_ip(request))
    try:
        cancelled = run_manager.cancel_run(run_id)
        db.add_audit(user["id"], "run_stop", run_id, {}, ip=_client_ip(request))
        return cancelled
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/runs/{run_id}/evaluate-test")
def evaluate_test(run_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict:
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    if not is_admin(user) and run.get("owner_id") != user["id"]:
        proj = db.get_project(run["project_id"])
        assert_project_access(proj, user, "editor", db=db, ip=_client_ip(request))
    try:
        res = run_manager.evaluate_test_split(run_id)
        db.add_audit(user["id"], "run_eval_test", run_id, {"test_eval_count": res.get("test_eval_count")}, ip=_client_ip(request))
        return res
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
    entries = model_cache.list_entries()
    return {
        "settings": model_cache.get_settings(),
        "entries": entries,
        "total_size_bytes": sum(int(e.get("size_bytes", 0) or 0) for e in entries),
    }


@app.delete("/api/import/cache")
def clear_model_cache(request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict[str, Any]:
    res = model_cache.clear_cache()
    db.add_audit(user["id"], "clear_model_cache", "cache", res, ip=_client_ip(request))
    return res


@app.patch("/api/import/cache/settings")
def update_cache_settings(req: CacheSettingsRequest) -> dict[str, Any]:
    return model_cache.update_settings(offline_mode=req.offline_mode)


@app.post("/api/import/cache/{model_id:path}/download")
def download_cached_model(
    model_id: str,
    request: Request,
    user: Annotated[dict[str, Any], Depends(_current_user)],
    req: DownloadCacheRequest | None = None,
) -> dict[str, Any]:
    try:
        entry = model_cache.download_zoo_weights(
            model_id,
            hf_token=req.hf_token if req else None,
            prefer_remote=req.prefer_remote if req else True,
            force=req.force if req else False,
        )
        db.add_audit(user["id"], "download_model_weights", model_id, {"size_bytes": entry.get("size_bytes", 0)}, ip=_client_ip(request))
        return {"downloaded": True, "entry": entry}
    except (ValueError, ImportSecurityError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/import/cache/{model_id:path}/verify")
def verify_cached_model(model_id: str) -> dict[str, Any]:
    try:
        return model_cache.verify_integrity(model_id)
    except (ValueError, ImportSecurityError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/import/cache/{model_id:path}")
def prune_cached_model(model_id: str, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict[str, Any]:
    removed = model_cache.prune_entry(model_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Model not found in local cache")
    db.add_audit(user["id"], "delete_model_weights", model_id, {}, ip=_client_ip(request))
    return {"deleted": True, "model_id": model_id}


@app.post("/api/import/zoo")
def import_from_zoo(req: ImportZooRequest, request: Request, user: Annotated[dict[str, Any], Depends(_current_user)]) -> dict[str, Any]:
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
        "imported_at": user.get("created_at", ""),
    }
    proj = db.create_imported_project(
        name=req.project_name or f"Imported {req.model_id.split('/')[-1]}",
        graph=result["graph"],
        dataset_draft=result["dataset_draft"],
        import_provenance=provenance,
        owner_id=user["id"],
    )
    db.add_audit(user["id"], "import_zoo", proj["id"], {"model_id": req.model_id}, ip=_client_ip(request))
    return {"project": proj, "import_report": result}


@app.post("/api/import/upload")
async def import_uploaded_model(
    request: Request,
    user: Annotated[dict[str, Any], Depends(_current_user)],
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
        owner_id=user["id"],
    )
    db.add_audit(user["id"], "import_upload", proj["id"], {"source_format": result["source_format"]}, ip=_client_ip(request))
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
