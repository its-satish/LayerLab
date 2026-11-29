from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .db import ProjectDatabase
from .diagnostics import collect_diagnostics
from .engine import default_catalog, solve_output_shape
from .models import (
    DatasetDraftModel,
    DraftAutosaveRequest,
    InverseSolveRequestModel,
    LayerLabProjectFile,
    ProjectCreateRequest,
    ProjectUpdateRequest,
    ValidateRequest,
    VersionSnapshotRequest,
)
from .templates import TEMPLATES, build_task_card
from .validation import run_l1_validation, run_l3_validation

app = FastAPI(
    title="LayerLab API",
    version="0.1.0",
    description="Local-first visual neural-architecture studio API (P0+P1)",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db = ProjectDatabase()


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


@app.post("/api/validate/l1")
def validate_l1(req: ValidateRequest) -> dict:
    rep = run_l1_validation(req.graph.model_dump(), req.task_card.model_dump() if req.task_card else None)
    if req.version_id:
        db.save_validation_report(req.version_id, "L1", rep["graph_hash"], rep)
    return rep


@app.post("/api/validate/l3")
def validate_l3(req: ValidateRequest) -> dict:
    rep = run_l3_validation(req.graph.model_dump(), req.task_card.model_dump() if req.task_card else None)
    if req.version_id:
        db.save_validation_report(req.version_id, "L3", rep["graph_hash"], rep)
    return rep


@app.get("/api/validate/reports/{version_id}")
def get_validation_reports(version_id: str) -> list[dict]:
    return db.get_validation_reports(version_id)


@app.post("/api/solve/inverse")
def solve_inverse(req: InverseSolveRequestModel) -> dict:
    return solve_output_shape(req.model_dump())
