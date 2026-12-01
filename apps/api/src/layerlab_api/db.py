from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .templates import TEMPLATES, build_task_card

CURRENT_SCHEMA_VERSION = 1


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def migrate_project_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Schema migration registry for .layerlab project files (FR-M00-05)."""
    version = payload.get("schema_version")
    if version is None or not isinstance(version, int):
        raise ValueError("Missing or non-integer schema_version in .layerlab file")
    if version > CURRENT_SCHEMA_VERSION or version < 1:
        raise ValueError(f"Unsupported .layerlab schema_version={version}; supported: 1..{CURRENT_SCHEMA_VERSION}")
    # v1 -> current is identity; future migrations register v1->v2 etc. here
    return payload


class ProjectDatabase:
    def __init__(self, db_path: Path | None = None) -> None:
        default_dir = Path(os.environ.get("LAYERLAB_DATA_DIR", Path.cwd() / "data"))
        self.db_path = db_path or (default_dir / "layerlab.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_defaults()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    current_version_id TEXT,
                    dataset_draft_json TEXT,
                    task_card_json TEXT,
                    dataset_id TEXT,
                    dataset_profile_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS project_versions (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    graph_json TEXT NOT NULL,
                    draft_graph_json TEXT,
                    catalog_version TEXT NOT NULL,
                    note TEXT NOT NULL,
                    is_snapshot INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS validation_reports (
                    id TEXT PRIMARY KEY,
                    version_id TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    graph_hash TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    task TEXT NOT NULL,
                    status TEXT NOT NULL,
                    profile_json TEXT NOT NULL,
                    preprocess_json TEXT NOT NULL,
                    snapshot_hash TEXT NOT NULL,
                    storage_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS dataset_snapshots (
                    id TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
                    manifest_hash TEXT NOT NULL,
                    manifest_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    version_id TEXT NOT NULL,
                    dataset_id TEXT,
                    snapshot_id TEXT,
                    config_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    device TEXT NOT NULL,
                    pid INTEGER,
                    started_at TEXT,
                    finished_at TEXT,
                    summary_json TEXT,
                    eval_json TEXT,
                    test_eval_count INTEGER NOT NULL DEFAULT 0,
                    artifact_dir TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS run_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                    step INTEGER NOT NULL,
                    epoch INTEGER NOT NULL,
                    split TEXT NOT NULL,
                    loss REAL NOT NULL,
                    lr REAL NOT NULL,
                    throughput REAL NOT NULL DEFAULT 0.0,
                    metrics_json TEXT NOT NULL,
                    ts TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS testbench_corrections (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    corrected_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(projects)").fetchall()}
            if "dataset_id" not in cols:
                conn.execute("ALTER TABLE projects ADD COLUMN dataset_id TEXT")
            if "dataset_profile_json" not in cols:
                conn.execute("ALTER TABLE projects ADD COLUMN dataset_profile_json TEXT")
            if "import_provenance_json" not in cols:
                conn.execute("ALTER TABLE projects ADD COLUMN import_provenance_json TEXT")
            # Crash recovery (FR-M14-10): mark orphaned in-flight runs interrupted on startup
            conn.execute("UPDATE runs SET status = 'interrupted' WHERE status IN ('running', 'queued')")

    def _seed_defaults(self) -> None:
        with self._conn() as conn:
            now = _now_iso()
            conn.execute(
                "INSERT OR IGNORE INTO users (id, email, display_name, role, created_at) VALUES (?, ?, ?, ?, ?)",
                ("user_local", "local@layerlab.local", "Local Researcher", "owner", now),
            )
            count = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
            if count == 0:
                self._create_project_in_conn(
                    conn,
                    name="ResNet Vision Baseline",
                    template_id="resnet_block",
                    dataset_draft=TEMPLATES["resnet_block"]["dataset_draft"],
                )

    def _create_project_in_conn(
        self,
        conn: sqlite3.Connection,
        name: str,
        template_id: str | None = None,
        dataset_draft: dict[str, Any] | None = None,
        explicit_graph: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = _now_iso()
        pid = f"proj_{uuid.uuid4().hex[:10]}"
        vid = f"ver_{uuid.uuid4().hex[:10]}"
        tpl = TEMPLATES.get(template_id) if template_id else None
        draft = dataset_draft if dataset_draft is not None else (tpl["dataset_draft"] if tpl else None)
        task_card = build_task_card(draft)
        graph = explicit_graph if explicit_graph is not None else (tpl["graph"] if tpl else {"nodes": [], "edges": [], "frames": []})

        conn.execute(
            """
            INSERT INTO projects (id, name, owner_id, current_version_id, dataset_draft_json, task_card_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                name,
                "user_local",
                vid,
                json.dumps(draft) if draft else None,
                json.dumps(task_card) if task_card else None,
                now,
                now,
            ),
        )
        conn.execute(
            """
            INSERT INTO project_versions (id, project_id, graph_json, draft_graph_json, catalog_version, note, is_snapshot, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (vid, pid, json.dumps(graph), None, "1.0.0", "Initial version", now, now),
        )
        return self._get_project_in_conn(conn, pid)  # type: ignore[return-value]

    def _get_project_in_conn(self, conn: sqlite3.Connection, project_id: str) -> dict[str, Any] | None:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if row is None:
            return None
        ver = conn.execute("SELECT * FROM project_versions WHERE id = ?", (row["current_version_id"],)).fetchone()
        versions = conn.execute(
            "SELECT id, note, catalog_version, created_at, updated_at, (draft_graph_json IS NOT NULL) AS has_autosave FROM project_versions WHERE project_id = ? ORDER BY created_at DESC",
            (project_id,),
        ).fetchall()
        active_graph = json.loads(ver["draft_graph_json"] or ver["graph_json"]) if ver else {"nodes": [], "edges": [], "frames": []}
        return {
            "id": row["id"],
            "name": row["name"],
            "owner_id": row["owner_id"],
            "current_version_id": row["current_version_id"],
            "has_uncommitted_autosave": bool(ver and ver["draft_graph_json"] is not None),
            "dataset_id": row["dataset_id"],
            "dataset_profile": json.loads(row["dataset_profile_json"]) if row["dataset_profile_json"] else None,
            "dataset_draft": json.loads(row["dataset_draft_json"]) if row["dataset_draft_json"] else None,
            "task_card": json.loads(row["task_card_json"]) if row["task_card_json"] else None,
            "import_provenance": json.loads(row["import_provenance_json"]) if row["import_provenance_json"] else None,
            "graph": active_graph,
            "versions": [dict(v) for v in versions],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_local_user(self) -> dict[str, Any]:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = 'user_local'").fetchone()
            return dict(row)

    def list_projects(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT id, name, current_version_id, dataset_draft_json, created_at, updated_at FROM projects ORDER BY updated_at DESC").fetchall()
            out = []
            for r in rows:
                draft = json.loads(r["dataset_draft_json"]) if r["dataset_draft_json"] else None
                out.append({
                    "id": r["id"],
                    "name": r["name"],
                    "current_version_id": r["current_version_id"],
                    "task": draft["task"] if draft else None,
                    "modality": draft["modality"] if draft else None,
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                })
            return out

    def create_project(self, name: str, template_id: str | None = None, dataset_draft: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._conn() as conn:
            return self._create_project_in_conn(conn, name, template_id, dataset_draft)

    def create_imported_project(
        self,
        name: str,
        graph: dict[str, Any],
        dataset_draft: dict[str, Any] | None,
        import_provenance: dict[str, Any],
    ) -> dict[str, Any]:
        with self._conn() as conn:
            proj = self._create_project_in_conn(conn, name, None, dataset_draft, explicit_graph=graph)
            conn.execute(
                "UPDATE projects SET import_provenance_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(import_provenance), _now_iso(), proj["id"]),
            )
            return self._get_project_in_conn(conn, proj["id"])  # type: ignore[return-value]

    def set_import_provenance(self, project_id: str, import_provenance: dict[str, Any] | None) -> dict[str, Any] | None:
        with self._conn() as conn:
            cur = self._get_project_in_conn(conn, project_id)
            if cur is None:
                return None
            conn.execute(
                "UPDATE projects SET import_provenance_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(import_provenance) if import_provenance is not None else None, _now_iso(), project_id),
            )
            return self._get_project_in_conn(conn, project_id)

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            return self._get_project_in_conn(conn, project_id)

    def update_project(self, project_id: str, name: str | None = None, dataset_draft: dict[str, Any] | None = None) -> dict[str, Any] | None:
        with self._conn() as conn:
            cur = self._get_project_in_conn(conn, project_id)
            if cur is None:
                return None
            now = _now_iso()
            new_name = name if name is not None else cur["name"]
            new_draft = dataset_draft if dataset_draft is not None else cur["dataset_draft"]
            new_card = build_task_card(new_draft)
            conn.execute(
                "UPDATE projects SET name = ?, dataset_draft_json = ?, task_card_json = ?, updated_at = ? WHERE id = ?",
                (new_name, json.dumps(new_draft) if new_draft else None, json.dumps(new_card) if new_card else None, now, project_id),
            )
            return self._get_project_in_conn(conn, project_id)

    def delete_project(self, project_id: str) -> bool:
        with self._conn() as conn:
            res = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            return res.rowcount > 0

    def autosave_draft(self, version_id: str, graph: dict[str, Any], dataset_draft: dict[str, Any] | None = None) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT project_id FROM project_versions WHERE id = ?", (version_id,)).fetchone()
            if row is None:
                return None
            now = _now_iso()
            conn.execute(
                "UPDATE project_versions SET draft_graph_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(graph), now, version_id),
            )
            if dataset_draft is not None:
                card = build_task_card(dataset_draft)
                conn.execute(
                    "UPDATE projects SET dataset_draft_json = ?, task_card_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(dataset_draft), json.dumps(card) if card else None, now, row["project_id"]),
                )
            else:
                conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, row["project_id"]))
            return {"version_id": version_id, "saved_at": now}

    def create_snapshot(self, project_id: str, graph: dict[str, Any], note: str, dataset_draft: dict[str, Any] | None = None) -> dict[str, Any] | None:
        with self._conn() as conn:
            proj = self._get_project_in_conn(conn, project_id)
            if proj is None:
                return None
            now = _now_iso()
            vid = f"ver_{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO project_versions (id, project_id, graph_json, draft_graph_json, catalog_version, note, is_snapshot, created_at, updated_at)
                VALUES (?, ?, ?, NULL, ?, ?, 1, ?, ?)
                """,
                (vid, project_id, json.dumps(graph), "1.0.0", note, now, now),
            )
            if dataset_draft is not None:
                card = build_task_card(dataset_draft)
                conn.execute(
                    "UPDATE projects SET current_version_id = ?, dataset_draft_json = ?, task_card_json = ?, updated_at = ? WHERE id = ?",
                    (vid, json.dumps(dataset_draft), json.dumps(card) if card else None, now, project_id),
                )
            else:
                conn.execute(
                    "UPDATE projects SET current_version_id = ?, updated_at = ? WHERE id = ?",
                    (vid, now, project_id),
                )
            return self._get_project_in_conn(conn, project_id)

    def export_layerlab_file(self, project_id: str) -> dict[str, Any] | None:
        proj = self.get_project(project_id)
        if proj is None:
            return None
        return {
            "schema_version": CURRENT_SCHEMA_VERSION,
            "id": proj["id"],
            "name": proj["name"],
            "catalog_version": "1.0.0",
            "dataset_draft": proj["dataset_draft"],
            "task_card": proj["task_card"],
            "graph": proj["graph"],
            "created_at": proj["created_at"],
            "updated_at": proj["updated_at"],
        }

    def import_layerlab_file(self, payload: dict[str, Any]) -> dict[str, Any]:
        migrated = migrate_project_payload(payload)
        with self._conn() as conn:
            return self._create_project_in_conn(
                conn,
                name=f"{migrated['name']} (Imported)",
                dataset_draft=migrated.get("dataset_draft"),
                explicit_graph=migrated["graph"],
            )

    def save_validation_report(self, version_id: str, tier: str, graph_hash: str, report: dict[str, Any]) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO validation_reports (id, version_id, tier, graph_hash, report_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (f"rep_{uuid.uuid4().hex[:10]}", version_id, tier, graph_hash, json.dumps(report), _now_iso()),
            )

    def get_validation_reports(self, version_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, tier, graph_hash, report_json, created_at FROM validation_reports WHERE version_id = ? ORDER BY created_at DESC LIMIT 20",
                (version_id,),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "tier": r["tier"],
                    "graph_hash": r["graph_hash"],
                    "report": json.loads(r["report_json"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    # ── Phase 3: Datasets, Snapshots, Runs, Metrics, Corrections ──

    @property
    def data_dir(self) -> Path:
        return self.db_path.parent

    def save_dataset(
        self,
        dataset_id: str,
        name: str,
        modality: str,
        task: str,
        status: str,
        profile: dict[str, Any],
        preprocess: dict[str, Any],
        snapshot_hash: str,
        storage_path: str,
        manifest: dict[str, Any],
    ) -> dict[str, Any]:
        now = _now_iso()
        snap_id = f"snap_{uuid.uuid4().hex[:10]}"
        with self._conn() as conn:
            existing = conn.execute("SELECT id, created_at FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE datasets
                    SET name = ?, modality = ?, task = ?, status = ?, profile_json = ?, preprocess_json = ?,
                        snapshot_hash = ?, storage_path = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (name, modality, task, status, json.dumps(profile), json.dumps(preprocess), snapshot_hash, storage_path, now, dataset_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO datasets (id, owner_id, name, modality, task, status, profile_json, preprocess_json, snapshot_hash, storage_path, created_at, updated_at)
                    VALUES (?, 'user_local', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (dataset_id, name, modality, task, status, json.dumps(profile), json.dumps(preprocess), snapshot_hash, storage_path, now, now),
                )
            conn.execute(
                "INSERT INTO dataset_snapshots (id, dataset_id, manifest_hash, manifest_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (snap_id, dataset_id, snapshot_hash, json.dumps(manifest), now),
            )
        return self.get_dataset(dataset_id)  # type: ignore[return-value]

    def list_datasets(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM datasets ORDER BY updated_at DESC").fetchall()
            out = []
            for r in rows:
                out.append({
                    "id": r["id"],
                    "name": r["name"],
                    "modality": r["modality"],
                    "task": r["task"],
                    "status": r["status"],
                    "profile": json.loads(r["profile_json"]),
                    "preprocess": json.loads(r["preprocess_json"]),
                    "snapshot_hash": r["snapshot_hash"],
                    "storage_path": r["storage_path"],
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                })
            return out

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            if r is None:
                return None
            snap = conn.execute(
                "SELECT id, manifest_hash, manifest_json, created_at FROM dataset_snapshots WHERE dataset_id = ? ORDER BY created_at DESC LIMIT 1",
                (dataset_id,),
            ).fetchone()
            return {
                "id": r["id"],
                "name": r["name"],
                "modality": r["modality"],
                "task": r["task"],
                "status": r["status"],
                "profile": json.loads(r["profile_json"]),
                "preprocess": json.loads(r["preprocess_json"]),
                "snapshot_hash": r["snapshot_hash"],
                "storage_path": r["storage_path"],
                "latest_snapshot_id": snap["id"] if snap else None,
                "manifest": json.loads(snap["manifest_json"]) if snap else None,
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }

    def rename_dataset(self, dataset_id: str, name: str) -> dict[str, Any] | None:
        cleaned = name.strip()
        if not cleaned:
            return None
        now = _now_iso()
        with self._conn() as conn:
            r = conn.execute("SELECT profile_json FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            if r is None:
                return None
            profile = json.loads(r["profile_json"])
            profile["name"] = cleaned
            conn.execute(
                "UPDATE datasets SET name = ?, profile_json = ?, updated_at = ? WHERE id = ?",
                (cleaned, json.dumps(profile), now, dataset_id),
            )
            conn.execute(
                "UPDATE projects SET dataset_profile_json = ? WHERE dataset_id = ?",
                (json.dumps(profile), dataset_id),
            )
        return self.get_dataset(dataset_id)

    def delete_dataset(self, dataset_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute("SELECT storage_path FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
            if row is None:
                return False
            conn.execute("UPDATE projects SET dataset_id = NULL, dataset_profile_json = NULL WHERE dataset_id = ?", (dataset_id,))
            conn.execute("DELETE FROM dataset_snapshots WHERE dataset_id = ?", (dataset_id,))
            res = conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
        if res.rowcount > 0 and row["storage_path"]:
            managed_root = (self.db_path.parent / "datasets").resolve()
            try:
                sp = Path(row["storage_path"]).resolve()
                if sp.is_dir() and managed_root in sp.parents:
                    import shutil
                    shutil.rmtree(sp, ignore_errors=True)
            except OSError:
                pass
        return res.rowcount > 0

    def bind_dataset_to_project(
        self,
        project_id: str,
        dataset_id: str,
        profile: dict[str, Any],
        dataset_draft: dict[str, Any],
        task_card: dict[str, Any],
        updated_graph: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        now = _now_iso()
        with self._conn() as conn:
            proj = self._get_project_in_conn(conn, project_id)
            if proj is None:
                return None
            conn.execute(
                """
                UPDATE projects
                SET dataset_id = ?, dataset_profile_json = ?, dataset_draft_json = ?, task_card_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (dataset_id, json.dumps(profile), json.dumps(dataset_draft), json.dumps(task_card), now, project_id),
            )
            if updated_graph is not None and proj["current_version_id"]:
                conn.execute(
                    "UPDATE project_versions SET draft_graph_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(updated_graph), now, proj["current_version_id"]),
                )
            # Mark prior runs stale on dataset swap (PRD §15.5)
            conn.execute(
                "UPDATE runs SET status = 'stale' WHERE project_id = ? AND status = 'completed'",
                (project_id,),
            )
            return self._get_project_in_conn(conn, project_id)

    def create_run(
        self,
        run_id: str,
        project_id: str,
        version_id: str,
        dataset_id: str | None,
        snapshot_id: str | None,
        config: dict[str, Any],
        device: str,
        artifact_dir: str,
        status: str = "queued",
    ) -> dict[str, Any]:
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO runs (id, project_id, version_id, dataset_id, snapshot_id, config_json, status, device, artifact_dir, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, project_id, version_id, dataset_id, snapshot_id, json.dumps(config), status, device, artifact_dir, now),
            )
        return self.get_run(run_id)  # type: ignore[return-value]

    def update_run(
        self,
        run_id: str,
        *,
        status: str | None = None,
        pid: int | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
        summary: dict[str, Any] | None = None,
        eval_report: dict[str, Any] | None = None,
        increment_test_eval: bool = False,
    ) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            new_status = status if status is not None else row["status"]
            new_pid = pid if pid is not None else row["pid"]
            new_started = started_at if started_at is not None else row["started_at"]
            new_finished = finished_at if finished_at is not None else row["finished_at"]
            new_summary = json.dumps(summary) if summary is not None else row["summary_json"]
            new_eval = json.dumps(eval_report) if eval_report is not None else row["eval_json"]
            new_test_count = row["test_eval_count"] + (1 if increment_test_eval else 0)
            conn.execute(
                """
                UPDATE runs
                SET status = ?, pid = ?, started_at = ?, finished_at = ?, summary_json = ?, eval_json = ?, test_eval_count = ?
                WHERE id = ?
                """,
                (new_status, new_pid, new_started, new_finished, new_summary, new_eval, new_test_count, run_id),
            )
        return self.get_run(run_id)

    def add_run_metric(
        self,
        run_id: str,
        step: int,
        epoch: int,
        split: str,
        loss: float,
        lr: float,
        throughput: float,
        metrics: dict[str, Any],
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO run_metrics (run_id, step, epoch, split, loss, lr, throughput, metrics_json, ts)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, step, epoch, split, loss, lr, throughput, json.dumps(metrics), _now_iso()),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if r is None:
                return None
            m_rows = conn.execute(
                "SELECT step, epoch, split, loss, lr, throughput, metrics_json, ts FROM run_metrics WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
            c_rows = conn.execute(
                "SELECT id, filename, predicted_label, corrected_label, confidence, notes, created_at FROM testbench_corrections WHERE run_id = ? ORDER BY created_at DESC",
                (run_id,),
            ).fetchall()
            return {
                "id": r["id"],
                "project_id": r["project_id"],
                "version_id": r["version_id"],
                "dataset_id": r["dataset_id"],
                "snapshot_id": r["snapshot_id"],
                "config": json.loads(r["config_json"]),
                "status": r["status"],
                "device": r["device"],
                "pid": r["pid"],
                "started_at": r["started_at"],
                "finished_at": r["finished_at"],
                "summary": json.loads(r["summary_json"]) if r["summary_json"] else None,
                "eval_report": json.loads(r["eval_json"]) if r["eval_json"] else None,
                "test_eval_count": r["test_eval_count"],
                "artifact_dir": r["artifact_dir"],
                "created_at": r["created_at"],
                "metrics_history": [
                    {
                        "step": m["step"],
                        "epoch": m["epoch"],
                        "split": m["split"],
                        "loss": m["loss"],
                        "lr": m["lr"],
                        "throughput": m["throughput"],
                        "metrics": json.loads(m["metrics_json"]),
                        "ts": m["ts"],
                    }
                    for m in m_rows
                ],
                "corrections": [dict(c) for c in c_rows],
            }

    def list_runs(self, project_id: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if project_id:
                rows = conn.execute("SELECT id FROM runs WHERE project_id = ? ORDER BY created_at DESC", (project_id,)).fetchall()
            else:
                rows = conn.execute("SELECT id FROM runs ORDER BY created_at DESC").fetchall()
            return [r for row in rows if (r := self.get_run(row["id"])) is not None]

    def add_testbench_correction(
        self,
        run_id: str,
        filename: str,
        predicted_label: str,
        corrected_label: str,
        confidence: float,
        notes: str = "",
    ) -> dict[str, Any]:
        cid = f"corr_{uuid.uuid4().hex[:10]}"
        now = _now_iso()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO testbench_corrections (id, run_id, filename, predicted_label, corrected_label, confidence, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, run_id, filename, predicted_label, corrected_label, confidence, notes, now),
            )
            row = conn.execute("SELECT * FROM testbench_corrections WHERE id = ?", (cid,)).fetchone()
            return dict(row)
