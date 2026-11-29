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
                """
            )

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
            "dataset_draft": json.loads(row["dataset_draft_json"]) if row["dataset_draft_json"] else None,
            "task_card": json.loads(row["task_card_json"]) if row["task_card_json"] else None,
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
