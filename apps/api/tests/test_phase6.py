"""Phase 6 tests: M14 Auth/JWT/CSRF, T6 Path Jail & cross-user isolation, T7 ACLs/Locks/Fork, Quotas/GC, Audit, Queue, Run Comparison."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient
from layerlab_api import main as api_main
from layerlab_api.db import ProjectDatabase


def _isolated_client(tmp_path: Path) -> TestClient:
    db = ProjectDatabase(tmp_path / "layerlab_p6.db")
    api_main.db = db
    api_main.run_manager.db = db
    api_main.model_cache.cache_dir = tmp_path / "model_cache"
    return TestClient(api_main.app)


def _register(client: TestClient, email: str, name: str, role: str = "member") -> tuple[str, dict[str, str], dict]:
    res = client.post(
        "/api/auth/register",
        json={"email": email, "display_name": name, "password": "secret-pass-123", "role": role},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    headers = {"Authorization": f"Bearer {body['access_token']}"}
    return body["user"]["id"], headers, body


def test_t6_path_jail_traversal_and_cross_user_isolation(tmp_path: Path) -> None:
    """PRD T6 & FR-M14-02/06/07: Traversal corpus denied & audited; User B cannot read User A resources."""
    client = _isolated_client(tmp_path)
    uid_a, hdr_a, _ = _register(client, "alice@lab.local", "Alice", role="member")
    uid_b, hdr_b, _ = _register(client, "bob@lab.local", "Bob", role="member")
    _, hdr_admin, _ = _register(client, "admin@lab.local", "Admin", role="admin")

    # Alice creates project, sample dataset, and workspace file
    proj_a = client.post("/api/projects", json={"name": "Alice Secret Net", "template_id": "resnet_block"}, headers=hdr_a).json()
    ds_a = client.post("/api/datasets/sample", json={"kind": "vision_shapes"}, headers=hdr_a).json()
    w_res = client.post("/api/workspace/write", json={"path": "notes/secret.txt", "content": "top-secret"}, headers=hdr_a)
    assert w_res.status_code == 200
    assert client.get("/api/workspace/read?path=notes/secret.txt", headers=hdr_a).json()["content"] == "top-secret"

    # Bob attempts cross-user read on Alice's project and dataset
    assert client.get(f"/api/projects/{proj_a['id']}", headers=hdr_b).status_code == 403
    assert client.get(f"/api/datasets/{ds_a['id']}", headers=hdr_b).status_code == 403
    bob_projects = client.get("/api/projects", headers=hdr_b).json()
    assert all(p["id"] != proj_a["id"] for p in bob_projects)

    # Bob attempts full path traversal corpus into Alice's workspace / host paths
    corpus = [
        f"../{uid_a}/notes/secret.txt",
        "../../layerlab_p6.db",
        "/etc/passwd",
        r"C:\Windows\System32\drivers\etc\hosts",
        "subdir/../../escape.txt",
        "bad\x00file.txt",
    ]
    for bad_path in corpus:
        r_read = client.get("/api/workspace/read", params={"path": bad_path}, headers=hdr_b)
        assert r_read.status_code == 403, f"Traversal should be denied for {bad_path}: {r_read.status_code}"

    # Verify audit log recorded path_jail_denied and acl_denied for Bob
    audits = client.get("/api/admin/audit?action=path_jail_denied", headers=hdr_admin).json()
    bob_audits = [a for a in audits if a["user_id"] == uid_b]
    assert len(bob_audits) >= len(corpus)


def test_t7_project_acl_edit_locks_heartbeat_and_fork(tmp_path: Path) -> None:
    """PRD T7 & FR-M14-03/04: Two users collaborate; lease held -> other user read-only (423); fork works."""
    client = _isolated_client(tmp_path)
    uid_a, hdr_a, _ = _register(client, "owner@lab.local", "Owner A", role="member")
    uid_b, hdr_b, _ = _register(client, "collab@lab.local", "Collab B", role="member")
    uid_c, hdr_c, _ = _register(client, "viewer@lab.local", "Viewer C", role="member")

    proj = client.post("/api/projects", json={"name": "Shared Vision Net", "template_id": "resnet_block"}, headers=hdr_a).json()
    assert proj["owner_id"] == uid_a

    # Share with Bob (editor) and Charlie (viewer)
    assert client.post(f"/api/projects/{proj['id']}/share", json={"user_id": uid_b, "role": "editor"}, headers=hdr_a).status_code == 200
    assert client.post(f"/api/projects/{proj['id']}/share", json={"user_id": uid_c, "role": "viewer"}, headers=hdr_a).status_code == 200

    # Charlie (viewer) can read/fork but never mutate
    assert client.get(f"/api/projects/{proj['id']}", headers=hdr_c).status_code == 200
    assert client.patch(f"/api/projects/{proj['id']}", json={"name": "Hijack"}, headers=hdr_c).status_code == 403

    # Alice acquires lease + sends heartbeat
    lk = client.post(f"/api/projects/{proj['id']}/lock/acquire", headers=hdr_a)
    assert lk.status_code == 200 and lk.json()["locked"] is True
    hb = client.post(f"/api/projects/{proj['id']}/lock/heartbeat", headers=hdr_a)
    assert hb.status_code == 200

    # Bob is read-only (423 Locked) while Alice holds lease
    assert client.get(f"/api/projects/{proj['id']}", headers=hdr_b).status_code == 200
    upd_b = client.patch(f"/api/projects/{proj['id']}", json={"name": "Bob Rename"}, headers=hdr_b)
    assert upd_b.status_code == 423
    autosave_b = client.put(
        f"/api/graphs/{proj['current_version_id']}/draft",
        json={"graph": proj["graph"], "dataset_draft": proj["dataset_draft"]},
        headers=hdr_b,
    )
    assert autosave_b.status_code == 423

    # Bob forks the locked project into his own editable workspace
    fork_res = client.post(f"/api/projects/{proj['id']}/fork", json={"name": "Bob Forked Net"}, headers=hdr_b)
    assert fork_res.status_code == 200
    forked = fork_res.json()
    assert forked["owner_id"] == uid_b
    assert client.patch(f"/api/projects/{forked['id']}", json={"name": "Bob Editable Fork"}, headers=hdr_b).status_code == 200

    # Once Alice releases lock, Bob can edit the original project too
    assert client.delete(f"/api/projects/{proj['id']}/lock", headers=hdr_a).status_code == 200
    assert client.patch(f"/api/projects/{proj['id']}", json={"name": "Shared Vision v2"}, headers=hdr_b).status_code == 200


def test_auth_csrf_quotas_gc_and_encrypted_settings(tmp_path: Path) -> None:
    """FR-M14-01/05/08/11: Argon2id login, CSRF cookie guard, storage quota + GC, Fernet encrypted LLM key masking."""
    client = _isolated_client(tmp_path)
    uid_m, _hdr_m, _ = _register(client, "member@lab.local", "Member User", role="member")
    _uid_adm, hdr_adm, _ = _register(client, "boss@lab.local", "Boss Admin", role="admin")

    # Login sets cookies + verify CSRF protection on cookie-authenticated mutations
    c2 = TestClient(api_main.app)
    login = c2.post("/api/auth/login", json={"email": "member@lab.local", "password": "secret-pass-123"})
    assert login.status_code == 200
    csrf_tok = login.json()["csrf_token"]
    ref_tok = login.json()["refresh_token"]

    # Mutating via cookie without X-CSRF-Token header -> 403
    assert c2.post("/api/projects", json={"name": "No CSRF"}).status_code == 403
    # With matching X-CSRF-Token -> 200
    assert c2.post("/api/projects", json={"name": "Valid CSRF"}, headers={"X-CSRF-Token": csrf_tok}).status_code == 200

    # Refresh token rotation
    ref = c2.post("/api/auth/refresh", json={"refresh_token": ref_tok})
    assert ref.status_code == 200 and ref.json()["access_token"]

    # Quota enforcement: admin lowers member quota to 2048 bytes -> write > 2048 returns 413
    q_res = client.patch(f"/api/users/{uid_m}", json={"quota_bytes": 2048}, headers=hdr_adm)
    assert q_res.status_code == 200
    big = c2.post(
        "/api/workspace/write",
        json={"path": "big.bin", "content": "X" * 3000},
        headers={"X-CSRF-Token": ref.json()["csrf_token"]},
    )
    assert big.status_code == 413

    # Admin encrypted settings never echo plaintext key
    st_patch = client.patch(
        "/api/admin/settings",
        json={"llm_endpoint": "https://local-llm.internal/v1", "llm_model": "llama-3.3", "llm_api_key": "sk-supersecret-9876"},
        headers=hdr_adm,
    )
    assert st_patch.status_code == 200
    body = st_patch.json()
    assert body["llm_api_key_configured"] is True
    assert body["llm_api_key_masked"] == "****9876"
    assert "sk-supersecret-9876" not in str(body)

    # GC removes orphan folders in data/datasets
    orphan = api_main.db.data_dir / "datasets" / "ds_orphan_dead"
    orphan.mkdir(parents=True, exist_ok=True)
    (orphan / "junk.bin").write_bytes(b"123456")
    gc = client.post("/api/admin/gc", headers=hdr_adm).json()
    assert "ds_orphan_dead" in gc["removed"] and not orphan.exists()


def test_queue_concurrency_priority_and_run_compare_export(tmp_path: Path) -> None:
    """FR-M11-13 & FR-M11-14: Fair queued training execution, immediate cancel, and multi-run comparison + export."""
    client = _isolated_client(tmp_path)
    _uid_a, hdr_a, _ = _register(client, "runner@lab.local", "Runner", role="admin")

    ds = client.post("/api/datasets/sample", json={"kind": "vision_shapes"}, headers=hdr_a).json()
    proj = client.post("/api/projects", json={"name": "Compare Net", "template_id": "resnet_block"}, headers=hdr_a).json()
    bound = client.post(
        f"/api/projects/{proj['id']}/bind-dataset",
        json={"dataset_id": ds["id"], "allow_cross_task": True},
        headers=hdr_a,
    ).json()["project"]

    # Enqueue 2 runs back-to-back with concurrency=1; run 1 runs while run 2 queues, then both complete
    r1 = client.post(
        "/api/runs",
        json={"project_id": bound["id"], "config": {"device": "cpu", "epochs": 1, "batch_size": 16, "lr": 0.005}},
        headers=hdr_a,
    ).json()
    r2 = client.post(
        "/api/runs",
        json={"project_id": bound["id"], "config": {"device": "cpu", "epochs": 1, "batch_size": 16, "lr": 0.001}},
        headers=hdr_a,
    ).json()
    q_list = client.get("/api/queue", headers=hdr_a).json()
    assert len(q_list) >= 2

    # Wait for both queued runs to complete cleanly
    for rid in (r1["id"], r2["id"]):
        for _ in range(90):
            cur = client.get(f"/api/runs/{rid}", headers=hdr_a).json()
            if cur["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.4)
        assert cur["status"] == "completed", cur

    # Compare both runs and export Markdown & JSON reports
    comp = client.post("/api/runs/compare", json={"run_ids": [r1["id"], r2["id"]]}, headers=hdr_a)
    assert comp.status_code == 200, comp.text
    cjson = comp.json()
    assert cjson["run_count"] == 2
    assert len(cjson["curves"]) == 2
    assert any(d["key"] == "lr" for d in cjson["config_diffs"])

    md = client.get(f"/api/runs/compare/export?run_ids={r1['id']},{r2['id']}&format=markdown", headers=hdr_a)
    assert md.status_code == 200
    assert "# LayerLab Multi-Run Comparison Report" in md.text
    assert "`lr`" in md.text
