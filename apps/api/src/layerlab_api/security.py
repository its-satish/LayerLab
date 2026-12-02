"""Phase 6 (M14) Security: Argon2id accounts, JWT/CSRF auth, ACLs, locks, quotas, path jail, encrypted settings, audit."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from cryptography.fernet import Fernet, InvalidToken
from fastapi import HTTPException, Request

from .db import ProjectDatabase

_ARGON2 = PasswordHasher(type=__import__("argon2").Type.ID)
_SECRET_LOCK = threading.Lock()
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, deque[float]] = {}

ACCESS_TTL_SEC = 15 * 60
REFRESH_TTL_SEC = 7 * 24 * 3600
LOCK_LEASE_SEC = 60.0

ADMIN_ROLES = {"admin", "owner"}

ISOLATION_RESIDUAL_RISK = (
    "P7 Tiered Isolation: application ACLs, jailed per-user workspaces, sanitized subprocess env (secrets/proxies stripped), "
    "process-tree kill, quotas, and audit logging active; container/per-user OS account isolation templates included for LAN deployment."
)


def get_isolation_hardening_spec(data_dir: Path) -> dict[str, Any]:
    """Return P7 OS-account & container hardening blueprint + workspace migration readiness (FR-M14-12 / §19.2)."""
    return {
        "tier": "P7-hardened",
        "enforced_controls": [
            "per_user_path_jail",
            "symlink_escape_rejection",
            "sanitized_worker_subprocess_env",
            "secret_env_var_stripping",
            "process_group_tree_kill",
            "encrypted_llm_api_key_at_rest",
            "argon2id_jwt_csrf_rate_limit",
            "prompt_injection_and_dataset_isolation",
        ],
        "os_account_template": {
            "linux_rootless_podman": (
                f"podman run --rm --read-only --cap-drop=ALL --security-opt=no-new-privileges "
                f"-v {data_dir}/workspaces/{{user_id}}:/workspace:Z layerlab-worker:latest"
            ),
            "windows_service_sid": "sc.exe sidtype LayerLabWorker unrestricted && icacls data\\workspaces\\<user_id> /inheritance:r",
            "migration_steps": [
                "1. Pause queued worker runs via /api/queue.",
                "2. Provision per-user workspace directories with strict ACLs (chmod 0700 / icacls inheritance removed).",
                "3. Bind mounted volume /workspace per user container or Windows service account.",
                "4. Verify existing SQLite workspace_path references remain under jailed user workspace root.",
            ],
        },
        "residual_risk": ISOLATION_RESIDUAL_RISK,
    }


class PathJailError(PermissionError):
    """Raised when a user path attempts traversal, symlink escape, or cross-tenant access."""


class QuotaExceededError(ValueError):
    """Raised when a user's stored artifacts + datasets exceed their configured quota."""


def is_admin(user: dict[str, Any] | None) -> bool:
    return bool(user and str(user.get("role", "")).lower() in ADMIN_ROLES)


def hash_password(password: str) -> str:
    if len(password) < 4:
        raise ValueError("Password must be at least 4 characters.")
    return _ARGON2.hash(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    if not password_hash:
        return False
    try:
        return _ARGON2.verify(password_hash, password)
    except VerifyMismatchError:
        return False


def _get_secret_bytes(data_dir: Path) -> bytes:
    secret_file = (data_dir / ".layerlab_secret").resolve()
    with _SECRET_LOCK:
        if secret_file.exists():
            raw = secret_file.read_bytes().strip()
            if len(raw) >= 32:
                return raw
        data_dir.mkdir(parents=True, exist_ok=True)
        raw = secrets.token_bytes(32)
        secret_file.write_bytes(raw)
        return raw


def _fernet(data_dir: Path) -> Fernet:
    digest = hashlib.sha256(_get_secret_bytes(data_dir)).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_secret(data_dir: Path, plaintext: str) -> str:
    return _fernet(data_dir).encrypt(plaintext.encode("utf-8")).decode("ascii")


def decrypt_secret(data_dir: Path, ciphertext: str) -> str | None:
    try:
        return _fernet(data_dir).decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except (InvalidToken, ValueError):
        return None


def mask_secret(plaintext: str | None) -> str | None:
    if not plaintext:
        return None
    tail = plaintext[-4:] if len(plaintext) >= 4 else "****"
    return f"****{tail}"


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(s: str) -> bytes:
    pad = "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode(s + pad)


def issue_access_token(data_dir: Path, user_id: str, role: str, ttl_sec: int = ACCESS_TTL_SEC) -> str:
    now = int(time.time())
    header = _b64u_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload = _b64u_encode(
        json.dumps({"sub": user_id, "role": role, "iat": now, "exp": now + ttl_sec}, separators=(",", ":")).encode("utf-8")
    )
    msg = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(_get_secret_bytes(data_dir), msg, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64u_encode(sig)}"


def verify_access_token(data_dir: Path, token: str) -> dict[str, Any] | None:
    parts = token.split(".")
    if len(parts) != 3:
        return None
    msg = f"{parts[0]}.{parts[1]}".encode("ascii")
    expected = hmac.new(_get_secret_bytes(data_dir), msg, hashlib.sha256).digest()
    try:
        got = _b64u_decode(parts[2])
        if not hmac.compare_digest(expected, got):
            return None
        payload = json.loads(_b64u_decode(parts[1]).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        return payload
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def issue_refresh_token() -> tuple[str, str]:
    raw = secrets.token_urlsafe(36)
    return raw, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def check_rate_limit(bucket: str, key: str, max_calls: int = 30, window_sec: float = 60.0) -> None:
    now = time.time()
    bkey = f"{bucket}:{key}"
    with _RATE_LOCK:
        dq = _RATE_BUCKETS.setdefault(bkey, deque())
        while dq and now - dq[0] > window_sec:
            dq.popleft()
        if len(dq) >= max_calls:
            raise HTTPException(status_code=429, detail=f"Rate limit exceeded for {bucket}. Retry shortly.")
        dq.append(now)


def safe_resolve_under(
    base_dir: Path,
    user_path: str,
    *,
    db: ProjectDatabase | None = None,
    user_id: str | None = None,
    ip: str | None = None,
) -> Path:
    """Resolve user-supplied relative path under base_dir, denying traversal, drive letters, and symlink escapes (FR-M14-06)."""
    raw = (user_path or "").strip()
    bad = False
    reason = ""
    if not raw or "\x00" in raw:
        bad, reason = True, "empty or null byte"
    elif raw.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", raw):
        bad, reason = True, "absolute or drive-qualified path"
    else:
        norm = raw.replace("\\", "/")
        segs = [s for s in norm.split("/") if s not in ("", ".")]
        if not segs or any(s == ".." for s in segs):
            bad, reason = True, "parent traversal segment"
        else:
            root = base_dir.resolve()
            candidate = root
            for s in segs:
                candidate = candidate / s
                if candidate.is_symlink():
                    try:
                        candidate.resolve().relative_to(root)
                    except ValueError:
                        bad, reason = True, "symlink escape"
                        break
            if not bad:
                resolved = candidate.resolve()
                try:
                    resolved.relative_to(root)
                    return resolved
                except ValueError:
                    bad, reason = True, "resolved path outside jail"

    if db is not None:
        db.add_audit(user_id, "path_jail_denied", raw[:200], {"reason": reason, "jail": str(base_dir)}, ip=ip)
    raise PathJailError(f"Path jail denied '{user_path}' ({reason}).")


def user_workspace_dir(data_dir: Path, user_id: str) -> Path:
    safe_uid = re.sub(r"[^a-zA-Z0-9_-]", "_", user_id)
    p = (data_dir / "users" / safe_uid).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def compute_user_usage_bytes(db: ProjectDatabase, user_id: str) -> dict[str, int]:
    ds_bytes = 0
    for d in db.list_datasets(user_id=user_id, is_admin=False):
        sp = d.get("storage_path")
        if sp:
            p = Path(sp)
            try:
                # Count managed storage inside data_dir (don't count external read-only local folders)
                p.resolve().relative_to(db.data_dir.resolve())
                ds_bytes += _dir_size_bytes(p)
            except ValueError:
                pass
    run_bytes = 0
    ws_dir = db.data_dir / "users" / re.sub(r"[^a-zA-Z0-9_-]", "_", user_id)
    if ws_dir.exists():
        ws_bytes = _dir_size_bytes(ws_dir)
    else:
        ws_bytes = 0
    for r in db.list_runs():
        if r.get("owner_id") == user_id:
            run_bytes += _dir_size_bytes(Path(r["artifact_dir"]))
    used = ds_bytes + run_bytes + ws_bytes
    u = db.get_user(user_id)
    quota = int(u["quota_bytes"]) if u else 10_737_418_240
    return {"used_bytes": used, "dataset_bytes": ds_bytes, "artifact_bytes": run_bytes, "workspace_bytes": ws_bytes, "quota_bytes": quota}


def enforce_user_quota(
    db: ProjectDatabase,
    user_id: str,
    incoming_bytes: int,
    *,
    ip: str | None = None,
) -> dict[str, int]:
    usage = compute_user_usage_bytes(db, user_id)
    if usage["used_bytes"] + max(0, incoming_bytes) > usage["quota_bytes"]:
        db.add_audit(
            user_id,
            "quota_exceeded",
            "storage",
            {"used_bytes": usage["used_bytes"], "incoming_bytes": incoming_bytes, "quota_bytes": usage["quota_bytes"]},
            ip=ip,
        )
        raise QuotaExceededError(
            f"Storage quota exceeded ({usage['used_bytes']} + {incoming_bytes} > {usage['quota_bytes']} bytes). Delete unused datasets/runs or ask admin to raise quota."
        )
    return usage


def run_garbage_collection(db: ProjectDatabase, actor_user_id: str) -> dict[str, Any]:
    """Delete unreferenced dataset directories and orphan run artifact directories (FR-M14-05)."""
    valid_ds_paths = {Path(d["storage_path"]).resolve() for d in db.list_datasets(is_admin=True) if d.get("storage_path")}
    valid_run_paths = {Path(r["artifact_dir"]).resolve() for r in db.list_runs() if r.get("artifact_dir")}
    removed_dirs: list[str] = []
    reclaimed_bytes = 0

    for sub, valid_set in (("datasets", valid_ds_paths), ("runs", valid_run_paths)):
        root = (db.data_dir / sub).resolve()
        if not root.exists():
            continue
        for child in root.iterdir():
            if child.is_dir() and child.resolve() not in valid_set:
                sz = _dir_size_bytes(child)
                shutil.rmtree(child, ignore_errors=True)
                removed_dirs.append(str(child.name))
                reclaimed_bytes += sz

    db.add_audit(actor_user_id, "admin_gc", "storage", {"removed_count": len(removed_dirs), "reclaimed_bytes": reclaimed_bytes})
    return {"removed": removed_dirs, "removed_count": len(removed_dirs), "reclaimed_bytes": reclaimed_bytes}


def get_masked_settings(db: ProjectDatabase) -> dict[str, Any]:
    raw = db.get_all_settings()
    key_entry = raw.get("llm_api_key")
    masked_key: str | None = None
    if key_entry and key_entry.get("value"):
        dec = decrypt_secret(db.data_dir, str(key_entry["value"])) if key_entry.get("encrypted") else str(key_entry["value"])
        masked_key = mask_secret(dec)
    return {
        "llm_endpoint": raw.get("llm_endpoint", {}).get("value", "https://api.openai.com/v1"),
        "llm_model": raw.get("llm_model", {}).get("value", "gpt-4o-mini"),
        "llm_api_key_configured": bool(masked_key),
        "llm_api_key_masked": masked_key,
        "copilot_context_window": int(raw.get("copilot_context_window", {}).get("value", 8192)),
        "copilot_temperature": float(raw.get("copilot_temperature", {}).get("value", 0.2)),
        "default_quota_bytes": int(raw.get("default_quota_bytes", {}).get("value", 10_737_418_240)),
        "default_concurrency_limit": int(raw.get("default_concurrency_limit", {}).get("value", 1)),
        "cache_dir": str(raw.get("cache_dir", {}).get("value", str((db.data_dir / "model_cache").resolve()))),
        "isolation_policy": ISOLATION_RESIDUAL_RISK,
    }


def get_decrypted_llm_config(db: ProjectDatabase) -> dict[str, Any]:
    """Server-only helper returning decrypted LLM config; NEVER return api_key in API responses or copilot tools."""
    raw = db.get_all_settings()
    key_entry = raw.get("llm_api_key")
    api_key = ""
    if key_entry and key_entry.get("value"):
        dec = decrypt_secret(db.data_dir, str(key_entry["value"])) if key_entry.get("encrypted") else str(key_entry["value"])
        api_key = (dec or "").strip()
    return {
        "endpoint": str(raw.get("llm_endpoint", {}).get("value", "https://api.openai.com/v1")).strip(),
        "model": str(raw.get("llm_model", {}).get("value", "gpt-4o-mini")).strip(),
        "api_key": api_key,
        "context_window": int(raw.get("copilot_context_window", {}).get("value", 8192)),
        "temperature": float(raw.get("copilot_temperature", {}).get("value", 0.2)),
    }


def update_settings(db: ProjectDatabase, actor_user_id: str, updates: dict[str, Any], ip: str | None = None) -> dict[str, Any]:
    changed_keys: list[str] = []
    for k in (
        "llm_endpoint",
        "llm_model",
        "copilot_context_window",
        "copilot_temperature",
        "default_quota_bytes",
        "default_concurrency_limit",
        "cache_dir",
    ):
        if k in updates and updates[k] is not None:
            db.set_setting(k, updates[k], encrypted=False)
            changed_keys.append(k)
    if updates.get("llm_api_key"):
        ct = encrypt_secret(db.data_dir, str(updates["llm_api_key"]).strip())
        db.set_setting("llm_api_key", ct, encrypted=True)
        changed_keys.append("llm_api_key")
    db.add_audit(actor_user_id, "admin_settings", "app_settings", {"changed_keys": changed_keys}, ip=ip)
    return get_masked_settings(db)


def resolve_request_user(request: Request, db: ProjectDatabase) -> dict[str, Any]:
    """Authenticate Bearer JWT or HttpOnly cookie (+ CSRF on mutating cookie calls), with zero-friction solo local fallback."""
    auth_hdr = request.headers.get("authorization") or ""
    cookie_tok = request.cookies.get("layerlab_access")
    require_auth = os.environ.get("LAYERLAB_REQUIRE_AUTH", "0") == "1"

    token: str | None = None
    via_cookie = False
    if auth_hdr.lower().startswith("bearer "):
        token = auth_hdr[7:].strip()
    elif cookie_tok:
        token = cookie_tok
        via_cookie = True

    if token:
        payload = verify_access_token(db.data_dir, token)
        if payload is None:
            raise HTTPException(status_code=401, detail="Invalid or expired access token")
        user = db.get_user(str(payload["sub"]))
        if not user or not user.get("is_active", True):
            raise HTTPException(status_code=401, detail="User account inactive or missing")
        if via_cookie and request.method in ("POST", "PUT", "PATCH", "DELETE"):
            csrf_cookie = request.cookies.get("layerlab_csrf") or ""
            csrf_hdr = request.headers.get("x-csrf-token") or ""
            if not csrf_cookie or not csrf_hdr or not hmac.compare_digest(csrf_cookie, csrf_hdr):
                db.add_audit(user["id"], "csrf_denied", request.url.path, {"method": request.method}, ip=request.client.host if request.client else None)
                raise HTTPException(status_code=403, detail="CSRF token missing or invalid")
        return user

    if require_auth:
        raise HTTPException(status_code=401, detail="Authentication required")
    return db.get_local_user()


def get_project_role(project: dict[str, Any], user: dict[str, Any]) -> str | None:
    if project.get("owner_id") == user["id"]:
        return "owner"
    acl = project.get("acl") or {}
    if user["id"] in acl:
        return str(acl[user["id"]])
    return None


def assert_project_access(
    project: dict[str, Any] | None,
    user: dict[str, Any],
    min_role: str = "viewer",
    *,
    db: ProjectDatabase | None = None,
    ip: str | None = None,
) -> str:
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    rank = {"viewer": 1, "editor": 2, "owner": 3}
    role = get_project_role(project, user)
    if role is None or rank.get(role, 0) < rank.get(min_role, 1):
        if db is not None:
            db.add_audit(user["id"], "acl_denied", project["id"], {"required": min_role, "actual": role}, ip=ip)
        raise HTTPException(status_code=403, detail=f"Access denied: requires '{min_role}' permission on project '{project['name']}'.")
    return role


def assert_project_write_lock(
    db: ProjectDatabase,
    project: dict[str, Any],
    user: dict[str, Any],
    *,
    ip: str | None = None,
) -> dict[str, Any]:
    """Enforce coarse edit lease on mutating operations (FR-M14-04 / T7)."""
    ok, lock_info = db.acquire_project_lock(project["id"], user["id"], lease_sec=LOCK_LEASE_SEC)
    if not ok:
        db.add_audit(
            user["id"],
            "lock_denied",
            project["id"],
            {"held_by": lock_info.get("user_id")},
            ip=ip,
        )
        holder = lock_info.get("display_name") or lock_info.get("user_id")
        raise HTTPException(
            status_code=423,
            detail=f"Project is currently locked for editing by {holder}. You are in read-only mode — use Fork Project to edit.",
        )
    return lock_info
