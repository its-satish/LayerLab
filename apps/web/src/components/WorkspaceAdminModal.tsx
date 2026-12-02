import React, { useCallback, useEffect, useState } from "react";
import {
  api,
  setAuthToken,
  type AdminSettingsRecord,
  type AuditEntry,
  type IsolationHardeningSpec,
  type ProjectRecord,
  type QueueJobRecord,
  type UserProfile,
} from "../lib/api";
import { GitFork, KeyRound, Lock, RefreshCw, Shield, Trash2, Unlock, Users, X } from "lucide-react";

interface WorkspaceAdminModalProps {
  open: boolean;
  onClose: () => void;
  currentUser: UserProfile | null;
  activeProject: ProjectRecord | null;
  onUserChanged: () => Promise<void>;
  onProjectUpdated: (proj: ProjectRecord) => void;
  onSwitchToForked: (proj: ProjectRecord) => Promise<void>;
}

function fmtBytes(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GiB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
  return `${(bytes / 1024).toFixed(1)} KiB`;
}

export const WorkspaceAdminModal: React.FC<WorkspaceAdminModalProps> = ({
  open,
  onClose,
  currentUser,
  activeProject,
  onUserChanged,
  onProjectUpdated,
  onSwitchToForked,
}) => {
  const [tab, setTab] = useState<"account" | "collab" | "queue" | "admin">("account");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const [users, setUsers] = useState<UserProfile[]>([]);
  const [queueJobs, setQueueJobs] = useState<QueueJobRecord[]>([]);
  const [auditLogs, setAuditLogs] = useState<AuditEntry[]>([]);
  const [settings, setSettings] = useState<AdminSettingsRecord | null>(null);
  const [shareUserId, setShareUserId] = useState("");
  const [shareRole, setShareRole] = useState<"editor" | "viewer" | "owner">("editor");
  const [llmKeyInput, setLlmKeyInput] = useState("");
  const [llmEndpoint, setLlmEndpoint] = useState("");
  const [llmModel, setLlmModel] = useState("");
  const [llmCtxWindow, setLlmCtxWindow] = useState(8192);
  const [llmTemp, setLlmTemp] = useState(0.2);
  const [hardeningSpec, setHardeningSpec] = useState<IsolationHardeningSpec | null>(null);

  const isAdmin = currentUser?.role === "admin" || currentUser?.role === "owner";

  const refreshData = useCallback(async () => {
    setErr(null);
    try {
      const q = await api.listQueue();
      setQueueJobs(q);
      if (isAdmin) {
        const [uList, aList, st, hard] = await Promise.all([
          api.listUsers(),
          api.listAudit({ limit: 50 }),
          api.getAdminSettings(),
          api.getIsolationHardening().catch(() => null),
        ]);
        setUsers(uList);
        setAuditLogs(aList);
        setSettings(st);
        setLlmEndpoint(st.llm_endpoint);
        setLlmModel(st.llm_model);
        setLlmCtxWindow(st.copilot_context_window ?? 8192);
        setLlmTemp(st.copilot_temperature ?? 0.2);
        setHardeningSpec(hard);
        if (!shareUserId && uList.length > 0) {
          const other = uList.find((u) => u.id !== currentUser?.id);
          if (other) setShareUserId(other.id);
        }
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }, [currentUser?.id, isAdmin, shareUserId]);

  useEffect(() => {
    if (open) void refreshData();
  }, [open, refreshData]);

  if (!open) return null;

  const usage = currentUser?.storage;
  const pct = usage && usage.quota_bytes > 0 ? Math.min(100, (usage.used_bytes / usage.quota_bytes) * 100) : 0;

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 90,
        background: "rgba(6,8,12,0.72)",
        backdropFilter: "blur(6px)",
        display: "grid",
        placeItems: "center",
        padding: 16,
      }}
      onClick={onClose}
    >
      <div
        style={{
          width: "min(860px, 96vw)",
          maxHeight: "88vh",
          background: "var(--surface)",
          border: "1px solid var(--border)",
          borderRadius: 12,
          display: "flex",
          flexDirection: "column",
          overflow: "hidden",
          boxShadow: "var(--shadow-elevated)",
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "10px 14px", borderBottom: "1px solid var(--border)" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Shield size={16} color="var(--primary)" />
            <strong>Workspace Security, Collaboration &amp; Queue (P6)</strong>
            {currentUser && (
              <span className="badge mono" style={{ fontSize: 10 }}>
                {currentUser.display_name} ({currentUser.role})
              </span>
            )}
          </div>
          <button className="btn btn-ghost" style={{ height: 26, padding: "0 6px" }} onClick={onClose} aria-label="Close security modal">
            <X size={14} />
          </button>
        </div>

        <div style={{ display: "flex", gap: 6, padding: "8px 14px", borderBottom: "1px solid var(--border)", flexWrap: "wrap" }}>
          <button className={`btn ${tab === "account" ? "btn-primary" : ""}`} style={{ height: 26, fontSize: 11.5 }} onClick={() => setTab("account")}>
            <KeyRound size={12} /> Account &amp; Quota
          </button>
          <button className={`btn ${tab === "collab" ? "btn-primary" : ""}`} style={{ height: 26, fontSize: 11.5 }} onClick={() => setTab("collab")}>
            <Users size={12} /> ACL Share &amp; Edit Lock
          </button>
          <button className={`btn ${tab === "queue" ? "btn-primary" : ""}`} style={{ height: 26, fontSize: 11.5 }} onClick={() => setTab("queue")}>
            Queue ({queueJobs.filter((j) => j.state === "running" || j.state === "queued").length} active)
          </button>
          {isAdmin && (
            <button className={`btn ${tab === "admin" ? "btn-primary" : ""}`} style={{ height: 26, fontSize: 11.5 }} onClick={() => setTab("admin")}>
              Admin, Settings &amp; Audit
            </button>
          )}
          <button className="btn btn-ghost" style={{ height: 26, fontSize: 11, marginLeft: "auto" }} onClick={() => void refreshData()}>
            <RefreshCw size={12} /> Refresh
          </button>
        </div>

        <div style={{ padding: 14, overflowY: "auto", display: "grid", gap: 12 }}>
          {msg && (
            <div style={{ padding: "7px 10px", borderRadius: 6, background: "rgba(61,220,151,0.12)", border: "1px solid var(--success)", fontSize: 11.5 }}>
              {msg}
            </div>
          )}
          {err && (
            <div style={{ padding: "7px 10px", borderRadius: 6, background: "rgba(255,92,92,0.12)", border: "1px solid var(--error)", color: "var(--error)", fontSize: 11.5 }}>
              {err}
            </div>
          )}

          {tab === "account" && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 12 }}>
              <div style={{ padding: 12, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 8 }}>
                <div style={{ fontWeight: 600, fontSize: 12 }}>Signed-In Identity &amp; Storage Quota</div>
                {currentUser && (
                  <div className="mono" style={{ fontSize: 11, display: "grid", gap: 4 }}>
                    <div>ID: {currentUser.id}</div>
                    <div>Email: {currentUser.email}</div>
                    <div>Role: {currentUser.role} · Concurrency: {currentUser.concurrency_limit}</div>
                    {usage && (
                      <>
                        <div style={{ marginTop: 4 }}>
                          Storage: {fmtBytes(usage.used_bytes)} / {fmtBytes(usage.quota_bytes)} ({pct.toFixed(1)}%)
                        </div>
                        <div style={{ height: 6, borderRadius: 99, background: "var(--bg)", overflow: "hidden", border: "1px solid var(--border-subtle)" }}>
                          <div style={{ width: `${pct}%`, height: "100%", background: pct > 85 ? "var(--error)" : "var(--cyan)" }} />
                        </div>
                      </>
                    )}
                  </div>
                )}
                {currentUser && currentUser.id !== "user_local" && (
                  <button
                    className="btn"
                    onClick={async () => {
                      await api.logoutUser();
                      setAuthToken(null);
                      setMsg("Signed out back to Local Researcher.");
                      await onUserChanged();
                    }}
                  >
                    Sign Out (Return to Local Solo)
                  </button>
                )}
              </div>

              <div style={{ padding: 12, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 8 }}>
                <div style={{ display: "flex", gap: 6, alignItems: "center", justifyContent: "space-between" }}>
                  <span style={{ fontWeight: 600, fontSize: 12 }}>{authMode === "login" ? "Sign In / Switch Account" : "Register Account (Argon2id)"}</span>
                  <button className="btn btn-ghost" style={{ height: 22, fontSize: 10.5 }} onClick={() => setAuthMode((m) => (m === "login" ? "register" : "login"))}>
                    Switch to {authMode === "login" ? "Register" : "Login"}
                  </button>
                </div>
                {authMode === "register" && (
                  <input className="input-field" placeholder="Display name" value={displayName} onChange={(e) => setDisplayName(e.target.value)} />
                )}
                <input className="input-field" placeholder="Email (e.g. alice@lab.local)" value={email} onChange={(e) => setEmail(e.target.value)} />
                <input className="input-field" type="password" placeholder="Password" value={password} onChange={(e) => setPassword(e.target.value)} />
                <button
                  className="btn btn-primary"
                  onClick={async () => {
                    setErr(null);
                    setMsg(null);
                    try {
                      const res =
                        authMode === "register"
                          ? await api.registerUser({ email, display_name: displayName || email.split("@")[0], password, role: "member" })
                          : await api.loginUser({ email, password });
                      setAuthToken(res.access_token);
                      setMsg(`Authenticated as ${res.user.display_name} (${res.user.role}).`);
                      await onUserChanged();
                      await refreshData();
                    } catch (e) {
                      setErr(e instanceof Error ? e.message : String(e));
                    }
                  }}
                >
                  {authMode === "login" ? "Sign In" : "Create & Sign In"}
                </button>
              </div>
            </div>
          )}

          {tab === "collab" && (
            <div style={{ display: "grid", gap: 10 }}>
              {!activeProject ? (
                <div style={{ color: "var(--text-lo)", fontSize: 12 }}>Select a project first.</div>
              ) : (
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 12 }}>
                  <div style={{ padding: 12, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 8 }}>
                    <div style={{ fontWeight: 600, fontSize: 12 }}>Coarse Edit Lock &amp; Read-Only Fork (T7)</div>
                    <div className="mono" style={{ fontSize: 11, color: "var(--text-mid)" }}>
                      {activeProject.lock
                        ? `Held by ${activeProject.lock.display_name} (${activeProject.lock.user_id})`
                        : "Unlocked (available for editing)"}
                    </div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      <button
                        className="btn btn-primary"
                        onClick={async () => {
                          try {
                            await api.acquireProjectLock(activeProject.id);
                            const fresh = await api.getProject(activeProject.id);
                            onProjectUpdated(fresh);
                            setMsg("Acquired edit lock.");
                          } catch (e) {
                            setErr(e instanceof Error ? e.message : String(e));
                          }
                        }}
                      >
                        <Lock size={12} /> Acquire Lock
                      </button>
                      <button
                        className="btn"
                        onClick={async () => {
                          try {
                            await api.releaseProjectLock(activeProject.id);
                            const fresh = await api.getProject(activeProject.id);
                            onProjectUpdated(fresh);
                            setMsg("Released edit lock.");
                          } catch (e) {
                            setErr(e instanceof Error ? e.message : String(e));
                          }
                        }}
                      >
                        <Unlock size={12} /> Release
                      </button>
                      <button
                        className="btn"
                        onClick={async () => {
                          try {
                            const forked = await api.forkProject(activeProject.id);
                            await onSwitchToForked(forked);
                            setMsg(`Forked to "${forked.name}".`);
                          } catch (e) {
                            setErr(e instanceof Error ? e.message : String(e));
                          }
                        }}
                      >
                        <GitFork size={12} /> Fork Project
                      </button>
                    </div>
                  </div>

                  <div style={{ padding: 12, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 8 }}>
                    <div style={{ fontWeight: 600, fontSize: 12 }}>Project ACL Sharing</div>
                    <div style={{ display: "flex", gap: 6 }}>
                      <input
                        className="input-field mono"
                        placeholder="Target user_id (e.g. user_...)"
                        value={shareUserId}
                        onChange={(e) => setShareUserId(e.target.value)}
                      />
                      <select className="input-field" style={{ width: 100 }} value={shareRole} onChange={(e) => setShareRole(e.target.value as "editor" | "viewer" | "owner")}>
                        <option value="editor">editor</option>
                        <option value="viewer">viewer</option>
                        <option value="owner">owner</option>
                      </select>
                    </div>
                    <button
                      className="btn"
                      onClick={async () => {
                        try {
                          const updated = await api.shareProject(activeProject.id, shareUserId.trim(), shareRole);
                          onProjectUpdated(updated);
                          setMsg(`Shared ${activeProject.name} with ${shareUserId} as ${shareRole}.`);
                        } catch (e) {
                          setErr(e instanceof Error ? e.message : String(e));
                        }
                      }}
                    >
                      Grant ACL Permission
                    </button>
                    {activeProject.acl && Object.keys(activeProject.acl).length > 0 && (
                      <div className="mono" style={{ fontSize: 10.5, color: "var(--text-lo)" }}>
                        Collaborators: {JSON.stringify(activeProject.acl)}
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}

          {tab === "queue" && (
            <div style={{ overflowX: "auto", borderRadius: 8, border: "1px solid var(--border)" }}>
              <table className="mono" style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
                <thead>
                  <tr style={{ textAlign: "left", background: "var(--elevated)", borderBottom: "1px solid var(--border)", color: "var(--text-lo)" }}>
                    <th style={{ padding: "6px 8px" }}>Run ID</th>
                    <th style={{ padding: "6px 8px" }}>User</th>
                    <th style={{ padding: "6px 8px" }}>State</th>
                    <th style={{ padding: "6px 8px" }}>Priority</th>
                    <th style={{ padding: "6px 8px" }}>VRAM / Device</th>
                    {isAdmin && <th style={{ padding: "6px 8px" }}>Admin Actions</th>}
                  </tr>
                </thead>
                <tbody>
                  {queueJobs.map((j) => (
                    <tr key={j.id} style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                      <td style={{ padding: "5px 8px" }}>{j.run_id}</td>
                      <td style={{ padding: "5px 8px" }}>{j.display_name || j.user_id}</td>
                      <td style={{ padding: "5px 8px", color: j.state === "running" ? "var(--cyan)" : j.state === "completed" ? "var(--success)" : "var(--text-mid)" }}>{j.state}</td>
                      <td style={{ padding: "5px 8px" }}>{j.priority}</td>
                      <td style={{ padding: "5px 8px" }}>{j.vram_req_mb} MiB ({j.device})</td>
                      {isAdmin && (
                        <td style={{ padding: "5px 8px", display: "flex", gap: 4 }}>
                          <button
                            className="btn"
                            style={{ height: 22, fontSize: 10, padding: "0 6px" }}
                            onClick={async () => {
                              await api.setQueuePriority(j.id, j.priority + 10);
                              await refreshData();
                            }}
                          >
                            +10 Prio
                          </button>
                        </td>
                      )}
                    </tr>
                  ))}
                  {queueJobs.length === 0 && (
                    <tr>
                      <td colSpan={6} style={{ padding: 12, color: "var(--text-lo)" }}>Queue is empty.</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          )}

          {tab === "admin" && isAdmin && (
            <div style={{ display: "grid", gap: 12 }}>
              <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 8 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 6 }}>
                  <strong style={{ fontSize: 12 }}>Accounts, Quotas &amp; Storage GC</strong>
                  <button
                    className="btn"
                    style={{ height: 24, fontSize: 11 }}
                    onClick={async () => {
                      const res = await api.runGc();
                      setMsg(`GC reclaimed ${fmtBytes(res.reclaimed_bytes)} (${res.removed_count} orphan dirs).`);
                      await refreshData();
                    }}
                  >
                    <Trash2 size={11} /> Run Storage GC
                  </button>
                </div>
                <div style={{ display: "grid", gap: 4 }}>
                  {users.map((u) => (
                    <div key={u.id} className="mono" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, fontSize: 11, padding: "4px 6px", background: "var(--bg)", borderRadius: 6 }}>
                      <span>
                        {u.display_name} ({u.email}) · <strong>{u.role}</strong> · {u.storage ? fmtBytes(u.storage.used_bytes) : "0 KiB"} / {fmtBytes(u.quota_bytes)} · conc={u.concurrency_limit}
                      </span>
                      <span className="badge" style={{ fontSize: 9.5 }}>{u.id}</span>
                    </div>
                  ))}
                </div>
              </div>

              {settings && (
                <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 6 }}>
                  <strong style={{ fontSize: 12 }}>Encrypted Runtime &amp; LLM Settings (At-Rest Fernet)</strong>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 6 }}>
                    <input className="input-field mono" value={llmEndpoint} onChange={(e) => setLlmEndpoint(e.target.value)} placeholder="LLM Endpoint" />
                    <input className="input-field mono" value={llmModel} onChange={(e) => setLlmModel(e.target.value)} placeholder="Model" />
                    <input
                      className="input-field mono"
                      type="password"
                      value={llmKeyInput}
                      onChange={(e) => setLlmKeyInput(e.target.value)}
                      placeholder={settings.llm_api_key_masked ? `Key (${settings.llm_api_key_masked})` : "New API Key (encrypted at rest)"}
                    />
                  </div>
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                    <label style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 11 }}>
                      <span>Context Window</span>
                      <input type="number" className="input-field mono" style={{ width: 110 }} value={llmCtxWindow} onChange={(e) => setLlmCtxWindow(Number(e.target.value) || 8192)} />
                    </label>
                    <label style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 11 }}>
                      <span>Temperature</span>
                      <input type="number" step="0.05" min="0" max="2" className="input-field mono" style={{ width: 110 }} value={llmTemp} onChange={(e) => setLlmTemp(Number(e.target.value) || 0.2)} />
                    </label>
                  </div>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <span style={{ fontSize: 10.5, color: "var(--text-lo)" }}>{settings.isolation_policy}</span>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button
                        className="btn"
                        style={{ height: 26, fontSize: 11 }}
                        onClick={async () => {
                          const r = await api.copilotTestConnection({
                            llm_endpoint: llmEndpoint,
                            llm_model: llmModel,
                            llm_api_key: llmKeyInput.trim() || undefined,
                          });
                          setMsg(r.ok ? `LLM OK (${r.latency_ms}ms)` : (r.error ?? "Connection failed"));
                        }}
                      >
                        Test Connection
                      </button>
                      <button
                        className="btn btn-primary"
                        style={{ height: 26, fontSize: 11 }}
                        onClick={async () => {
                          const updated = await api.updateAdminSettings({
                            llm_endpoint: llmEndpoint,
                            llm_model: llmModel,
                            llm_api_key: llmKeyInput.trim() || undefined,
                            copilot_context_window: llmCtxWindow,
                            copilot_temperature: llmTemp,
                          });
                          setSettings(updated);
                          setLlmKeyInput("");
                          setMsg("Encrypted settings saved.");
                        }}
                      >
                        Save Settings
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {hardeningSpec && (
                <div style={{ padding: 10, borderRadius: 8, background: "var(--elevated)", border: "1px solid var(--border)", display: "grid", gap: 6 }}>
                  <strong style={{ fontSize: 12 }}>OS-Account &amp; Container Isolation Hardening ({hardeningSpec.tier})</strong>
                  <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                    {hardeningSpec.enforced_controls.map((c) => (
                      <span key={c} className="badge mono" style={{ fontSize: 10, color: "var(--success)" }}>{c}</span>
                    ))}
                  </div>
                  <pre className="mono" style={{ margin: 0, fontSize: 10, background: "var(--bg)", padding: 6, borderRadius: 6, overflowX: "auto" }}>
                    {hardeningSpec.os_account_template.linux_rootless_podman}
                  </pre>
                </div>
              )}

              <div style={{ maxHeight: 170, overflow: "auto", borderRadius: 8, border: "1px solid var(--border)" }}>
                <table className="mono" style={{ width: "100%", borderCollapse: "collapse", fontSize: 10.5 }}>
                  <thead>
                    <tr style={{ textAlign: "left", background: "var(--elevated)", borderBottom: "1px solid var(--border)", color: "var(--text-lo)" }}>
                      <th style={{ padding: "5px 8px" }}>Time</th>
                      <th style={{ padding: "5px 8px" }}>User</th>
                      <th style={{ padding: "5px 8px" }}>Action</th>
                      <th style={{ padding: "5px 8px" }}>Target</th>
                    </tr>
                  </thead>
                  <tbody>
                    {auditLogs.map((a) => (
                      <tr key={a.id} style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                        <td style={{ padding: "4px 8px", color: "var(--text-lo)" }}>{new Date(a.ts).toLocaleTimeString()}</td>
                        <td style={{ padding: "4px 8px" }}>{a.user_id ?? "anon"}</td>
                        <td style={{ padding: "4px 8px", color: "var(--cyan)" }}>{a.action}</td>
                        <td style={{ padding: "4px 8px" }}>{a.target}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
