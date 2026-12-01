import React, { useEffect, useState } from "react";
import { api, type DatasetPreviewResponse, type DatasetRecord } from "../lib/api";
import { ChevronLeft, ChevronRight, Database, Eye, X } from "lucide-react";

interface DatasetPreviewModalProps {
  dataset: DatasetRecord | null;
  onClose: () => void;
}

export const DatasetPreviewModal: React.FC<DatasetPreviewModalProps> = ({ dataset, onClose }) => {
  const [split, setSplit] = useState<"all" | "train" | "val" | "test">("all");
  const [classFilter, setClassFilter] = useState("");
  const [qualityFilter, setQualityFilter] = useState<"all" | "duplicates">("all");
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(false);
  const [data, setData] = useState<DatasetPreviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const limit = 24;

  useEffect(() => {
    if (!dataset) return;
    setOffset(0);
  }, [dataset?.id, split, classFilter, qualityFilter]);

  useEffect(() => {
    if (!dataset) return;
    let active = true;
    setLoading(true);
    setError(null);
    void api
      .previewDataset(dataset.id, {
        split,
        class_filter: classFilter || undefined,
        quality_filter: qualityFilter,
        offset,
        limit,
      })
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [dataset?.id, dataset?.snapshot_hash, split, classFilter, qualityFilter, offset]);

  if (!dataset) return null;

  const isTabular = data && data.items.length > 0 && Array.isArray(data.items[0].features) && !data.items[0].has_image;

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-label="Dataset Preview">
      <div className="modal-card" style={{ width: "min(960px, 94vw)", maxHeight: "88vh" }} onClick={(e) => e.stopPropagation()}>
        <div
          style={{
            padding: "12px 16px",
            borderBottom: "1px solid var(--border)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 10,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
            <Eye size={16} color="var(--cyan)" />
            <strong style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              {dataset.name}
            </strong>
            <span className="badge mono" style={{ fontSize: 10.5, color: "var(--cyan)", borderColor: "var(--cyan)" }}>
              {dataset.profile.detected_pattern || dataset.task}
            </span>
          </div>
          <button className="btn btn-ghost" onClick={onClose} aria-label="Close dataset preview">
            <X size={15} />
          </button>
        </div>

        <div
          style={{
            padding: "8px 16px",
            borderBottom: "1px solid var(--border-subtle)",
            display: "flex",
            flexWrap: "wrap",
            gap: 8,
            alignItems: "center",
            justifyContent: "space-between",
            background: "var(--elevated)",
          }}
        >
          <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
            {(["all", "train", "val", "test"] as const).map((sp) => (
              <button
                key={sp}
                className={`btn ${split === sp ? "btn-primary" : ""}`}
                style={{ height: 26, fontSize: 11, padding: "0 9px" }}
                onClick={() => setSplit(sp)}
              >
                {sp.toUpperCase()} (
                {sp === "all" ? dataset.profile.counts.total : dataset.profile.counts[sp]})
              </button>
            ))}
          </div>
          <div style={{ display: "flex", gap: 6, alignItems: "center", flexWrap: "wrap" }}>
            <select
              className="input-field"
              style={{ height: 26, fontSize: 11, width: 150, padding: "0 6px" }}
              value={classFilter}
              onChange={(e) => setClassFilter(e.target.value)}
            >
              <option value="">All classes ({dataset.profile.classes.num})</option>
              {dataset.profile.classes.names.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
            <select
              className="input-field"
              style={{ height: 26, fontSize: 11, width: 135, padding: "0 6px" }}
              value={qualityFilter}
              onChange={(e) => setQualityFilter(e.target.value as "all" | "duplicates")}
            >
              <option value="all">All items</option>
              <option value="duplicates">Duplicates only</option>
            </select>
          </div>
        </div>

        <div className="panel-scroll" style={{ padding: 14, flex: 1 }}>
          {loading && <div style={{ color: "var(--text-lo)", padding: 12 }}>Loading dataset samples...</div>}
          {error && <div style={{ color: "var(--error)", padding: 12 }}>{error}</div>}
          {!loading && data && data.items.length === 0 && (
            <div style={{ color: "var(--text-lo)", padding: 24, textAlign: "center" }}>
              No items match the current split/class/quality filter.
            </div>
          )}

          {!loading && data && isTabular && (
            <div style={{ overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11.5 }} className="mono">
                <thead>
                  <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border)", color: "var(--text-lo)" }}>
                    <th style={{ padding: "6px 8px" }}>Split</th>
                    <th style={{ padding: "6px 8px" }}>Label</th>
                    <th style={{ padding: "6px 8px" }}>Group</th>
                    {(data.feature_names.slice(0, 8).length > 0
                      ? data.feature_names.slice(0, 8)
                      : (data.items[0].features || []).slice(0, 8).map((_, idx) => `f${idx}`)
                    ).map((fn) => (
                      <th key={fn} style={{ padding: "6px 8px" }}>
                        {fn}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((it) => (
                    <tr key={it.id} style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                      <td style={{ padding: "5px 8px" }}>
                        <span className="badge" style={{ fontSize: 10 }}>
                          {it.split}
                        </span>
                      </td>
                      <td style={{ padding: "5px 8px", fontWeight: 600 }}>{String(it.label)}</td>
                      <td style={{ padding: "5px 8px", color: "var(--text-lo)" }}>{it.group ?? "-"}</td>
                      {(it.features || []).slice(0, 8).map((val, i) => (
                        <td key={i} style={{ padding: "5px 8px" }}>
                          {Number(val).toFixed(3)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {!loading && data && !isTabular && data.items.length > 0 && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(170px, 1fr))", gap: 10 }}>
              {data.items.map((it) => (
                <div
                  key={it.id}
                  style={{
                    borderRadius: 8,
                    border: `1px solid ${it.is_duplicate ? "var(--warn)" : "var(--border)"}`,
                    background: "var(--elevated)",
                    overflow: "hidden",
                    display: "flex",
                    flexDirection: "column",
                  }}
                >
                  {it.has_image && it.media_url ? (
                    <img
                      src={it.media_url}
                      alt={it.rel_path}
                      style={{ width: "100%", height: 120, objectFit: "cover", background: "var(--bg)" }}
                      loading="lazy"
                    />
                  ) : (
                    <div
                      className="mono"
                      style={{
                        padding: 8,
                        fontSize: 10.5,
                        color: "var(--text-mid)",
                        background: "var(--bg)",
                        minHeight: 74,
                        overflow: "hidden",
                      }}
                    >
                      {it.snippet || it.rel_path}
                    </div>
                  )}
                  <div style={{ padding: "6px 8px", display: "grid", gap: 3 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 4 }}>
                      <span style={{ fontWeight: 600, fontSize: 11.5, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {String(it.label)}
                      </span>
                      <span className="badge mono" style={{ fontSize: 9.5 }}>
                        {it.split}
                      </span>
                    </div>
                    <div className="mono" style={{ fontSize: 10, color: "var(--text-lo)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={it.rel_path}>
                      {it.dims ? `${it.dims} · ` : ""}
                      {it.annotations_count !== undefined ? `${it.annotations_count} boxes · ` : ""}
                      {it.has_mask ? "mask · " : ""}
                      {it.rel_path.split("/").pop()}
                    </div>
                    {it.is_duplicate && (
                      <span className="badge mono" style={{ fontSize: 9.5, color: "var(--warn)", borderColor: "var(--warn)", width: "fit-content" }}>
                        Duplicate hash
                      </span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div
          style={{
            padding: "9px 16px",
            borderTop: "1px solid var(--border)",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            fontSize: 11.5,
          }}
        >
          <span className="mono" style={{ color: "var(--text-lo)" }}>
            <Database size={12} style={{ verticalAlign: "middle", marginRight: 5 }} />
            Showing {data ? `${data.total_matching === 0 ? 0 : offset + 1}–${Math.min(offset + limit, data.total_matching)} of ${data.total_matching}` : "..."}
          </span>
          <div style={{ display: "flex", gap: 6 }}>
            <button className="btn" style={{ height: 26, fontSize: 11 }} disabled={offset === 0 || loading} onClick={() => setOffset(Math.max(0, offset - limit))}>
              <ChevronLeft size={13} /> Prev
            </button>
            <button
              className="btn"
              style={{ height: 26, fontSize: 11 }}
              disabled={!data || offset + limit >= data.total_matching || loading}
              onClick={() => setOffset(offset + limit)}
            >
              Next <ChevronRight size={13} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
