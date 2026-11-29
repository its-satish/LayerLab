import React, { useEffect, useState } from "react";
import { Command } from "lucide-react";

export interface PaletteCommand {
  id: string;
  label: string;
  shortcut?: string;
  run: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  commands: PaletteCommand[];
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({ open, onClose, commands }) => {
  const [query, setQuery] = useState("");

  useEffect(() => {
    if (open) setQuery("");
  }, [open]);

  if (!open) return null;

  const filtered = commands.filter((c) => c.label.toLowerCase().includes(query.trim().toLowerCase()));

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label="Command Palette">
      <div className="modal-card" onClick={(e) => e.stopPropagation()} style={{ width: "min(520px, 92vw)" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "10px 14px", borderBottom: "1px solid var(--border)" }}>
          <Command size={15} color="var(--primary)" />
          <input
            autoFocus
            className="input-field"
            style={{ border: "none", background: "transparent", boxShadow: "none" }}
            placeholder="Type a command..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") onClose();
              if (e.key === "Enter" && filtered[0]) {
                filtered[0].run();
                onClose();
              }
            }}
          />
        </div>
        <div style={{ maxHeight: 320, overflowY: "auto", padding: 8, display: "grid", gap: 4 }}>
          {filtered.map((cmd) => (
            <button
              key={cmd.id}
              className="btn btn-ghost"
              style={{ justifyContent: "space-between", height: 34, padding: "0 10px" }}
              onClick={() => {
                cmd.run();
                onClose();
              }}
            >
              <span>{cmd.label}</span>
              {cmd.shortcut && <span className="badge mono">{cmd.shortcut}</span>}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
