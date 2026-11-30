import type { LayerCategory, TensorFamily } from "@layerlab/protocol";

export const CATEGORY_COLORS: Record<LayerCategory, string> = {
  input: "#94A3B8",
  conv: "#38BDF8",
  norm: "#A78BFA",
  activation: "#A3E635",
  attention: "#F472B6",
  recurrent: "#FB923C",
  linear: "#FDE68A",
  regularization: "#64748B",
  merge: "#5EEAD4",
  reshape: "#38BDF8",
  custom: "#F59E0B",
  output: "#FB7185",
};

export const EDGE_FAMILY_COLORS: Record<TensorFamily, { color: string; label: string; dashed: boolean }> = {
  spatial: { color: "#2DD4BF", label: "Spatial (4D NCHW)", dashed: false },
  sequence: { color: "#818CF8", label: "Sequence (3D BTD/BCL)", dashed: false },
  vector: { color: "#D6A756", label: "Vector (2D BD)", dashed: false },
  logits: { color: "#E8835A", label: "Logits (Terminal)", dashed: false },
  mask: { color: "#64748B", label: "Mask / Aux", dashed: true },
};

export function formatCompactNumber(n: number): string {
  if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(2)}B`;
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}
