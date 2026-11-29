import { z } from "zod";

export const ErrorCodeSchema = z.enum([
  "SHAPE-001", // Rank mismatch
  "SHAPE-002", // Non-broadcastable dims
  "SHAPE-003", // Channel or feature mismatch
  "SHAPE-004", // Divisibility failure
  "SHAPE-005", // Invalid padding or stride / non-positive output
  "SHAPE-006", // Layout or axis mismatch
  "SHAPE-007", // Sequence limit exceeded
  "SHAPE-008", // Reshape element mismatch
  "DATA-001",  // Head incompatible with class count
  "DATA-002",  // Input spec differs from dataset
  "DATA-003",  // Class missing from split
  "SOLVE-001", // Ambiguous inverse solve
  "SOLVE-002", // No inverse solve solution
  "MEM-001",   // Estimated memory over budget
  "TARGET-001",// Operation unsupported on target
  "CUSTOM-001",// Custom module missing shape declaration
  "GRAPH-001", // Cycle detected in DAG
  "GRAPH-002", // Missing required input port connection
]);

export type ErrorCode = z.infer<typeof ErrorCodeSchema>;

export const ERROR_DESCRIPTIONS: Record<ErrorCode, string> = {
  "SHAPE-001": "Rank mismatch between connected tensors or expected layer rank",
  "SHAPE-002": "Non-broadcastable dimensions in merge or elementwise operation",
  "SHAPE-003": "Channel or feature count mismatch with layer configuration",
  "SHAPE-004": "Dimension divisibility constraint failed",
  "SHAPE-005": "Invalid padding, stride, or dilation yielding non-positive output size",
  "SHAPE-006": "Tensor layout or axis mismatch",
  "SHAPE-007": "Sequence length exceeds maximum positional limit",
  "SHAPE-008": "Reshape target product does not match input element count",
  "DATA-001": "Output head incompatible with Task Card class count or output dim",
  "DATA-002": "Model input specification differs from Dataset Profile / Draft",
  "DATA-003": "Class missing from dataset split",
  "SOLVE-001": "Multiple equal-ranked inverse solve parameter combinations found",
  "SOLVE-002": "No integer parameter combination satisfies target output shape",
  "MEM-001": "Estimated memory exceeds configured budget",
  "TARGET-001": "Operation unsupported on selected export target",
  "CUSTOM-001": "Custom Module missing declared input/output shapes",
  "GRAPH-001": "Cycle detected; graph must be a Directed Acyclic Graph (DAG)",
  "GRAPH-002": "Required input port is unconnected",
};
