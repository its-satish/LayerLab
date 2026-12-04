import type {
  Dim,
  GraphNode,
  LayerDescriptor,
  NodeEvalResult,
  TaskCard,
  TensorLayout,
  TensorSpec,
  ValidationIssue,
} from "@layerlab/protocol";
import {
  dAdd,
  dFloorDiv,
  dimAsInt,
  dimEquals,
  dimIsPositive,
  dInt,
  dMul,
  dSym,
  formatDim,
  formatShape,
  inferFamily,
  parseDimValue,
  simplifyDim,
} from "./dim.js";

function numParam(params: Record<string, unknown>, key: string, def: number): number {
  const v = params[key];
  return typeof v === "number" && Number.isFinite(v) ? v : def;
}

function boolParam(params: Record<string, unknown>, key: string, def: boolean): boolean {
  const v = params[key];
  return typeof v === "boolean" ? v : def;
}

function strParam(params: Record<string, unknown>, key: string, def: string): string {
  const v = params[key];
  return typeof v === "string" ? v : def;
}

function pairParam(params: Record<string, unknown>, key: string, def: [number, number]): [number, number] {
  const v = params[key];
  if (Array.isArray(v) && v.length >= 2) {
    const a = Number(v[0]);
    const b = Number(v[1]);
    return [Number.isFinite(a) ? a : def[0], Number.isFinite(b) ? b : def[1]];
  }
  if (typeof v === "number" && Number.isFinite(v)) return [v, v];
  return def;
}

function listParam(params: Record<string, unknown>, key: string, def: number[]): number[] {
  const v = params[key];
  if (Array.isArray(v)) return v.map((x) => Math.trunc(Number(x)));
  return def;
}

function mergeDefaultParams(desc: LayerDescriptor, raw: Record<string, unknown>): Record<string, unknown> {
  const merged: Record<string, unknown> = {};
  for (const pd of desc.params) {
    merged[pd.name] = raw[pd.name] !== undefined ? raw[pd.name] : pd.default;
  }
  return merged;
}

function formatTemplate(tpl: string, vars: Record<string, unknown>): string {
  return tpl.replace(/\{([a-zA-Z0-9_]+)\}/g, (_, k) => {
    const val = vars[k];
    if (val === undefined) return `{${k}}`;
    if (Array.isArray(val)) return val.join("×");
    return String(val);
  });
}

function spatialOutDim(inDim: Dim, k: number, s: number, p: number, d: number, ceilMode = false): Dim {
  // floor((H + 2p - d*(k - 1) - 1) / s) + 1
  const offset = 2 * p - d * (k - 1) - 1;
  if (ceilMode && s > 1) {
    // ceil(x / s) == floor((x + s - 1) / s)
    return dAdd(dFloorDiv(dAdd(inDim, dInt(offset + s - 1)), dInt(s)), dInt(1));
  }
  return dAdd(dFloorDiv(dAdd(inDim, dInt(offset)), dInt(s)), dInt(1));
}

function transposeOutDim(inDim: Dim, k: number, s: number, p: number, d: number, op: number): Dim {
  // (H - 1)*s - 2*p + d*(k - 1) + op + 1
  const hMinus1 = dAdd(inDim, dInt(-1));
  const scaled = dMul(hMinus1, dInt(s));
  const constTerm = -2 * p + d * (k - 1) + op + 1;
  return dAdd(scaled, dInt(constTerm));
}

function broadcastDims(a: Dim[], b: Dim[]): { dims: Dim[] | null; badAxis?: number } {
  const len = Math.max(a.length, b.length);
  const out: Dim[] = new Array(len);
  for (let i = 0; i < len; i++) {
    const da = i < len - a.length ? dInt(1) : a[i - (len - a.length)];
    const db = i < len - b.length ? dInt(1) : b[i - (len - b.length)];
    const ia = dimAsInt(da);
    const ib = dimAsInt(db);
    if (dimEquals(da, db)) {
      out[i] = simplifyDim(da);
    } else if (ia === 1) {
      out[i] = simplifyDim(db);
    } else if (ib === 1) {
      out[i] = simplifyDim(da);
    } else {
      return { dims: null, badAxis: i };
    }
  }
  return { dims: out };
}

function estimateSpatialElements(dims: Dim[]): number {
  let prod = 1;
  for (let i = 1; i < dims.length; i++) {
    const v = dimAsInt(dims[i]);
    prod *= v !== null && v > 0 ? v : 16; // nominal symbolic fallback for FLOP estimation
  }
  return prod;
}

export function evaluateNode(
  node: GraphNode,
  desc: LayerDescriptor,
  inputs: Record<string, TensorSpec>,
  upstreamOwners: Record<string, string>,
  taskCard: TaskCard | null
): NodeEvalResult {
  const params = mergeDefaultParams(desc, node.arch_params);
  const issues: ValidationIssue[] = [];
  const derivedParams: Record<string, unknown> = {};
  const lockedParams: Record<string, string> = {};
  const outputs: Record<string, TensorSpec> = {};
  let paramsCount = 0;
  let flopsCount = 0;

  // Check required inputs
  for (const port of desc.ports.inputs) {
    if (!port.optional && !inputs[port.id]) {
      issues.push({
        code: "GRAPH-002",
        severity: "error",
        node_id: node.id,
        edge_id: null,
        rule: "required_port",
        message: `Input port '${port.name}' is unconnected`,
        fixes: [`Connect an upstream layer to '${port.name}'`],
      });
    }
  }

  const primaryPortId = desc.ports.inputs[0]?.id ?? "in";
  const inSpec = inputs[primaryPortId];

  // Layout gate on primary input
  if (inSpec && desc.ports.inputs[0]) {
    const allowed = desc.ports.inputs[0].layouts;
    if (!allowed.includes("ANY") && !allowed.includes(inSpec.layout)) {
      issues.push({
        code: "SHAPE-006",
        severity: "error",
        node_id: node.id,
        edge_id: null,
        rule: "port_layout",
        message: `${desc.name} expects ${allowed.join("|")} on '${primaryPortId}', received ${inSpec.layout}`,
        fixes:
          inSpec.layout === "NCHW" && allowed.includes("BD")
            ? ["Insert GlobalAvgPool2d or Flatten before this layer"]
            : ["Insert a compatible reshape/adapter layer"],
      });
    }
  }

  const ruleKind = desc.rule.kind;
  const tplVars: Record<string, unknown> = { ...params };
  if (inSpec) {
    tplVars.in_shape = formatShape(inSpec.dims);
    tplVars.B = formatDim(inSpec.dims[0]);
    if (inSpec.layout === "NCHW" && inSpec.dims.length === 4) {
      tplVars.C_in = formatDim(inSpec.dims[1]);
      tplVars.H_in = formatDim(inSpec.dims[2]);
      tplVars.W_in = formatDim(inSpec.dims[3]);
    } else if (inSpec.layout === "BTD" && inSpec.dims.length >= 2) {
      tplVars.T = formatDim(inSpec.dims[1]);
      if (inSpec.dims.length === 3) tplVars.D = formatDim(inSpec.dims[2]);
    } else if (inSpec.layout === "BCL" && inSpec.dims.length === 3) {
      tplVars.C_in = formatDim(inSpec.dims[1]);
      tplVars.L_in = formatDim(inSpec.dims[2]);
    }
  }

  const mkOut = (
    dims: Dim[],
    layout: TensorLayout,
    dtype: TensorSpec["dtype"] = inSpec?.dtype ?? "float32",
    hasRuntime = inSpec?.has_runtime_dim ?? false
  ): TensorSpec => ({
    dtype,
    layout,
    dims: dims.map(simplifyDim),
    family: inferFamily(layout, dims, desc.is_terminal),
    has_runtime_dim: hasRuntime,
  });

  if (ruleKind === "input_source") {
    const batch = dSym(strParam(params, "batch_symbol", "B"));
    const layout = (desc.rule.config.layout as TensorLayout) ?? "NCHW";
    let dims: Dim[];
    let dtype: TensorSpec["dtype"] = "float32";
    let hasRuntime = false;

    if (layout === "NCHW") {
      dims = [batch, dInt(numParam(params, "channels", 3)), dInt(numParam(params, "height", 224)), dInt(numParam(params, "width", 224))];
    } else if (layout === "BTD") {
      const seqLen = numParam(params, "seq_len", 128);
      const isTok = boolParam(params, "is_token_ids", true);
      hasRuntime = true;
      if (isTok) {
        dims = [batch, dInt(seqLen)];
        dtype = "int64";
      } else {
        dims = [batch, dInt(seqLen), dInt(numParam(params, "embed_dim", 256))];
      }
    } else if (layout === "BCL") {
      dims = [batch, dInt(numParam(params, "channels", 1)), dInt(numParam(params, "length", 16000))];
    } else {
      dims = [batch, dInt(numParam(params, "num_features", 32))];
    }

    const outSpec = mkOut(dims, layout, dtype, hasRuntime);
    outputs[desc.ports.outputs[0].id] = outSpec;

    if (taskCard) {
      const expectedDims = taskCard.locked_input_shape.map(parseDimValue);
      if (taskCard.locked_input_layout !== layout || expectedDims.length !== dims.length || !expectedDims.every((ed, idx) => dimEquals(ed, dims[idx]))) {
        issues.push({
          code: "DATA-002",
          severity: "error",
          node_id: node.id,
          edge_id: null,
          rule: "dataset_input_lock",
          message: `Dataset/Task Card expects ${taskCard.locked_input_layout} (${formatShape(expectedDims)}), node emits ${layout} (${formatShape(dims)})`,
          fixes: ["Sync input node parameters to Dataset Draft"],
        });
      }
    }
    tplVars.out_shape = formatShape(outSpec.dims);
  } else if (inSpec) {
    const outPortId = desc.ports.outputs[0].id;
    let outSpec: TensorSpec = inSpec;

    switch (ruleKind) {
      case "identity": {
        outSpec = { ...inSpec };
        if (desc.id === "prelu") {
          paramsCount = Math.max(1, numParam(params, "num_parameters", 1));
          flopsCount = estimateSpatialElements(inSpec.dims);
        }
        break;
      }

      case "conv2d":
      case "depthwise_conv2d": {
        if (inSpec.dims.length !== 4) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "conv2d_rank",
            message: `${desc.name} requires rank 4 NCHW input, got rank ${inSpec.dims.length}`,
            fixes: ["Connect a 4D NCHW tensor"],
          });
          break;
        }
        const [b, cInDim, hIn, wIn] = inSpec.dims;
        const cIn = dimAsInt(cInDim);
        const isDw = ruleKind === "depthwise_conv2d";
        const isSep = Boolean(desc.rule.config.separable);
        const k = pairParam(params, "kernel_size", [3, 3]);
        const s = pairParam(params, "stride", [1, 1]);
        const p = pairParam(params, "padding", [1, 1]);
        const d = isDw ? ([1, 1] as [number, number]) : pairParam(params, "dilation", [1, 1]);
        const groups = isDw ? (cIn ?? 1) : numParam(params, "groups", 1);
        const cOut = isDw
          ? (cIn ?? numParam(params, "channels", 64)) * numParam(params, "depth_multiplier", 1)
          : numParam(params, "out_channels", 64);

        if (cIn !== null) {
          const paramKey = isDw ? "channels" : "in_channels";
          derivedParams[paramKey] = cIn;
          if (upstreamOwners[primaryPortId]) lockedParams[paramKey] = upstreamOwners[primaryPortId];
          if (cIn % groups !== 0) {
            issues.push({
              code: "SHAPE-004",
              severity: "error",
              node_id: node.id,
              edge_id: null,
              rule: "conv2d_groups",
              message: `in_channels=${cIn} is not divisible by groups=${groups}`,
              fixes: ["Set groups=1 or a divisor of in_channels"],
            });
          }
          if (!isDw && cOut % groups !== 0) {
            issues.push({
              code: "SHAPE-004",
              severity: "error",
              node_id: node.id,
              edge_id: null,
              rule: "conv2d_out_groups",
              message: `out_channels=${cOut} is not divisible by groups=${groups}`,
              fixes: ["Set out_channels to a multiple of groups"],
            });
          }
        }

        const hOut = spatialOutDim(hIn, k[0], s[0], p[0], d[0]);
        const wOut = spatialOutDim(wIn, k[1], s[1], p[1], d[1]);
        if (dimIsPositive(hOut) === false || dimIsPositive(wOut) === false) {
          issues.push({
            code: "SHAPE-005",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "conv2d_positive_out",
            message: `Output spatial size (${formatDim(hOut)}×${formatDim(wOut)}) must be positive`,
            fixes: ["Increase padding or reduce kernel_size/dilation"],
          });
        }

        outSpec = mkOut([b, dInt(cOut), hOut, wOut], "NCHW");
        const cInNum = cIn ?? 64;
        const hasBias = boolParam(params, "bias", true);
        if (isSep) {
          paramsCount = cInNum * k[0] * k[1] + cInNum * cOut + (hasBias ? cOut : 0);
        } else {
          paramsCount = Math.trunc((cInNum / groups) * cOut * k[0] * k[1]) + (hasBias ? cOut : 0);
        }
        const hwOut = (dimAsInt(hOut) ?? 16) * (dimAsInt(wOut) ?? 16);
        flopsCount = 2 * paramsCount * hwOut;
        tplVars.C_out = cOut;
        tplVars.H_out = formatDim(hOut);
        tplVars.W_out = formatDim(wOut);
        break;
      }

      case "conv_transpose2d": {
        if (inSpec.dims.length !== 4) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "conv_transpose2d_rank",
            message: `ConvTranspose2d requires 4D NCHW input, got rank ${inSpec.dims.length}`,
            fixes: ["Connect a 4D NCHW tensor"],
          });
          break;
        }
        const [b, cInDim, hIn, wIn] = inSpec.dims;
        const cIn = dimAsInt(cInDim);
        if (cIn !== null) {
          derivedParams.in_channels = cIn;
          if (upstreamOwners[primaryPortId]) lockedParams.in_channels = upstreamOwners[primaryPortId];
        }
        const cOut = numParam(params, "out_channels", 32);
        const k = pairParam(params, "kernel_size", [2, 2]);
        const s = pairParam(params, "stride", [2, 2]);
        const p = pairParam(params, "padding", [0, 0]);
        const op = pairParam(params, "output_padding", [0, 0]);
        const d = pairParam(params, "dilation", [1, 1]);
        const groups = numParam(params, "groups", 1);

        const hOut = transposeOutDim(hIn, k[0], s[0], p[0], d[0], op[0]);
        const wOut = transposeOutDim(wIn, k[1], s[1], p[1], d[1], op[1]);
        if (dimIsPositive(hOut) === false || dimIsPositive(wOut) === false) {
          issues.push({
            code: "SHAPE-005",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "conv_transpose2d_positive",
            message: `Output size (${formatDim(hOut)}×${formatDim(wOut)}) must be positive`,
            fixes: ["Reduce padding or increase stride/kernel_size"],
          });
        }
        outSpec = mkOut([b, dInt(cOut), hOut, wOut], "NCHW");
        const cInNum = cIn ?? 64;
        paramsCount = Math.trunc((cInNum / groups) * cOut * k[0] * k[1]) + (boolParam(params, "bias", true) ? cOut : 0);
        flopsCount = 2 * paramsCount * ((dimAsInt(hOut) ?? 16) * (dimAsInt(wOut) ?? 16));
        tplVars.H_out = formatDim(hOut);
        tplVars.W_out = formatDim(wOut);
        break;
      }

      case "pool2d": {
        if (inSpec.dims.length !== 4) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "pool2d_rank",
            message: `${desc.name} requires 4D NCHW input`,
            fixes: ["Connect a 4D NCHW tensor"],
          });
          break;
        }
        const [b, c, hIn, wIn] = inSpec.dims;
        const k = pairParam(params, "kernel_size", [2, 2]);
        const s = pairParam(params, "stride", [2, 2]);
        const p = pairParam(params, "padding", [0, 0]);
        const d = pairParam(params, "dilation", [1, 1]);
        const ceilMode = boolParam(params, "ceil_mode", false);
        const hOut = spatialOutDim(hIn, k[0], s[0], p[0], d[0], ceilMode);
        const wOut = spatialOutDim(wIn, k[1], s[1], p[1], d[1], ceilMode);
        if (dimIsPositive(hOut) === false || dimIsPositive(wOut) === false) {
          issues.push({
            code: "SHAPE-005",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "pool2d_positive",
            message: `Pool output (${formatDim(hOut)}×${formatDim(wOut)}) must be positive`,
            fixes: ["Reduce kernel_size or increase padding"],
          });
        }
        outSpec = mkOut([b, c, hOut, wOut], "NCHW");
        flopsCount = (dimAsInt(c) ?? 64) * (dimAsInt(hOut) ?? 16) * (dimAsInt(wOut) ?? 16) * k[0] * k[1];
        tplVars.C_out = formatDim(c);
        tplVars.H_out = formatDim(hOut);
        tplVars.W_out = formatDim(wOut);
        break;
      }

      case "adaptive_pool2d": {
        if (inSpec.dims.length !== 4) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "adaptive_pool_rank",
            message: `${desc.name} requires 4D NCHW input`,
            fixes: ["Connect a 4D NCHW tensor"],
          });
          break;
        }
        const [b, c] = inSpec.dims;
        const outSz = pairParam(params, "output_size", [1, 1]);
        outSpec = mkOut([b, c, dInt(outSz[0]), dInt(outSz[1])], "NCHW");
        flopsCount = estimateSpatialElements(inSpec.dims);
        break;
      }

      case "global_avg_pool2d":
      case "global_pool2d": {
        if (inSpec.dims.length !== 4) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "gap_rank",
            message: `${desc.name} requires 4D NCHW input`,
            fixes: ["Connect a 4D NCHW tensor"],
          });
          break;
        }
        const [b, c] = inSpec.dims;
        const flattenOut = boolParam(params, "flatten_out", true);
        outSpec = flattenOut ? mkOut([b, c], "BD") : mkOut([b, c, dInt(1), dInt(1)], "NCHW");
        flopsCount = estimateSpatialElements(inSpec.dims);
        break;
      }

      case "global_pool1d": {
        if (inSpec.dims.length !== 3) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "op1d_rank",
            message: `${desc.name} requires 3D (B, C, L) input`,
            fixes: ["Connect a 3D BCL tensor"],
          });
          break;
        }
        const [b, c] = inSpec.dims;
        const flattenOut = boolParam(params, "flatten_out", true);
        outSpec = flattenOut ? mkOut([b, c], "BD") : mkOut([b, c, dInt(1)], "BCL");
        flopsCount = estimateSpatialElements(inSpec.dims);
        break;
      }

      case "adaptive_pool1d": {
        if (inSpec.dims.length !== 3) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "op1d_rank",
            message: `${desc.name} requires 3D (B, C, L) input`,
            fixes: ["Connect a 3D BCL tensor"],
          });
          break;
        }
        const [b, c] = inSpec.dims;
        const outSz = Math.max(1, numParam(params, "output_size", 16));
        outSpec = mkOut([b, c, dInt(outSz)], "BCL");
        flopsCount = estimateSpatialElements(inSpec.dims);
        break;
      }

      case "mel_spectrogram": {
        if (inSpec.dims.length !== 3) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "mel_rank",
            message: `${desc.name} requires 3D (B, C, L) waveform input`,
            fixes: ["Connect Audio Input (BCL)"],
          });
          break;
        }
        const [b, c, lDim] = inSpec.dims;
        const nFft = Math.max(2, numParam(params, "n_fft", 400));
        const hop = Math.max(1, numParam(params, "hop_length", 160));
        const nMels = Math.max(1, numParam(params, "n_mels", 64));
        const tFrames = dAdd(dFloorDiv(dAdd(lDim, dInt(-nFft)), dInt(hop)), dInt(1));
        if (dimIsPositive(tFrames) === false) {
          issues.push({
            code: "SHAPE-005",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "mel_frames_positive",
            message: `Audio length ${formatDim(lDim)} < n_fft=${nFft} produces non-positive frames ${formatDim(tFrames)}`,
            fixes: ["Decrease n_fft or connect longer audio waveform"],
          });
        }
        outSpec = mkOut([b, c, dInt(nMels), tFrames], "NCHW");
        tplVars.T_frames = formatDim(tFrames);
        flopsCount = (dimAsInt(c) ?? 1) * nMels * (dimAsInt(tFrames) ?? 16) * 8;
        break;
      }

      case "conv1d":
      case "pool1d":
      case "conv_transpose1d": {
        if (inSpec.dims.length !== 3) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "op1d_rank",
            message: `${desc.name} requires 3D (B, C, L) input`,
            fixes: ["Connect a 3D BCL tensor"],
          });
          break;
        }
        const [b, cInDim, lIn] = inSpec.dims;
        const cIn = dimAsInt(cInDim);
        const k = numParam(params, "kernel_size", 3);
        const s = numParam(params, "stride", 1);
        const p = numParam(params, "padding", 0);
        const d = numParam(params, "dilation", 1);
        let lOut: Dim;
        let cOutDim = cInDim;
        if (ruleKind === "conv_transpose1d") {
          const op = numParam(params, "output_padding", 0);
          lOut = transposeOutDim(lIn, k, s, p, d, op);
          const cOut = numParam(params, "out_channels", 64);
          cOutDim = dInt(cOut);
          if (cIn !== null) {
            derivedParams.in_channels = cIn;
            if (upstreamOwners[primaryPortId]) lockedParams.in_channels = upstreamOwners[primaryPortId];
          }
          paramsCount = (cIn ?? 64) * cOut * k + (boolParam(params, "bias", true) ? cOut : 0);
        } else if (ruleKind === "conv1d") {
          lOut = spatialOutDim(lIn, k, s, p, d);
          const cOut = numParam(params, "out_channels", 128);
          const groups = numParam(params, "groups", 1);
          cOutDim = dInt(cOut);
          if (cIn !== null) {
            derivedParams.in_channels = cIn;
            if (upstreamOwners[primaryPortId]) lockedParams.in_channels = upstreamOwners[primaryPortId];
            if (cIn % groups !== 0) {
              issues.push({
                code: "SHAPE-004",
                severity: "error",
                node_id: node.id,
                edge_id: null,
                rule: "conv1d_groups",
                message: `in_channels=${cIn} not divisible by groups=${groups}`,
                fixes: ["Set groups=1"],
              });
            }
          }
          paramsCount = Math.trunc(((cIn ?? 64) / groups) * cOut * k) + (boolParam(params, "bias", true) ? cOut : 0);
        } else {
          lOut = spatialOutDim(lIn, k, s, p, d, boolParam(params, "ceil_mode", false));
        }
        if (dimIsPositive(lOut) === false) {
          issues.push({
            code: "SHAPE-005",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "op1d_positive",
            message: `Output length ${formatDim(lOut)} must be positive`,
            fixes: ["Increase padding or reduce kernel_size"],
          });
        }
        outSpec = mkOut([b, cOutDim, lOut], "BCL");
        flopsCount = 2 * Math.max(paramsCount, 1) * (dimAsInt(lOut) ?? 64);
        tplVars.L_out = formatDim(lOut);
        break;
      }

      case "norm_channels": {
        const expectedRank = desc.rule.config.rank;
        const allowedRanks = Array.isArray(expectedRank) ? expectedRank : [expectedRank];
        if (!allowedRanks.includes(inSpec.dims.length)) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "norm_rank",
            message: `${desc.name} expects rank ${allowedRanks.join("|")}, got ${inSpec.dims.length}`,
            fixes: ["Check upstream tensor rank"],
          });
          break;
        }
        const cDim = inSpec.dims[1];
        const cInt = dimAsInt(cDim);
        if (cInt !== null) {
          derivedParams.num_features = cInt;
          if (upstreamOwners[primaryPortId]) lockedParams.num_features = upstreamOwners[primaryPortId];
          paramsCount = boolParam(params, "affine", true) ? 2 * cInt : 0;
        }
        outSpec = { ...inSpec };
        flopsCount = estimateSpatialElements(inSpec.dims) * 2;
        break;
      }

      case "norm_last_dim": {
        const lastDim = inSpec.dims[inSpec.dims.length - 1];
        const lastInt = dimAsInt(lastDim);
        if (lastInt !== null) {
          derivedParams.normalized_shape = lastInt;
          if (upstreamOwners[primaryPortId]) lockedParams.normalized_shape = upstreamOwners[primaryPortId];
          paramsCount = desc.id === "rms_norm" ? lastInt : boolParam(params, "elementwise_affine", true) ? 2 * lastInt : 0;
        }
        outSpec = { ...inSpec };
        flopsCount = estimateSpatialElements(inSpec.dims) * 2;
        break;
      }

      case "group_norm": {
        const cDim = inSpec.dims[1];
        const cInt = dimAsInt(cDim);
        const groups = numParam(params, "num_groups", 8);
        if (cInt !== null) {
          derivedParams.num_channels = cInt;
          if (upstreamOwners[primaryPortId]) lockedParams.num_channels = upstreamOwners[primaryPortId];
          if (cInt % groups !== 0) {
            issues.push({
              code: "SHAPE-004",
              severity: "error",
              node_id: node.id,
              edge_id: null,
              rule: "group_norm_div",
              message: `num_channels=${cInt} is not divisible by num_groups=${groups}`,
              fixes: [`Choose num_groups dividing ${cInt}`],
            });
          }
          paramsCount = 2 * cInt;
        }
        outSpec = { ...inSpec };
        break;
      }

      case "linear": {
        const lastDim = inSpec.dims[inSpec.dims.length - 1];
        const inF = dimAsInt(lastDim);
        const outF = numParam(params, "out_features", 256);
        if (inF !== null) {
          derivedParams.in_features = inF;
          if (upstreamOwners[primaryPortId]) lockedParams.in_features = upstreamOwners[primaryPortId];
        }
        const effectiveIn = inF ?? numParam(params, "in_features", 256);
        paramsCount = effectiveIn * outF + (boolParam(params, "bias", true) ? outF : 0);
        const newDims = [...inSpec.dims.slice(0, -1), dInt(outF)];
        outSpec = mkOut(newDims, inSpec.layout);
        const tokens = inSpec.dims.length === 3 ? dimAsInt(inSpec.dims[1]) ?? 32 : 1;
        flopsCount = 2 * effectiveIn * outF * tokens;
        break;
      }

      case "bilinear": {
        const in2 = inputs["in2"];
        if (inSpec.dims.length !== 2 || (in2 && in2.dims.length !== 2)) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "bilinear_rank",
            message: "Bilinear requires 2D (B, D) inputs",
            fixes: ["Flatten upstream tensors to 2D"],
          });
          break;
        }
        const d1 = dimAsInt(inSpec.dims[1]) ?? numParam(params, "in1_features", 64);
        const d2 = in2 ? dimAsInt(in2.dims[1]) ?? numParam(params, "in2_features", 64) : numParam(params, "in2_features", 64);
        derivedParams.in1_features = d1;
        derivedParams.in2_features = d2;
        const outF = numParam(params, "out_features", 64);
        paramsCount = d1 * d2 * outF + (boolParam(params, "bias", true) ? outF : 0);
        flopsCount = 2 * d1 * d2 * outF;
        outSpec = mkOut([inSpec.dims[0], dInt(outF)], "BD");
        break;
      }

      case "embedding": {
        if (inSpec.dims.length !== 2) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "embedding_rank",
            message: `Embedding expects 2D token IDs (B, T), got rank ${inSpec.dims.length}`,
            fixes: ["Set Sequence Input is_token_ids=true"],
          });
          break;
        }
        const vocab = numParam(params, "num_embeddings", 30522);
        const embDim = numParam(params, "embedding_dim", 256);
        paramsCount = vocab * embDim;
        outSpec = mkOut([inSpec.dims[0], inSpec.dims[1], dInt(embDim)], "BTD", "float32");
        break;
      }

      case "positional_encoding": {
        if (inSpec.dims.length !== 3) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "posenc_rank",
            message: `${desc.name} expects 3D (B, T, D) sequence`,
            fixes: ["Place after Token Embedding or Patch Embed"],
          });
          break;
        }
        const dIntVal = dimAsInt(inSpec.dims[2]);
        if (dIntVal !== null) {
          derivedParams.embed_dim = dIntVal;
          if (upstreamOwners[primaryPortId]) lockedParams.embed_dim = upstreamOwners[primaryPortId];
        }
        const maxLen = numParam(params, "max_len", 512);
        const seqLen = dimAsInt(inSpec.dims[1]);
        const learned = Boolean(desc.rule.config.learned);
        if (learned && seqLen !== null && seqLen > maxLen) {
          issues.push({
            code: "SHAPE-007",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "posenc_maxlen",
            message: `Sequence length T=${seqLen} exceeds learned positional max_len=${maxLen}`,
            fixes: [`Increase max_len to at least ${seqLen}`],
          });
        }
        paramsCount = learned ? maxLen * (dIntVal ?? numParam(params, "embed_dim", 256)) : 0;
        outSpec = { ...inSpec };
        break;
      }

      case "patch_embed": {
        if (inSpec.dims.length !== 4) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "patch_embed_rank",
            message: `PatchEmbed requires 4D NCHW image, got rank ${inSpec.dims.length}`,
            fixes: ["Connect an Image Input or 4D feature map"],
          });
          break;
        }
        const [b, cDim, hDim, wDim] = inSpec.dims;
        const c = dimAsInt(cDim);
        const h = dimAsInt(hDim);
        const w = dimAsInt(wDim);
        const patch = numParam(params, "patch_size", 16);
        const emb = numParam(params, "embed_dim", 256);
        if (c !== null) {
          derivedParams.in_channels = c;
          if (upstreamOwners[primaryPortId]) lockedParams.in_channels = upstreamOwners[primaryPortId];
        }
        if (h !== null && h % patch !== 0) {
          issues.push({
            code: "SHAPE-004",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "patch_div_h",
            message: `Image height H=${h} is not divisible by patch_size=${patch}`,
            fixes: [`Choose patch_size dividing ${h}`],
          });
        }
        if (w !== null && w % patch !== 0) {
          issues.push({
            code: "SHAPE-004",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "patch_div_w",
            message: `Image width W=${w} is not divisible by patch_size=${patch}`,
            fixes: [`Choose patch_size dividing ${w}`],
          });
        }
        const tOut = dMul(dFloorDiv(hDim, dInt(patch)), dFloorDiv(wDim, dInt(patch)));
        paramsCount = (c ?? 3) * patch * patch * emb + emb;
        flopsCount = 2 * paramsCount * (dimAsInt(tOut) ?? 196);
        outSpec = mkOut([b, tOut, dInt(emb)], "BTD");
        break;
      }

      case "cls_token_prepend": {
        if (inSpec.dims.length !== 3) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "cls_rank",
            message: "Prepend [CLS] requires 3D (B, T, D) input",
            fixes: ["Connect a BTD sequence"],
          });
          break;
        }
        const [b, t, d] = inSpec.dims;
        const dIntVal = dimAsInt(d);
        if (dIntVal !== null) {
          derivedParams.embed_dim = dIntVal;
          if (upstreamOwners[primaryPortId]) lockedParams.embed_dim = upstreamOwners[primaryPortId];
        }
        paramsCount = dIntVal ?? numParam(params, "embed_dim", 256);
        outSpec = mkOut([b, dAdd(t, dInt(1)), d], "BTD", inSpec.dtype, inSpec.has_runtime_dim);
        break;
      }

      case "attention": {
        if (inSpec.dims.length !== 3) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "attention_rank",
            message: `${desc.name} requires 3D (B, T, D) query input`,
            fixes: ["Connect a BTD sequence"],
          });
          break;
        }
        const [b, t, dDim] = inSpec.dims;
        const dVal = dimAsInt(dDim);
        const heads = numParam(params, "num_heads", 8);
        if (dVal !== null) {
          derivedParams.embed_dim = dVal;
          if (upstreamOwners[primaryPortId]) lockedParams.embed_dim = upstreamOwners[primaryPortId];
          if (dVal % heads !== 0) {
            issues.push({
              code: "SHAPE-004",
              severity: "error",
              node_id: node.id,
              edge_id: null,
              rule: "attention_heads_div",
              message: `D=${dVal} is not divisible by num_heads=${heads}`,
              fixes: [`Set num_heads to a divisor of ${dVal} (e.g. 4 or 8)`],
            });
          }
        }
        const kv = inputs["key_value"];
        if (kv && (kv.dims.length !== 3 || !dimEquals(kv.dims[2], dDim))) {
          issues.push({
            code: "SHAPE-003",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "attention_kv_dim",
            message: `Key/Value embed dim must match Query D=${formatDim(dDim)}`,
            fixes: ["Add a Linear projection to align Key/Value width"],
          });
        }
        const dNum = dVal ?? numParam(params, "embed_dim", 256);
        paramsCount = 4 * dNum * dNum + 4 * dNum;
        const tNum = dimAsInt(t) ?? 64;
        flopsCount = 4 * tNum * dNum * dNum + 2 * tNum * tNum * dNum;
        outSpec = mkOut([b, t, dDim], "BTD", inSpec.dtype, inSpec.has_runtime_dim);
        break;
      }

      case "recurrent": {
        if (inSpec.dims.length !== 3) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "recurrent_rank",
            message: `${desc.name} requires 3D (B, T, D) input`,
            fixes: ["Connect a BTD sequence"],
          });
          break;
        }
        const [b, t, dDim] = inSpec.dims;
        const dIn = dimAsInt(dDim) ?? numParam(params, "input_size", 128);
        derivedParams.input_size = dIn;
        if (upstreamOwners[primaryPortId]) lockedParams.input_size = upstreamOwners[primaryPortId];
        const hid = numParam(params, "hidden_size", 256);
        const bi = boolParam(params, "bidirectional", false);
        const outD = hid * (bi ? 2 : 1);
        const gates = desc.id === "lstm" ? 4 : desc.id === "gru" ? 3 : 1;
        paramsCount = gates * (dIn * hid + hid * hid + 2 * hid) * (bi ? 2 : 1);
        outSpec = mkOut([b, t, dInt(outD)], "BTD", inSpec.dtype, true);
        break;
      }

      case "flatten": {
        const start = numParam(params, "start_dim", 1);
        const endRaw = numParam(params, "end_dim", -1);
        const rank = inSpec.dims.length;
        const end = endRaw < 0 ? rank + endRaw : endRaw;
        if (start < 0 || start >= rank || end < start || end >= rank) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "flatten_bounds",
            message: `Invalid flatten range [${start}, ${endRaw}] for rank ${rank}`,
            fixes: ["Use start_dim=1, end_dim=-1"],
          });
          break;
        }
        let prod: Dim = dInt(1);
        for (let i = start; i <= end; i++) prod = dMul(prod, inSpec.dims[i]);
        const newDims = [...inSpec.dims.slice(0, start), prod, ...inSpec.dims.slice(end + 1)];
        const newLayout: TensorLayout = newDims.length === 2 ? "BD" : newDims.length === 3 ? "BTD" : "ANY";
        outSpec = mkOut(newDims, newLayout);
        break;
      }

      case "reshape": {
        const target = listParam(params, "target_shape", [-1, 256]);
        const batch = inSpec.dims[0];
        let inProd: Dim = dInt(1);
        for (let i = 1; i < inSpec.dims.length; i++) inProd = dMul(inProd, inSpec.dims[i]);
        const negIdx = target.indexOf(-1);
        const negCount = target.filter((v) => v === -1).length;
        if (negCount > 1) {
          issues.push({
            code: "SHAPE-008",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "reshape_single_neg",
            message: "Reshape target_shape can contain at most one -1",
            fixes: ["Keep only one -1 dimension"],
          });
          break;
        }
        let knownProd = 1;
        for (const v of target) {
          if (v !== -1) knownProd *= v;
        }
        const inInt = dimAsInt(inProd);
        if (knownProd <= 0) {
          issues.push({
            code: "SHAPE-008",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "reshape_positive",
            message: "Reshape dimensions must be positive (or -1)",
            fixes: ["Use positive integers"],
          });
          break;
        }
        const outDims: Dim[] = [batch];
        if (negIdx === -1) {
          if (inInt !== null && inInt !== knownProd) {
            issues.push({
              code: "SHAPE-008",
              severity: "error",
              node_id: node.id,
              edge_id: null,
              rule: "reshape_elements",
              message: `Element count mismatch: input product ${inInt} vs target ${knownProd}`,
              fixes: [`Adjust target_shape or use -1`],
            });
          }
          for (const v of target) outDims.push(dInt(v));
        } else {
          if (inInt !== null && inInt % knownProd !== 0) {
            issues.push({
              code: "SHAPE-008",
              severity: "error",
              node_id: node.id,
              edge_id: null,
              rule: "reshape_div",
              message: `Input product ${inInt} is not divisible by ${knownProd}`,
              fixes: ["Adjust target_shape factors"],
            });
          }
          for (const v of target) {
            outDims.push(v === -1 ? dFloorDiv(inProd, dInt(knownProd)) : dInt(v));
          }
        }
        const newLayout: TensorLayout = outDims.length === 4 ? "NCHW" : outDims.length === 3 ? "BTD" : outDims.length === 2 ? "BD" : "ANY";
        outSpec = mkOut(outDims, newLayout);
        break;
      }

      case "transpose": {
        const d0 = numParam(params, "dim0", 1);
        const d1 = numParam(params, "dim1", 2);
        const rank = inSpec.dims.length;
        if (d0 >= rank || d1 >= rank || d0 < 0 || d1 < 0) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "transpose_axis",
            message: `Transpose axes (${d0}, ${d1}) out of bounds for rank ${rank}`,
            fixes: [`Use axes in 0..${rank - 1}`],
          });
          break;
        }
        const copy = [...inSpec.dims];
        [copy[d0], copy[d1]] = [copy[d1], copy[d0]];
        outSpec = mkOut(copy, inSpec.layout);
        break;
      }

      case "squeeze": {
        const axRaw = numParam(params, "dim", -1);
        const ax = axRaw < 0 ? inSpec.dims.length + axRaw : axRaw;
        if (ax < 0 || ax >= inSpec.dims.length || dimAsInt(inSpec.dims[ax]) !== 1) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "squeeze_dim",
            message: `Cannot squeeze axis ${axRaw} (size ${inSpec.dims[ax] ? formatDim(inSpec.dims[ax]) : "OOB"} != 1)`,
            fixes: ["Select a singleton axis of size 1"],
          });
          break;
        }
        const nextDims = inSpec.dims.filter((_, idx) => idx !== ax);
        const newLayout: TensorLayout = nextDims.length === 2 ? "BD" : nextDims.length === 3 ? "BTD" : "ANY";
        outSpec = mkOut(nextDims, newLayout);
        break;
      }

      case "unsqueeze": {
        const ax = numParam(params, "dim", 1);
        if (ax < 0 || ax > inSpec.dims.length) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "unsqueeze_dim",
            message: `Unsqueeze axis ${ax} out of bounds`,
            fixes: [`Use axis 0..${inSpec.dims.length}`],
          });
          break;
        }
        const nextDims = [...inSpec.dims.slice(0, ax), dInt(1), ...inSpec.dims.slice(ax)];
        const newLayout: TensorLayout = nextDims.length === 4 ? "NCHW" : nextDims.length === 3 ? "BTD" : "ANY";
        outSpec = mkOut(nextDims, newLayout);
        break;
      }

      case "upsample_2d": {
        if (inSpec.dims.length !== 4) {
          issues.push({ code: "SHAPE-001", severity: "error", node_id: node.id, edge_id: null, rule: "upsample_rank", message: "Requires 4D NCHW input", fixes: [] });
          break;
        }
        const scale = numParam(params, "scale_factor", 2);
        const [b, c, h, w] = inSpec.dims;
        const hOut = dMul(h, dInt(scale));
        const wOut = dMul(w, dInt(scale));
        outSpec = mkOut([b, c, hOut, wOut], "NCHW");
        tplVars.H_out = formatDim(hOut);
        tplVars.W_out = formatDim(wOut);
        break;
      }

      case "zero_pad2d": {
        if (inSpec.dims.length !== 4) {
          issues.push({ code: "SHAPE-001", severity: "error", node_id: node.id, edge_id: null, rule: "pad_rank", message: "Requires 4D NCHW input", fixes: [] });
          break;
        }
        const pad = numParam(params, "padding", 1);
        const [b, c, h, w] = inSpec.dims;
        const hOut = dAdd(h, dInt(2 * pad));
        const wOut = dAdd(w, dInt(2 * pad));
        outSpec = mkOut([b, c, hOut, wOut], "NCHW");
        tplVars.H_out = formatDim(hOut);
        tplVars.W_out = formatDim(wOut);
        break;
      }

      case "pixel_shuffle": {
        if (inSpec.dims.length !== 4) {
          issues.push({ code: "SHAPE-001", severity: "error", node_id: node.id, edge_id: null, rule: "ps_rank", message: "Requires 4D NCHW input", fixes: [] });
          break;
        }
        const r = numParam(params, "upscale_factor", 2);
        const [b, c, h, w] = inSpec.dims;
        const cInt = dimAsInt(c);
        if (cInt !== null && cInt % (r * r) !== 0) {
          issues.push({
            code: "SHAPE-004",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "ps_div",
            message: `Channels C=${cInt} must be divisible by r^2=${r * r}`,
            fixes: [`Adjust upstream conv out_channels to a multiple of ${r * r}`],
          });
        }
        outSpec = mkOut([b, dFloorDiv(c, dInt(r * r)), dMul(h, dInt(r)), dMul(w, dInt(r))], "NCHW");
        break;
      }

      case "view_sequence": {
        if (inSpec.dims.length !== 4) {
          issues.push({ code: "SHAPE-001", severity: "error", node_id: node.id, edge_id: null, rule: "vseq_rank", message: "Requires 4D NCHW input", fixes: [] });
          break;
        }
        const [b, c, h, w] = inSpec.dims;
        outSpec = mkOut([b, dMul(h, w), c], "BTD");
        break;
      }

      case "elementwise_merge": {
        const portB = desc.ports.inputs[1]?.id ?? "b";
        const specB = inputs[portB];
        if (!specB) {
          outSpec = { ...inSpec };
          break;
        }
        const bcast = broadcastDims(inSpec.dims, specB.dims);
        if (!bcast.dims) {
          issues.push({
            code: "SHAPE-002",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "broadcast_merge",
            message: `Cannot broadcast ${formatShape(inSpec.dims)} and ${formatShape(specB.dims)} at axis ${bcast.badAxis}`,
            fixes: ["Match dimensions or insert 1x1 Conv2d/Linear projection on one branch"],
          });
          outSpec = { ...inSpec };
        } else {
          outSpec = mkOut(bcast.dims, inSpec.layout);
        }
        tplVars.A = formatShape(inSpec.dims);
        tplVars.B = formatShape(specB.dims);
        tplVars.main = formatShape(inSpec.dims);
        tplVars.skip = formatShape(specB.dims);
        tplVars.Gate = formatShape(specB.dims);
        break;
      }

      case "concat": {
        const specB = inputs["b"];
        if (!specB) {
          outSpec = { ...inSpec };
          break;
        }
        if (inSpec.dims.length !== specB.dims.length) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "concat_rank",
            message: `Concat rank mismatch: ${inSpec.dims.length} vs ${specB.dims.length}`,
            fixes: ["Ensure both inputs have the same rank"],
          });
          break;
        }
        const axRaw = numParam(params, "dim", 1);
        const ax = axRaw < 0 ? inSpec.dims.length + axRaw : axRaw;
        if (ax < 0 || ax >= inSpec.dims.length) {
          issues.push({
            code: "SHAPE-006",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "concat_axis",
            message: `Concat axis ${axRaw} invalid for rank ${inSpec.dims.length}`,
            fixes: ["Set dim=1"],
          });
          break;
        }
        const outDims: Dim[] = [];
        for (let i = 0; i < inSpec.dims.length; i++) {
          if (i === ax) {
            outDims.push(dAdd(inSpec.dims[i], specB.dims[i]));
          } else {
            if (!dimEquals(inSpec.dims[i], specB.dims[i])) {
              issues.push({
                code: "SHAPE-006",
                severity: "error",
                node_id: node.id,
                edge_id: null,
                rule: "concat_align",
                message: `Non-concat axis ${i} mismatch: ${formatDim(inSpec.dims[i])} vs ${formatDim(specB.dims[i])}`,
                fixes: ["Align spatial/sequence dims before Concat"],
              });
            }
            outDims.push(inSpec.dims[i]);
          }
        }
        outSpec = mkOut(outDims, inSpec.layout);
        tplVars.A = formatShape(inSpec.dims);
        tplVars.B = formatShape(specB.dims);
        break;
      }

      case "layer_scale": {
        const chIdx = inSpec.layout === "NCHW" || inSpec.layout === "BCL" ? 1 : inSpec.dims.length - 1;
        const dimVal = dimAsInt(inSpec.dims[chIdx] ?? inSpec.dims[inSpec.dims.length - 1]);
        if (dimVal !== null) {
          derivedParams.dim = dimVal;
          if (upstreamOwners[primaryPortId]) lockedParams.dim = upstreamOwners[primaryPortId];
        }
        const effDim = dimVal ?? numParam(params, "dim", 64);
        paramsCount = effDim;
        flopsCount = estimateSpatialElements(inSpec.dims);
        outSpec = { ...inSpec };
        break;
      }

      case "se_block": {
        if (inSpec.dims.length !== 4) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "se_rank",
            message: `${desc.name} expects 4D NCHW input`,
            fixes: ["Connect a 4D NCHW spatial feature map"],
          });
          break;
        }
        const cInt = dimAsInt(inSpec.dims[1]);
        if (cInt !== null) {
          derivedParams.channels = cInt;
          if (upstreamOwners[primaryPortId]) lockedParams.channels = upstreamOwners[primaryPortId];
        }
        const effC = cInt ?? numParam(params, "channels", 64);
        const red = Math.max(1, numParam(params, "reduction", 16));
        const hid = Math.max(1, Math.trunc(effC / red));
        paramsCount = 2 * effC * hid;
        flopsCount = estimateSpatialElements(inSpec.dims) + 2 * effC * hid;
        outSpec = { ...inSpec };
        break;
      }

      case "channel_shuffle": {
        if (inSpec.dims.length !== 4) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "shuffle_rank",
            message: `${desc.name} requires 4D NCHW input`,
            fixes: ["Connect a 4D NCHW tensor"],
          });
          break;
        }
        const cInt = dimAsInt(inSpec.dims[1]);
        const groups = Math.max(1, numParam(params, "groups", 2));
        if (cInt !== null && cInt % groups !== 0) {
          issues.push({
            code: "SHAPE-004",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "shuffle_groups",
            message: `Channels C=${cInt} must be divisible by groups=${groups}`,
            fixes: [`Set groups dividing ${cInt}`],
          });
        }
        outSpec = { ...inSpec };
        break;
      }

      case "rope": {
        if (inSpec.dims.length !== 3) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "rope_rank",
            message: `${desc.name} expects 3D (B, T, D) sequence`,
            fixes: ["Connect a BTD sequence"],
          });
          break;
        }
        const dIntVal = dimAsInt(inSpec.dims[2]);
        if (dIntVal !== null) {
          derivedParams.embed_dim = dIntVal;
          if (upstreamOwners[primaryPortId]) lockedParams.embed_dim = upstreamOwners[primaryPortId];
          if (dIntVal % 2 !== 0) {
            issues.push({
              code: "SHAPE-004",
              severity: "error",
              node_id: node.id,
              edge_id: null,
              rule: "rope_even_dim",
              message: `RoPE requires even embed_dim D=${dIntVal}`,
              fixes: ["Make upstream width D even"],
            });
          }
        }
        flopsCount = estimateSpatialElements(inSpec.dims) * 4;
        outSpec = { ...inSpec };
        break;
      }

      case "swiglu": {
        if (inSpec.dims.length < 2) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "swiglu_rank",
            message: `${desc.name} requires rank >= 2 input`,
            fixes: ["Connect BD or BTD tensor"],
          });
          break;
        }
        const lastDim = inSpec.dims[inSpec.dims.length - 1];
        const inF = dimAsInt(lastDim);
        if (inF !== null) {
          derivedParams.in_features = inF;
          if (upstreamOwners[primaryPortId]) lockedParams.in_features = upstreamOwners[primaryPortId];
        }
        const effIn = inF ?? numParam(params, "in_features", 256);
        const hidDim = Math.max(1, numParam(params, "hidden_dim", 512));
        paramsCount = 3 * effIn * hidDim;
        const tokens = inSpec.dims.length === 3 ? dimAsInt(inSpec.dims[1]) ?? 32 : 1;
        flopsCount = 6 * effIn * hidDim * tokens;
        outSpec = { ...inSpec };
        break;
      }

      case "vae_reparameterize": {
        const logvar = inputs["logvar"];
        if (!logvar) {
          outSpec = { ...inSpec };
          break;
        }
        const bcast = broadcastDims(inSpec.dims, logvar.dims);
        if (!bcast.dims) {
          issues.push({
            code: "SHAPE-002",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "vae_shape_match",
            message: `Mu ${formatShape(inSpec.dims)} and LogVar ${formatShape(logvar.dims)} shapes incompatible`,
            fixes: ["Match mu and logvar tensor dimensions"],
          });
          outSpec = { ...inSpec };
        } else {
          outSpec = mkOut(bcast.dims, inSpec.layout);
        }
        flopsCount = estimateSpatialElements(inSpec.dims) * 3;
        break;
      }

      case "head_classification": {
        const acceptsBtd = Boolean(desc.rule.config.accepts_btd);
        const acceptsBcl = Boolean(desc.rule.config.accepts_bcl);
        const rankOk =
          inSpec.dims.length === 2 ||
          (acceptsBtd && inSpec.layout === "BTD" && inSpec.dims.length === 3) ||
          (acceptsBcl && inSpec.layout === "BCL" && inSpec.dims.length === 3) ||
          (acceptsBtd && !acceptsBcl && inSpec.dims.length === 3);
        if (!rankOk) {
          issues.push({
            code: "SHAPE-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "head_rank",
            message: `${desc.name} expects 2D (B, D) input, got ${formatShape(inSpec.dims)}`,
            fixes: ["Insert GlobalAvgPool2d or Flatten before head"],
          });
        }
        const featDim = inSpec.layout === "BCL" && inSpec.dims.length === 3 ? inSpec.dims[1] : inSpec.dims[inSpec.dims.length - 1];
        const inF = dimAsInt(featDim);
        if (inF !== null) {
          derivedParams.in_features = inF;
          if (upstreamOwners[primaryPortId]) lockedParams.in_features = upstreamOwners[primaryPortId];
        }
        const nClasses = numParam(params, "num_classes", 10);
        if (taskCard) {
          const headMatches =
            desc.id === taskCard.required_head ||
            (taskCard.task === "audio_classification" && desc.id === "head_audio_classification");
          if (!headMatches) {
            issues.push({
              code: "DATA-001",
              severity: "error",
              node_id: node.id,
              edge_id: null,
              rule: "task_head_type",
              message: `Task Card requires head '${taskCard.required_head}', found '${desc.id}'`,
              fixes: [`Replace with ${taskCard.required_head}`],
            });
          }
          if (nClasses !== taskCard.num_classes) {
            issues.push({
              code: "DATA-001",
              severity: "error",
              node_id: node.id,
              edge_id: null,
              rule: "task_num_classes",
              message: `Head num_classes=${nClasses} differs from Task Card num_classes=${taskCard.num_classes}`,
              fixes: [`Update num_classes to ${taskCard.num_classes}`],
            });
          }
        }
        const effectiveIn = inF ?? numParam(params, "in_features", 256);
        paramsCount = effectiveIn * nClasses + nClasses;
        flopsCount = 2 * effectiveIn * nClasses;
        outSpec = mkOut([inSpec.dims[0], dInt(nClasses)], "BD");
        break;
      }

      case "head_regression": {
        const lastDim = inSpec.dims[inSpec.dims.length - 1];
        const inF = dimAsInt(lastDim);
        if (inF !== null) {
          derivedParams.in_features = inF;
          if (upstreamOwners[primaryPortId]) lockedParams.in_features = upstreamOwners[primaryPortId];
        }
        const outF = numParam(params, "out_features", 1);
        paramsCount = (inF ?? 128) * outF + outF;
        flopsCount = 2 * (inF ?? 128) * outF;
        outSpec = mkOut([inSpec.dims[0], dInt(outF)], "BD");
        break;
      }

      case "head_detection":
      case "head_segmentation": {
        if (inSpec.dims.length !== 4) {
          issues.push({ code: "SHAPE-001", severity: "error", node_id: node.id, edge_id: null, rule: "spatial_head_rank", message: "Requires 4D NCHW input", fixes: [] });
          break;
        }
        const [b, cDim, h, w] = inSpec.dims;
        const cIn = dimAsInt(cDim) ?? numParam(params, "in_channels", 64);
        derivedParams.in_channels = cIn;
        const nClasses = numParam(params, "num_classes", 21);
        const cOut = ruleKind === "head_detection" ? numParam(params, "num_anchors", 9) * (4 + nClasses) : nClasses;
        paramsCount = cIn * cOut + cOut;
        outSpec = mkOut([b, dInt(cOut), h, w], "NCHW");
        tplVars.C_out = cOut;
        break;
      }

      case "opaque": {
        const opName = strParam(params, "op_name", "OpaqueOp");
        const shapeConfirmed = boolParam(params, "shape_confirmed", false);
        const declared = listParam(params, "output_shape", []);
        const validDeclared = declared.filter((d) => Number.isFinite(d) && d > 0);
        if (!shapeConfirmed || validDeclared.length === 0 || validDeclared.length !== declared.length) {
          issues.push({
            code: "CUSTOM-001",
            severity: "error",
            node_id: node.id,
            edge_id: null,
            rule: "opaque_shape_declaration",
            message: `Opaque module '${opName}' requires positive output_shape dimensions and shape_confirmed=true`,
            fixes: ["Set positive output_shape dimensions and confirm shape in Inspector"],
          });
          outSpec = { ...inSpec };
        } else {
          const outDims: Dim[] = [inSpec.dims[0], ...validDeclared.map((v) => dInt(v))];
          const rawLayout = strParam(params, "output_layout", "ANY") as TensorLayout;
          const effLayout: TensorLayout =
            rawLayout === "ANY"
              ? outDims.length === 4
                ? "NCHW"
                : outDims.length === 3
                ? "BTD"
                : outDims.length === 2
                ? "BD"
                : "ANY"
              : rawLayout;
          outSpec = mkOut(outDims, effLayout, inSpec.dtype, inSpec.has_runtime_dim);
          issues.push({
            code: "CUSTOM-001",
            severity: "warning",
            node_id: node.id,
            edge_id: null,
            rule: "opaque_best_effort",
            message: `Opaque module '${opName}' uses best-effort declared shape; weight round-trip is not claimed`,
            fixes: [],
          });
        }
        paramsCount = Math.max(0, numParam(params, "params_count_override", 0));
        tplVars.op_name = opName;
        break;
      }
    }

    outputs[outPortId] = outSpec;
    tplVars.out_shape = formatShape(outSpec.dims);
  }

  const hasError = issues.some((i) => i.severity === "error");
  const hasWarn = issues.some((i) => i.severity === "warning");

  return {
    node_id: node.id,
    status: hasError ? "error" : hasWarn ? "warning" : "valid",
    inputs,
    outputs,
    derived_params: derivedParams,
    locked_params: lockedParams,
    derivation: formatTemplate(desc.derivation_template, { ...tplVars, ...derivedParams }),
    params_count: paramsCount,
    flops_count: flopsCount,
    issues,
  };
}
