import type { Dim, TensorFamily, TensorLayout, TensorSpec } from "@layerlab/protocol";

// Structural hash-consing & simplification cache (bounded LRU-style clear if huge)
const SIMPLIFY_CACHE = new Map<string, Dim>();
const MAX_CACHE = 8192;

function cachePut(key: string, val: Dim): Dim {
  if (SIMPLIFY_CACHE.size >= MAX_CACHE) {
    SIMPLIFY_CACHE.clear();
  }
  SIMPLIFY_CACHE.set(key, val);
  return val;
}

export function dInt(value: number): Dim {
  return { kind: "int", value: Math.trunc(value) };
}

export function dSym(name: string): Dim {
  return { kind: "sym", name };
}

export function rawKey(d: Dim): string {
  switch (d.kind) {
    case "int":
      return `#${d.value}`;
    case "sym":
      return `$${d.name}`;
    case "add":
      return `(+ ${rawKey(d.a)} ${rawKey(d.b)})`;
    case "mul":
      return `(* ${rawKey(d.a)} ${rawKey(d.b)})`;
    case "floordiv":
      return `(// ${rawKey(d.a)} ${rawKey(d.b)})`;
  }
}

export function floorDivInt(a: number, b: number): number {
  return Math.floor(a / b);
}

function flattenAdd(d: Dim, out: Dim[]): void {
  if (d.kind === "add") {
    flattenAdd(d.a, out);
    flattenAdd(d.b, out);
  } else {
    out.push(d);
  }
}

function flattenMul(d: Dim, out: Dim[]): void {
  if (d.kind === "mul") {
    flattenMul(d.a, out);
    flattenMul(d.b, out);
  } else {
    out.push(d);
  }
}

export function simplifyDim(d: Dim): Dim {
  const rk = rawKey(d);
  const cached = SIMPLIFY_CACHE.get(rk);
  if (cached) return cached;

  let res: Dim;
  switch (d.kind) {
    case "int":
    case "sym":
      res = d;
      break;
    case "add": {
      const a = simplifyDim(d.a);
      const b = simplifyDim(d.b);
      const terms: Dim[] = [];
      flattenAdd(a, terms);
      flattenAdd(b, terms);
      let constSum = 0;
      const nonConst: Dim[] = [];
      for (const t of terms) {
        if (t.kind === "int") constSum += t.value;
        else nonConst.push(t);
      }
      nonConst.sort((x, y) => rawKey(x).localeCompare(rawKey(y)));
      if (constSum !== 0 || nonConst.length === 0) {
        nonConst.push(dInt(constSum));
      }
      res = nonConst.reduce((acc, cur) => ({ kind: "add", a: acc, b: cur }));
      break;
    }
    case "mul": {
      const a = simplifyDim(d.a);
      const b = simplifyDim(d.b);
      const terms: Dim[] = [];
      flattenMul(a, terms);
      flattenMul(b, terms);
      let constProd = 1;
      const nonConst: Dim[] = [];
      for (const t of terms) {
        if (t.kind === "int") constProd *= t.value;
        else nonConst.push(t);
      }
      if (constProd === 0) {
        res = dInt(0);
        break;
      }
      nonConst.sort((x, y) => rawKey(x).localeCompare(rawKey(y)));
      if (constProd !== 1 || nonConst.length === 0) {
        nonConst.unshift(dInt(constProd));
      }
      res = nonConst.reduce((acc, cur) => ({ kind: "mul", a: acc, b: cur }));
      break;
    }
    case "floordiv": {
      const a = simplifyDim(d.a);
      const b = simplifyDim(d.b);
      if (b.kind === "int" && b.value === 1) {
        res = a;
      } else if (a.kind === "int" && b.kind === "int" && b.value !== 0) {
        res = dInt(floorDivInt(a.value, b.value));
      } else if (a.kind === "int" && a.value === 0) {
        res = dInt(0);
      } else if (rawKey(a) === rawKey(b)) {
        res = dInt(1);
      } else {
        res = { kind: "floordiv", a, b };
      }
      break;
    }
  }
  return cachePut(rk, res);
}

export function dAdd(a: Dim, b: Dim): Dim {
  return simplifyDim({ kind: "add", a, b });
}

export function dMul(a: Dim, b: Dim): Dim {
  return simplifyDim({ kind: "mul", a, b });
}

export function dFloorDiv(a: Dim, b: Dim): Dim {
  return simplifyDim({ kind: "floordiv", a, b });
}

export function dimEquals(a: Dim, b: Dim): boolean {
  return rawKey(simplifyDim(a)) === rawKey(simplifyDim(b));
}

export function dimAsInt(d: Dim): number | null {
  const s = simplifyDim(d);
  return s.kind === "int" ? s.value : null;
}

export function dimHasSymbol(d: Dim): boolean {
  switch (d.kind) {
    case "int":
      return false;
    case "sym":
      return true;
    case "add":
    case "mul":
    case "floordiv":
      return dimHasSymbol(d.a) || dimHasSymbol(d.b);
  }
}

export function dimIsPositive(d: Dim): boolean | "unknown" {
  const s = simplifyDim(d);
  if (s.kind === "int") return s.value > 0;
  if (s.kind === "sym") return true; // symbolic B, T represent positive sizes
  if (s.kind === "add") {
    const la = dimIsPositive(s.a);
    const lb = dimIsPositive(s.b);
    if (la === true && lb === true) return true;
    if (s.a.kind === "sym" && s.b.kind === "int" && s.b.value >= 0) return true;
    return "unknown";
  }
  if (s.kind === "mul") {
    const la = dimIsPositive(s.a);
    const lb = dimIsPositive(s.b);
    if (la === true && lb === true) return true;
    if (s.a.kind === "int" && s.a.value <= 0) return false;
    if (s.b.kind === "int" && s.b.value <= 0) return false;
    return "unknown";
  }
  return "unknown";
}

export function formatDim(d: Dim): string {
  const s = simplifyDim(d);
  switch (s.kind) {
    case "int":
      return String(s.value);
    case "sym":
      return s.name;
    case "add":
      return `(${formatDim(s.a)}+${formatDim(s.b)})`;
    case "mul":
      return `${formatDim(s.a)}*${formatDim(s.b)}`;
    case "floordiv":
      return `floor(${formatDim(s.a)}/${formatDim(s.b)})`;
  }
}

export function formatShape(dims: Dim[]): string {
  return dims.map(formatDim).join("×");
}

export function parseDimValue(v: number | string): Dim {
  if (typeof v === "number") return dInt(v);
  const trimmed = v.trim();
  if (/^-?\d+$/.test(trimmed)) return dInt(parseInt(trimmed, 10));
  return dSym(trimmed);
}

export function inferFamily(layout: TensorLayout, dims: Dim[], isTerminal = false): TensorFamily {
  if (isTerminal && dims.length <= 2) return "logits";
  if (dims.length >= 4 || layout === "NCHW") return "spatial";
  if (dims.length === 3 || layout === "BTD" || layout === "BCL") return "sequence";
  if (dims.length <= 2 || layout === "BD") return "vector";
  return "vector";
}

export function tensorSpecKey(spec: TensorSpec): string {
  return `${spec.dtype}:${spec.layout}:${spec.family}:[${spec.dims.map((d) => rawKey(simplifyDim(d))).join(",")}]`;
}

export function unifySingleSymbol(
  expr: Dim,
  target: number
): Record<string, number> | null {
  const s = simplifyDim(expr);
  if (s.kind === "sym") {
    return { [s.name]: target };
  }
  if (s.kind === "int") {
    return s.value === target ? {} : null;
  }
  if (s.kind === "add") {
    if (s.a.kind === "int") return unifySingleSymbol(s.b, target - s.a.value);
    if (s.b.kind === "int") return unifySingleSymbol(s.a, target - s.b.value);
  }
  if (s.kind === "mul") {
    if (s.a.kind === "int" && s.a.value !== 0 && target % s.a.value === 0) {
      return unifySingleSymbol(s.b, target / s.a.value);
    }
    if (s.b.kind === "int" && s.b.value !== 0 && target % s.b.value === 0) {
      return unifySingleSymbol(s.a, target / s.b.value);
    }
  }
  return null;
}
