from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

# Canonical Dim dict representation matches packages/protocol DimSchema:
# {"kind": "int", "value": int}
# {"kind": "sym", "name": str}
# {"kind": "add"|"mul"|"floordiv", "a": Dim, "b": Dim}
Dim = dict[str, Any]

_SIMPLIFY_CACHE: dict[str, Dim] = {}
_MAX_CACHE = 8192


def d_int(value: int) -> Dim:
    return {"kind": "int", "value": int(value)}


def d_sym(name: str) -> Dim:
    return {"kind": "sym", "name": name}


def raw_key(d: Dim) -> str:
    k = d["kind"]
    if k == "int":
        return f"#{d['value']}"
    if k == "sym":
        return f"${d['name']}"
    if k == "add":
        return f"(+ {raw_key(d['a'])} {raw_key(d['b'])})"
    if k == "mul":
        return f"(* {raw_key(d['a'])} {raw_key(d['b'])})"
    if k == "floordiv":
        return f"(// {raw_key(d['a'])} {raw_key(d['b'])})"
    raise ValueError(f"Unknown Dim kind: {k}")


def floor_div_int(a: int, b: int) -> int:
    # Matches JavaScript Math.floor(a / b) exactly (towards -infinity)
    return math.floor(a / b)


def _flatten_add(d: Dim, out: list[Dim]) -> None:
    if d["kind"] == "add":
        _flatten_add(d["a"], out)
        _flatten_add(d["b"], out)
    else:
        out.append(d)


def _flatten_mul(d: Dim, out: list[Dim]) -> None:
    if d["kind"] == "mul":
        _flatten_mul(d["a"], out)
        _flatten_mul(d["b"], out)
    else:
        out.append(d)


def simplify_dim(d: Dim) -> Dim:
    rk = raw_key(d)
    cached = _SIMPLIFY_CACHE.get(rk)
    if cached is not None:
        return cached

    k = d["kind"]
    if k in ("int", "sym"):
        res = d
    elif k == "add":
        a = simplify_dim(d["a"])
        b = simplify_dim(d["b"])
        terms: list[Dim] = []
        _flatten_add(a, terms)
        _flatten_add(b, terms)
        const_sum = 0
        non_const: list[Dim] = []
        for t in terms:
            if t["kind"] == "int":
                const_sum += int(t["value"])
            else:
                non_const.append(t)
        non_const.sort(key=raw_key)
        if const_sum != 0 or not non_const:
            non_const.append(d_int(const_sum))
        acc = non_const[0]
        for cur in non_const[1:]:
            acc = {"kind": "add", "a": acc, "b": cur}
        res = acc
    elif k == "mul":
        a = simplify_dim(d["a"])
        b = simplify_dim(d["b"])
        terms = []
        _flatten_mul(a, terms)
        _flatten_mul(b, terms)
        const_prod = 1
        non_const = []
        for t in terms:
            if t["kind"] == "int":
                const_prod *= int(t["value"])
            else:
                non_const.append(t)
        if const_prod == 0:
            res = d_int(0)
        else:
            non_const.sort(key=raw_key)
            if const_prod != 1 or not non_const:
                non_const.insert(0, d_int(const_prod))
            acc = non_const[0]
            for cur in non_const[1:]:
                acc = {"kind": "mul", "a": acc, "b": cur}
            res = acc
    elif k == "floordiv":
        a = simplify_dim(d["a"])
        b = simplify_dim(d["b"])
        if b["kind"] == "int" and b["value"] == 1:
            res = a
        elif a["kind"] == "int" and b["kind"] == "int" and b["value"] != 0:
            res = d_int(floor_div_int(a["value"], b["value"]))
        elif a["kind"] == "int" and a["value"] == 0:
            res = d_int(0)
        elif raw_key(a) == raw_key(b):
            res = d_int(1)
        else:
            res = {"kind": "floordiv", "a": a, "b": b}
    else:
        raise ValueError(f"Unknown Dim kind: {k}")

    if len(_SIMPLIFY_CACHE) >= _MAX_CACHE:
        _SIMPLIFY_CACHE.clear()
    _SIMPLIFY_CACHE[rk] = res
    return res


def d_add(a: Dim, b: Dim) -> Dim:
    return simplify_dim({"kind": "add", "a": a, "b": b})


def d_mul(a: Dim, b: Dim) -> Dim:
    return simplify_dim({"kind": "mul", "a": a, "b": b})


def d_floordiv(a: Dim, b: Dim) -> Dim:
    return simplify_dim({"kind": "floordiv", "a": a, "b": b})


def dim_equals(a: Dim, b: Dim) -> bool:
    return raw_key(simplify_dim(a)) == raw_key(simplify_dim(b))


def dim_as_int(d: Dim) -> int | None:
    s = simplify_dim(d)
    return int(s["value"]) if s["kind"] == "int" else None


def dim_is_positive(d: Dim) -> bool | str:
    s = simplify_dim(d)
    k = s["kind"]
    if k == "int":
        return s["value"] > 0
    if k == "sym":
        return True
    if k == "add":
        la = dim_is_positive(s["a"])
        lb = dim_is_positive(s["b"])
        if la is True and lb is True:
            return True
        if s["a"]["kind"] == "sym" and s["b"]["kind"] == "int" and s["b"]["value"] >= 0:
            return True
        return "unknown"
    if k == "mul":
        la = dim_is_positive(s["a"])
        lb = dim_is_positive(s["b"])
        if la is True and lb is True:
            return True
        if s["a"]["kind"] == "int" and s["a"]["value"] <= 0:
            return False
        if s["b"]["kind"] == "int" and s["b"]["value"] <= 0:
            return False
        return "unknown"
    return "unknown"


def format_dim(d: Dim) -> str:
    s = simplify_dim(d)
    k = s["kind"]
    if k == "int":
        return str(s["value"])
    if k == "sym":
        return str(s["name"])
    if k == "add":
        return f"({format_dim(s['a'])}+{format_dim(s['b'])})"
    if k == "mul":
        return f"{format_dim(s['a'])}*{format_dim(s['b'])}"
    if k == "floordiv":
        return f"floor({format_dim(s['a'])}/{format_dim(s['b'])})"
    return "?"


def format_shape(dims: list[Dim]) -> str:
    return "×".join(format_dim(d) for d in dims)


@lru_cache(maxsize=1024)
def parse_dim_value(v: int | str) -> Dim:
    if isinstance(v, int):
        return d_int(v)
    trimmed = str(v).strip()
    if trimmed.lstrip("-").isdigit():
        return d_int(int(trimmed))
    return d_sym(trimmed)


def infer_family(layout: str, dims: list[Dim], is_terminal: bool = False) -> str:
    if is_terminal and len(dims) <= 2:
        return "logits"
    if len(dims) >= 4 or layout == "NCHW":
        return "spatial"
    if len(dims) == 3 or layout in ("BTD", "BCL"):
        return "sequence"
    return "vector"


def tensor_spec_key(spec: dict[str, Any]) -> str:
    dims_str = ",".join(raw_key(simplify_dim(d)) for d in spec["dims"])
    return f"{spec['dtype']}:{spec['layout']}:{spec['family']}:[{dims_str}]"


def unify_single_symbol(expr: Dim, target: int) -> dict[str, int] | None:
    s = simplify_dim(expr)
    k = s["kind"]
    if k == "sym":
        return {str(s["name"]): target}
    if k == "int":
        return {} if s["value"] == target else None
    if k == "add":
        if s["a"]["kind"] == "int":
            return unify_single_symbol(s["b"], target - int(s["a"]["value"]))
        if s["b"]["kind"] == "int":
            return unify_single_symbol(s["a"], target - int(s["b"]["value"]))
    if k == "mul":
        if s["a"]["kind"] == "int" and s["a"]["value"] != 0 and target % int(s["a"]["value"]) == 0:
            return unify_single_symbol(s["b"], target // int(s["a"]["value"]))
        if s["b"]["kind"] == "int" and s["b"]["value"] != 0 and target % int(s["b"]["value"]) == 0:
            return unify_single_symbol(s["a"], target // int(s["b"]["value"]))
    return None
