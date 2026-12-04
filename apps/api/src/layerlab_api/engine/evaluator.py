from __future__ import annotations

import re
from typing import Any

from .dim import (
    Dim,
    d_add,
    d_floordiv,
    d_int,
    d_mul,
    d_sym,
    dim_as_int,
    dim_equals,
    dim_is_positive,
    format_dim,
    format_shape,
    infer_family,
    parse_dim_value,
    simplify_dim,
)


def _num_param(params: dict[str, Any], key: str, default: float) -> int | float:
    v = params.get(key)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else default


def _int_param(params: dict[str, Any], key: str, default: int) -> int:
    return int(_num_param(params, key, default))


def _bool_param(params: dict[str, Any], key: str, default: bool) -> bool:
    v = params.get(key)
    return v if isinstance(v, bool) else default


def _str_param(params: dict[str, Any], key: str, default: str) -> str:
    v = params.get(key)
    return v if isinstance(v, str) else default


def _pair_param(params: dict[str, Any], key: str, default: tuple[int, int]) -> tuple[int, int]:
    v = params.get(key)
    if isinstance(v, list) and len(v) >= 2:
        return (int(v[0]), int(v[1]))
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        iv = int(v)
        return (iv, iv)
    return default


def _list_param(params: dict[str, Any], key: str, default: list[int]) -> list[int]:
    v = params.get(key)
    if isinstance(v, list):
        return [int(x) for x in v]
    return default


def _merge_default_params(desc: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for pd in desc["params"]:
        name = pd["name"]
        merged[name] = raw[name] if name in raw and raw[name] is not None else pd["default"]
    return merged


def _format_template(tpl: str, vars_map: dict[str, Any]) -> str:
    def repl(match: re.Match[str]) -> str:
        k = match.group(1)
        if k not in vars_map:
            return match.group(0)
        val = vars_map[k]
        if isinstance(val, list):
            return "×".join(str(x) for x in val)
        return str(val)

    return re.sub(r"\{([a-zA-Z0-9_]+)\}", repl, tpl)


def _spatial_out_dim(in_dim: Dim, k: int, s: int, p: int, d: int, ceil_mode: bool = False) -> Dim:
    offset = 2 * p - d * (k - 1) - 1
    if ceil_mode and s > 1:
        return d_add(d_floordiv(d_add(in_dim, d_int(offset + s - 1)), d_int(s)), d_int(1))
    return d_add(d_floordiv(d_add(in_dim, d_int(offset)), d_int(s)), d_int(1))


def _transpose_out_dim(in_dim: Dim, k: int, s: int, p: int, d: int, op: int) -> Dim:
    h_minus_1 = d_add(in_dim, d_int(-1))
    scaled = d_mul(h_minus_1, d_int(s))
    const_term = -2 * p + d * (k - 1) + op + 1
    return d_add(scaled, d_int(const_term))


def _broadcast_dims(a: list[Dim], b: list[Dim]) -> tuple[list[Dim] | None, int | None]:
    length = max(len(a), len(b))
    out: list[Dim] = []
    for i in range(length):
        da = d_int(1) if i < length - len(a) else a[i - (length - len(a))]
        db = d_int(1) if i < length - len(b) else b[i - (length - len(b))]
        ia = dim_as_int(da)
        ib = dim_as_int(db)
        if dim_equals(da, db):
            out.append(simplify_dim(da))
        elif ia == 1:
            out.append(simplify_dim(db))
        elif ib == 1:
            out.append(simplify_dim(da))
        else:
            return None, i
    return out, None


def _estimate_spatial_elements(dims: list[Dim]) -> int:
    prod = 1
    for d in dims[1:]:
        v = dim_as_int(d)
        prod *= v if (v is not None and v > 0) else 16
    return prod


def evaluate_node(
    node: dict[str, Any],
    desc: dict[str, Any],
    inputs: dict[str, dict[str, Any]],
    upstream_owners: dict[str, str],
    task_card: dict[str, Any] | None,
) -> dict[str, Any]:
    params = _merge_default_params(desc, node.get("arch_params", {}))
    issues: list[dict[str, Any]] = []
    derived_params: dict[str, Any] = {}
    locked_params: dict[str, str] = {}
    outputs: dict[str, dict[str, Any]] = {}
    params_count = 0
    flops_count = 0

    for port in desc["ports"]["inputs"]:
        if not port.get("optional", False) and port["id"] not in inputs:
            issues.append({
                "code": "GRAPH-002",
                "severity": "error",
                "node_id": node["id"],
                "edge_id": None,
                "rule": "required_port",
                "message": f"Input port '{port['name']}' is unconnected",
                "fixes": [f"Connect an upstream layer to '{port['name']}'"],
            })

    primary_port_id = desc["ports"]["inputs"][0]["id"] if desc["ports"]["inputs"] else "in"
    in_spec = inputs.get(primary_port_id)

    if in_spec and desc["ports"]["inputs"]:
        allowed = desc["ports"]["inputs"][0]["layouts"]
        if "ANY" not in allowed and in_spec["layout"] not in allowed:
            fixes = (
                ["Insert GlobalAvgPool2d or Flatten before this layer"]
                if in_spec["layout"] == "NCHW" and "BD" in allowed
                else ["Insert a compatible reshape/adapter layer"]
            )
            issues.append({
                "code": "SHAPE-006",
                "severity": "error",
                "node_id": node["id"],
                "edge_id": None,
                "rule": "port_layout",
                "message": f"{desc['name']} expects {'|'.join(allowed)} on '{primary_port_id}', received {in_spec['layout']}",
                "fixes": fixes,
            })

    rule_kind = desc["rule"]["kind"]
    rule_cfg = desc["rule"].get("config", {})
    tpl_vars: dict[str, Any] = dict(params)
    if in_spec:
        tpl_vars["in_shape"] = format_shape(in_spec["dims"])
        tpl_vars["B"] = format_dim(in_spec["dims"][0])
        if in_spec["layout"] == "NCHW" and len(in_spec["dims"]) == 4:
            tpl_vars["C_in"] = format_dim(in_spec["dims"][1])
            tpl_vars["H_in"] = format_dim(in_spec["dims"][2])
            tpl_vars["W_in"] = format_dim(in_spec["dims"][3])
        elif in_spec["layout"] == "BTD" and len(in_spec["dims"]) >= 2:
            tpl_vars["T"] = format_dim(in_spec["dims"][1])
            if len(in_spec["dims"]) == 3:
                tpl_vars["D"] = format_dim(in_spec["dims"][2])
        elif in_spec["layout"] == "BCL" and len(in_spec["dims"]) == 3:
            tpl_vars["C_in"] = format_dim(in_spec["dims"][1])
            tpl_vars["L_in"] = format_dim(in_spec["dims"][2])

    def mk_out(
        dims: list[Dim],
        layout: str,
        dtype: str | None = None,
        has_runtime: bool | None = None,
    ) -> dict[str, Any]:
        dt = dtype or (in_spec["dtype"] if in_spec else "float32")
        hr = has_runtime if has_runtime is not None else (in_spec.get("has_runtime_dim", False) if in_spec else False)
        simp = [simplify_dim(d) for d in dims]
        return {
            "dtype": dt,
            "layout": layout,
            "dims": simp,
            "family": infer_family(layout, simp, desc.get("is_terminal", False)),
            "has_runtime_dim": hr,
        }

    if rule_kind == "input_source":
        batch = d_sym(_str_param(params, "batch_symbol", "B"))
        layout = rule_cfg.get("layout", "NCHW")
        dtype = "float32"
        has_runtime = False
        if layout == "NCHW":
            dims = [batch, d_int(_int_param(params, "channels", 3)), d_int(_int_param(params, "height", 224)), d_int(_int_param(params, "width", 224))]
        elif layout == "BTD":
            seq_len = _int_param(params, "seq_len", 128)
            is_tok = _bool_param(params, "is_token_ids", True)
            has_runtime = True
            if is_tok:
                dims = [batch, d_int(seq_len)]
                dtype = "int64"
            else:
                dims = [batch, d_int(seq_len), d_int(_int_param(params, "embed_dim", 256))]
        elif layout == "BCL":
            dims = [batch, d_int(_int_param(params, "channels", 1)), d_int(_int_param(params, "length", 16000))]
        else:
            dims = [batch, d_int(_int_param(params, "num_features", 32))]

        out_spec = mk_out(dims, layout, dtype, has_runtime)
        outputs[desc["ports"]["outputs"][0]["id"]] = out_spec

        if task_card:
            expected_dims = [parse_dim_value(x) for x in task_card["locked_input_shape"]]
            if (
                task_card["locked_input_layout"] != layout
                or len(expected_dims) != len(dims)
                or not all(dim_equals(ed, d) for ed, d in zip(expected_dims, dims))
            ):
                issues.append({
                    "code": "DATA-002",
                    "severity": "error",
                    "node_id": node["id"],
                    "edge_id": None,
                    "rule": "dataset_input_lock",
                    "message": f"Dataset/Task Card expects {task_card['locked_input_layout']} ({format_shape(expected_dims)}), node emits {layout} ({format_shape(dims)})",
                    "fixes": ["Sync input node parameters to Dataset Draft"],
                })
        tpl_vars["out_shape"] = format_shape(out_spec["dims"])

    elif in_spec is not None:
        out_port_id = desc["ports"]["outputs"][0]["id"]
        out_spec = dict(in_spec)

        if rule_kind == "identity":
            out_spec = dict(in_spec)
            if desc["id"] == "prelu":
                params_count = max(1, _int_param(params, "num_parameters", 1))
                flops_count = _estimate_spatial_elements(in_spec["dims"])

        elif rule_kind in ("conv2d", "depthwise_conv2d"):
            if len(in_spec["dims"]) != 4:
                issues.append({
                    "code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None,
                    "rule": "conv2d_rank", "message": f"{desc['name']} requires rank 4 NCHW input, got rank {len(in_spec['dims'])}",
                    "fixes": ["Connect a 4D NCHW tensor"],
                })
            else:
                b, c_in_dim, h_in, w_in = in_spec["dims"]
                c_in = dim_as_int(c_in_dim)
                is_dw = rule_kind == "depthwise_conv2d"
                is_sep = bool(rule_cfg.get("separable", False))
                k = _pair_param(params, "kernel_size", (3, 3))
                s = _pair_param(params, "stride", (1, 1))
                p = _pair_param(params, "padding", (1, 1))
                d = (1, 1) if is_dw else _pair_param(params, "dilation", (1, 1))
                groups = (c_in or 1) if is_dw else _int_param(params, "groups", 1)
                c_out = (
                    (c_in if c_in is not None else _int_param(params, "channels", 64)) * _int_param(params, "depth_multiplier", 1)
                    if is_dw
                    else _int_param(params, "out_channels", 64)
                )
                if c_in is not None:
                    pkey = "channels" if is_dw else "in_channels"
                    derived_params[pkey] = c_in
                    if primary_port_id in upstream_owners:
                        locked_params[pkey] = upstream_owners[primary_port_id]
                    if c_in % groups != 0:
                        issues.append({
                            "code": "SHAPE-004", "severity": "error", "node_id": node["id"], "edge_id": None,
                            "rule": "conv2d_groups", "message": f"in_channels={c_in} is not divisible by groups={groups}",
                            "fixes": ["Set groups=1 or a divisor of in_channels"],
                        })
                    if not is_dw and c_out % groups != 0:
                        issues.append({
                            "code": "SHAPE-004", "severity": "error", "node_id": node["id"], "edge_id": None,
                            "rule": "conv2d_out_groups", "message": f"out_channels={c_out} is not divisible by groups={groups}",
                            "fixes": ["Set out_channels to a multiple of groups"],
                        })
                h_out = _spatial_out_dim(h_in, k[0], s[0], p[0], d[0])
                w_out = _spatial_out_dim(w_in, k[1], s[1], p[1], d[1])
                if dim_is_positive(h_out) is False or dim_is_positive(w_out) is False:
                    issues.append({
                        "code": "SHAPE-005", "severity": "error", "node_id": node["id"], "edge_id": None,
                        "rule": "conv2d_positive_out",
                        "message": f"Output spatial size ({format_dim(h_out)}×{format_dim(w_out)}) must be positive",
                        "fixes": ["Increase padding or reduce kernel_size/dilation"],
                    })
                out_spec = mk_out([b, d_int(c_out), h_out, w_out], "NCHW")
                c_in_num = c_in if c_in is not None else 64
                has_bias = _bool_param(params, "bias", True)
                if is_sep:
                    params_count = c_in_num * k[0] * k[1] + c_in_num * c_out + (c_out if has_bias else 0)
                else:
                    params_count = int((c_in_num / groups) * c_out * k[0] * k[1]) + (c_out if has_bias else 0)
                hw_out = (dim_as_int(h_out) or 16) * (dim_as_int(w_out) or 16)
                flops_count = 2 * params_count * hw_out
                tpl_vars.update({"C_out": c_out, "H_out": format_dim(h_out), "W_out": format_dim(w_out)})

        elif rule_kind == "conv_transpose2d":
            if len(in_spec["dims"]) != 4:
                issues.append({
                    "code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None,
                    "rule": "conv_transpose2d_rank", "message": f"ConvTranspose2d requires 4D NCHW input, got rank {len(in_spec['dims'])}",
                    "fixes": ["Connect a 4D NCHW tensor"],
                })
            else:
                b, c_in_dim, h_in, w_in = in_spec["dims"]
                c_in = dim_as_int(c_in_dim)
                if c_in is not None:
                    derived_params["in_channels"] = c_in
                    if primary_port_id in upstream_owners:
                        locked_params["in_channels"] = upstream_owners[primary_port_id]
                c_out = _int_param(params, "out_channels", 32)
                k = _pair_param(params, "kernel_size", (2, 2))
                s = _pair_param(params, "stride", (2, 2))
                p = _pair_param(params, "padding", (0, 0))
                op = _pair_param(params, "output_padding", (0, 0))
                d = _pair_param(params, "dilation", (1, 1))
                groups = _int_param(params, "groups", 1)
                h_out = _transpose_out_dim(h_in, k[0], s[0], p[0], d[0], op[0])
                w_out = _transpose_out_dim(w_in, k[1], s[1], p[1], d[1], op[1])
                if dim_is_positive(h_out) is False or dim_is_positive(w_out) is False:
                    issues.append({
                        "code": "SHAPE-005", "severity": "error", "node_id": node["id"], "edge_id": None,
                        "rule": "conv_transpose2d_positive",
                        "message": f"Output size ({format_dim(h_out)}×{format_dim(w_out)}) must be positive",
                        "fixes": ["Reduce padding or increase stride/kernel_size"],
                    })
                out_spec = mk_out([b, d_int(c_out), h_out, w_out], "NCHW")
                c_in_num = c_in if c_in is not None else 64
                params_count = int((c_in_num / groups) * c_out * k[0] * k[1]) + (c_out if _bool_param(params, "bias", True) else 0)
                flops_count = 2 * params_count * ((dim_as_int(h_out) or 16) * (dim_as_int(w_out) or 16))
                tpl_vars.update({"H_out": format_dim(h_out), "W_out": format_dim(w_out)})

        elif rule_kind == "pool2d":
            if len(in_spec["dims"]) != 4:
                issues.append({
                    "code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None,
                    "rule": "pool2d_rank", "message": f"{desc['name']} requires 4D NCHW input", "fixes": ["Connect a 4D NCHW tensor"],
                })
            else:
                b, c, h_in, w_in = in_spec["dims"]
                k = _pair_param(params, "kernel_size", (2, 2))
                s = _pair_param(params, "stride", (2, 2))
                p = _pair_param(params, "padding", (0, 0))
                d = _pair_param(params, "dilation", (1, 1))
                ceil_mode = _bool_param(params, "ceil_mode", False)
                h_out = _spatial_out_dim(h_in, k[0], s[0], p[0], d[0], ceil_mode)
                w_out = _spatial_out_dim(w_in, k[1], s[1], p[1], d[1], ceil_mode)
                if dim_is_positive(h_out) is False or dim_is_positive(w_out) is False:
                    issues.append({
                        "code": "SHAPE-005", "severity": "error", "node_id": node["id"], "edge_id": None,
                        "rule": "pool2d_positive", "message": f"Pool output ({format_dim(h_out)}×{format_dim(w_out)}) must be positive",
                        "fixes": ["Reduce kernel_size or increase padding"],
                    })
                out_spec = mk_out([b, c, h_out, w_out], "NCHW")
                flops_count = (dim_as_int(c) or 64) * (dim_as_int(h_out) or 16) * (dim_as_int(w_out) or 16) * k[0] * k[1]
                tpl_vars.update({"C_out": format_dim(c), "H_out": format_dim(h_out), "W_out": format_dim(w_out)})

        elif rule_kind == "adaptive_pool2d":
            if len(in_spec["dims"]) != 4:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "adaptive_pool_rank", "message": f"{desc['name']} requires 4D NCHW input", "fixes": ["Connect a 4D NCHW tensor"]})
            else:
                b, c, _, _ = in_spec["dims"]
                out_sz = _pair_param(params, "output_size", (1, 1))
                out_spec = mk_out([b, c, d_int(out_sz[0]), d_int(out_sz[1])], "NCHW")
                flops_count = _estimate_spatial_elements(in_spec["dims"])

        elif rule_kind in ("global_avg_pool2d", "global_pool2d"):
            if len(in_spec["dims"]) != 4:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "gap_rank", "message": f"{desc['name']} requires 4D NCHW input", "fixes": ["Connect a 4D NCHW tensor"]})
            else:
                b, c, _, _ = in_spec["dims"]
                out_spec = mk_out([b, c], "BD") if _bool_param(params, "flatten_out", True) else mk_out([b, c, d_int(1), d_int(1)], "NCHW")
                flops_count = _estimate_spatial_elements(in_spec["dims"])

        elif rule_kind == "global_pool1d":
            if len(in_spec["dims"]) != 3:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "op1d_rank", "message": f"{desc['name']} requires 3D (B, C, L) input", "fixes": ["Connect a 3D BCL tensor"]})
            else:
                b, c, _ = in_spec["dims"]
                out_spec = mk_out([b, c], "BD") if _bool_param(params, "flatten_out", True) else mk_out([b, c, d_int(1)], "BCL")
                flops_count = _estimate_spatial_elements(in_spec["dims"])

        elif rule_kind == "adaptive_pool1d":
            if len(in_spec["dims"]) != 3:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "op1d_rank", "message": f"{desc['name']} requires 3D (B, C, L) input", "fixes": ["Connect a 3D BCL tensor"]})
            else:
                b, c, _ = in_spec["dims"]
                out_sz = max(1, _int_param(params, "output_size", 16))
                out_spec = mk_out([b, c, d_int(out_sz)], "BCL")
                flops_count = _estimate_spatial_elements(in_spec["dims"])

        elif rule_kind == "mel_spectrogram":
            if len(in_spec["dims"]) != 3:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "mel_rank", "message": f"{desc['name']} requires 3D (B, C, L) waveform input", "fixes": ["Connect Audio Input (BCL)"]})
            else:
                b, c, l_dim = in_spec["dims"]
                n_fft = max(2, _int_param(params, "n_fft", 400))
                hop = max(1, _int_param(params, "hop_length", 160))
                n_mels = max(1, _int_param(params, "n_mels", 64))
                t_frames = d_add(d_floordiv(d_add(l_dim, d_int(-n_fft)), d_int(hop)), d_int(1))
                if dim_is_positive(t_frames) is False:
                    issues.append({"code": "SHAPE-005", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "mel_frames_positive", "message": f"Audio length {format_dim(l_dim)} < n_fft={n_fft} produces non-positive frames {format_dim(t_frames)}", "fixes": ["Decrease n_fft or connect longer audio waveform"]})
                out_spec = mk_out([b, c, d_int(n_mels), t_frames], "NCHW")
                tpl_vars["T_frames"] = format_dim(t_frames)
                flops_count = (dim_as_int(c) or 1) * n_mels * (dim_as_int(t_frames) or 16) * 8

        elif rule_kind in ("conv1d", "pool1d", "conv_transpose1d"):
            if len(in_spec["dims"]) != 3:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "op1d_rank", "message": f"{desc['name']} requires 3D (B, C, L) input", "fixes": ["Connect a 3D BCL tensor"]})
            else:
                b, c_in_dim, l_in = in_spec["dims"]
                c_in = dim_as_int(c_in_dim)
                k = _int_param(params, "kernel_size", 3)
                s = _int_param(params, "stride", 1)
                p = _int_param(params, "padding", 0)
                d = _int_param(params, "dilation", 1)
                c_out_dim = c_in_dim
                if rule_kind == "conv_transpose1d":
                    l_out = _transpose_out_dim(l_in, k, s, p, d, _int_param(params, "output_padding", 0))
                    c_out = _int_param(params, "out_channels", 64)
                    c_out_dim = d_int(c_out)
                    if c_in is not None:
                        derived_params["in_channels"] = c_in
                        if primary_port_id in upstream_owners:
                            locked_params["in_channels"] = upstream_owners[primary_port_id]
                    params_count = (c_in if c_in is not None else 64) * c_out * k + (c_out if _bool_param(params, "bias", True) else 0)
                elif rule_kind == "conv1d":
                    l_out = _spatial_out_dim(l_in, k, s, p, d)
                    c_out = _int_param(params, "out_channels", 128)
                    groups = _int_param(params, "groups", 1)
                    c_out_dim = d_int(c_out)
                    if c_in is not None:
                        derived_params["in_channels"] = c_in
                        if primary_port_id in upstream_owners:
                            locked_params["in_channels"] = upstream_owners[primary_port_id]
                        if c_in % groups != 0:
                            issues.append({"code": "SHAPE-004", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "conv1d_groups", "message": f"in_channels={c_in} not divisible by groups={groups}", "fixes": ["Set groups=1"]})
                    params_count = int(((c_in if c_in is not None else 64) / groups) * c_out * k) + (c_out if _bool_param(params, "bias", True) else 0)
                else:
                    l_out = _spatial_out_dim(l_in, k, s, p, d, _bool_param(params, "ceil_mode", False))
                if dim_is_positive(l_out) is False:
                    issues.append({"code": "SHAPE-005", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "op1d_positive", "message": f"Output length {format_dim(l_out)} must be positive", "fixes": ["Increase padding or reduce kernel_size"]})
                out_spec = mk_out([b, c_out_dim, l_out], "BCL")
                flops_count = 2 * max(params_count, 1) * (dim_as_int(l_out) or 64)
                tpl_vars["L_out"] = format_dim(l_out)

        elif rule_kind == "norm_channels":
            exp_rank = rule_cfg.get("rank", 4)
            allowed_ranks = exp_rank if isinstance(exp_rank, list) else [exp_rank]
            if len(in_spec["dims"]) not in allowed_ranks:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "norm_rank", "message": f"{desc['name']} expects rank {'|'.join(map(str, allowed_ranks))}, got {len(in_spec['dims'])}", "fixes": ["Check upstream tensor rank"]})
            else:
                c_int = dim_as_int(in_spec["dims"][1])
                if c_int is not None:
                    derived_params["num_features"] = c_int
                    if primary_port_id in upstream_owners:
                        locked_params["num_features"] = upstream_owners[primary_port_id]
                    params_count = 2 * c_int if _bool_param(params, "affine", True) else 0
                out_spec = dict(in_spec)
                flops_count = _estimate_spatial_elements(in_spec["dims"]) * 2

        elif rule_kind == "norm_last_dim":
            last_int = dim_as_int(in_spec["dims"][-1])
            if last_int is not None:
                derived_params["normalized_shape"] = last_int
                if primary_port_id in upstream_owners:
                    locked_params["normalized_shape"] = upstream_owners[primary_port_id]
                params_count = last_int if desc["id"] == "rms_norm" else (2 * last_int if _bool_param(params, "elementwise_affine", True) else 0)
            out_spec = dict(in_spec)
            flops_count = _estimate_spatial_elements(in_spec["dims"]) * 2

        elif rule_kind == "group_norm":
            c_int = dim_as_int(in_spec["dims"][1])
            groups = _int_param(params, "num_groups", 8)
            if c_int is not None:
                derived_params["num_channels"] = c_int
                if primary_port_id in upstream_owners:
                    locked_params["num_channels"] = upstream_owners[primary_port_id]
                if c_int % groups != 0:
                    issues.append({"code": "SHAPE-004", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "group_norm_div", "message": f"num_channels={c_int} is not divisible by num_groups={groups}", "fixes": [f"Choose num_groups dividing {c_int}"]})
                params_count = 2 * c_int
            out_spec = dict(in_spec)

        elif rule_kind == "linear":
            in_f = dim_as_int(in_spec["dims"][-1])
            out_f = _int_param(params, "out_features", 256)
            if in_f is not None:
                derived_params["in_features"] = in_f
                if primary_port_id in upstream_owners:
                    locked_params["in_features"] = upstream_owners[primary_port_id]
            eff_in = in_f if in_f is not None else _int_param(params, "in_features", 256)
            params_count = eff_in * out_f + (out_f if _bool_param(params, "bias", True) else 0)
            out_spec = mk_out([*in_spec["dims"][:-1], d_int(out_f)], in_spec["layout"])
            tokens = (dim_as_int(in_spec["dims"][1]) or 32) if len(in_spec["dims"]) == 3 else 1
            flops_count = 2 * eff_in * out_f * tokens

        elif rule_kind == "bilinear":
            in2 = inputs.get("in2")
            if len(in_spec["dims"]) != 2 or (in2 and len(in2["dims"]) != 2):
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "bilinear_rank", "message": "Bilinear requires 2D (B, D) inputs", "fixes": ["Flatten upstream tensors to 2D"]})
            else:
                d1 = dim_as_int(in_spec["dims"][1]) or _int_param(params, "in1_features", 64)
                d2 = (dim_as_int(in2["dims"][1]) if in2 else None) or _int_param(params, "in2_features", 64)
                derived_params["in1_features"] = d1
                derived_params["in2_features"] = d2
                out_f = _int_param(params, "out_features", 64)
                params_count = d1 * d2 * out_f + (out_f if _bool_param(params, "bias", True) else 0)
                flops_count = 2 * d1 * d2 * out_f
                out_spec = mk_out([in_spec["dims"][0], d_int(out_f)], "BD")

        elif rule_kind == "embedding":
            if len(in_spec["dims"]) != 2:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "embedding_rank", "message": f"Embedding expects 2D token IDs (B, T), got rank {len(in_spec['dims'])}", "fixes": ["Set Sequence Input is_token_ids=true"]})
            else:
                vocab = _int_param(params, "num_embeddings", 30522)
                emb_dim = _int_param(params, "embedding_dim", 256)
                params_count = vocab * emb_dim
                out_spec = mk_out([in_spec["dims"][0], in_spec["dims"][1], d_int(emb_dim)], "BTD", "float32")

        elif rule_kind == "positional_encoding":
            if len(in_spec["dims"]) != 3:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "posenc_rank", "message": f"{desc['name']} expects 3D (B, T, D) sequence", "fixes": ["Place after Token Embedding or Patch Embed"]})
            else:
                d_val = dim_as_int(in_spec["dims"][2])
                if d_val is not None:
                    derived_params["embed_dim"] = d_val
                    if primary_port_id in upstream_owners:
                        locked_params["embed_dim"] = upstream_owners[primary_port_id]
                max_len = _int_param(params, "max_len", 512)
                seq_len = dim_as_int(in_spec["dims"][1])
                learned = bool(rule_cfg.get("learned", False))
                if learned and seq_len is not None and seq_len > max_len:
                    issues.append({"code": "SHAPE-007", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "posenc_maxlen", "message": f"Sequence length T={seq_len} exceeds learned positional max_len={max_len}", "fixes": [f"Increase max_len to at least {seq_len}"]})
                params_count = max_len * (d_val if d_val is not None else _int_param(params, "embed_dim", 256)) if learned else 0
                out_spec = dict(in_spec)

        elif rule_kind == "patch_embed":
            if len(in_spec["dims"]) != 4:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "patch_embed_rank", "message": f"PatchEmbed requires 4D NCHW image, got rank {len(in_spec['dims'])}", "fixes": ["Connect an Image Input or 4D feature map"]})
            else:
                b, c_dim, h_dim, w_dim = in_spec["dims"]
                c = dim_as_int(c_dim)
                h = dim_as_int(h_dim)
                w = dim_as_int(w_dim)
                patch = _int_param(params, "patch_size", 16)
                emb = _int_param(params, "embed_dim", 256)
                if c is not None:
                    derived_params["in_channels"] = c
                    if primary_port_id in upstream_owners:
                        locked_params["in_channels"] = upstream_owners[primary_port_id]
                if h is not None and h % patch != 0:
                    issues.append({"code": "SHAPE-004", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "patch_div_h", "message": f"Image height H={h} is not divisible by patch_size={patch}", "fixes": [f"Choose patch_size dividing {h}"]})
                if w is not None and w % patch != 0:
                    issues.append({"code": "SHAPE-004", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "patch_div_w", "message": f"Image width W={w} is not divisible by patch_size={patch}", "fixes": [f"Choose patch_size dividing {w}"]})
                t_out = d_mul(d_floordiv(h_dim, d_int(patch)), d_floordiv(w_dim, d_int(patch)))
                params_count = (c or 3) * patch * patch * emb + emb
                flops_count = 2 * params_count * (dim_as_int(t_out) or 196)
                out_spec = mk_out([b, t_out, d_int(emb)], "BTD")

        elif rule_kind == "cls_token_prepend":
            if len(in_spec["dims"]) != 3:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "cls_rank", "message": "Prepend [CLS] requires 3D (B, T, D) input", "fixes": ["Connect a BTD sequence"]})
            else:
                b, t, d = in_spec["dims"]
                d_val = dim_as_int(d)
                if d_val is not None:
                    derived_params["embed_dim"] = d_val
                    if primary_port_id in upstream_owners:
                        locked_params["embed_dim"] = upstream_owners[primary_port_id]
                params_count = d_val if d_val is not None else _int_param(params, "embed_dim", 256)
                out_spec = mk_out([b, d_add(t, d_int(1)), d], "BTD", in_spec["dtype"], in_spec.get("has_runtime_dim", False))

        elif rule_kind == "attention":
            if len(in_spec["dims"]) != 3:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "attention_rank", "message": f"{desc['name']} requires 3D (B, T, D) query input", "fixes": ["Connect a BTD sequence"]})
            else:
                b, t, d_dim = in_spec["dims"]
                d_val = dim_as_int(d_dim)
                heads = _int_param(params, "num_heads", 8)
                if d_val is not None:
                    derived_params["embed_dim"] = d_val
                    if primary_port_id in upstream_owners:
                        locked_params["embed_dim"] = upstream_owners[primary_port_id]
                    if d_val % heads != 0:
                        issues.append({"code": "SHAPE-004", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "attention_heads_div", "message": f"D={d_val} is not divisible by num_heads={heads}", "fixes": [f"Set num_heads to a divisor of {d_val} (e.g. 4 or 8)"]})
                kv = inputs.get("key_value")
                if kv and (len(kv["dims"]) != 3 or not dim_equals(kv["dims"][2], d_dim)):
                    issues.append({"code": "SHAPE-003", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "attention_kv_dim", "message": f"Key/Value embed dim must match Query D={format_dim(d_dim)}", "fixes": ["Add a Linear projection to align Key/Value width"]})
                d_num = d_val if d_val is not None else _int_param(params, "embed_dim", 256)
                params_count = 4 * d_num * d_num + 4 * d_num
                t_num = dim_as_int(t) or 64
                flops_count = 4 * t_num * d_num * d_num + 2 * t_num * t_num * d_num
                out_spec = mk_out([b, t, d_dim], "BTD", in_spec["dtype"], in_spec.get("has_runtime_dim", False))

        elif rule_kind == "recurrent":
            if len(in_spec["dims"]) != 3:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "recurrent_rank", "message": f"{desc['name']} requires 3D (B, T, D) input", "fixes": ["Connect a BTD sequence"]})
            else:
                b, t, d_dim = in_spec["dims"]
                d_in = dim_as_int(d_dim) or _int_param(params, "input_size", 128)
                derived_params["input_size"] = d_in
                if primary_port_id in upstream_owners:
                    locked_params["input_size"] = upstream_owners[primary_port_id]
                hid = _int_param(params, "hidden_size", 256)
                bi = _bool_param(params, "bidirectional", False)
                out_d = hid * (2 if bi else 1)
                gates = 4 if desc["id"] == "lstm" else (3 if desc["id"] == "gru" else 1)
                params_count = gates * (d_in * hid + hid * hid + 2 * hid) * (2 if bi else 1)
                out_spec = mk_out([b, t, d_int(out_d)], "BTD", in_spec["dtype"], True)

        elif rule_kind == "flatten":
            start = _int_param(params, "start_dim", 1)
            end_raw = _int_param(params, "end_dim", -1)
            rank = len(in_spec["dims"])
            end = rank + end_raw if end_raw < 0 else end_raw
            if start < 0 or start >= rank or end < start or end >= rank:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "flatten_bounds", "message": f"Invalid flatten range [{start}, {end_raw}] for rank {rank}", "fixes": ["Use start_dim=1, end_dim=-1"]})
            else:
                prod: Dim = d_int(1)
                for i in range(start, end + 1):
                    prod = d_mul(prod, in_spec["dims"][i])
                new_dims = [*in_spec["dims"][:start], prod, *in_spec["dims"][end + 1 :]]
                new_layout = "BD" if len(new_dims) == 2 else ("BTD" if len(new_dims) == 3 else "ANY")
                out_spec = mk_out(new_dims, new_layout)

        elif rule_kind == "reshape":
            target = _list_param(params, "target_shape", [-1, 256])
            batch = in_spec["dims"][0]
            in_prod: Dim = d_int(1)
            for d in in_spec["dims"][1:]:
                in_prod = d_mul(in_prod, d)
            neg_count = sum(1 for v in target if v == -1)
            if neg_count > 1:
                issues.append({"code": "SHAPE-008", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "reshape_single_neg", "message": "Reshape target_shape can contain at most one -1", "fixes": ["Keep only one -1 dimension"]})
            else:
                known_prod = 1
                for v in target:
                    if v != -1:
                        known_prod *= v
                in_int = dim_as_int(in_prod)
                if known_prod <= 0:
                    issues.append({"code": "SHAPE-008", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "reshape_positive", "message": "Reshape dimensions must be positive (or -1)", "fixes": ["Use positive integers"]})
                else:
                    out_dims: list[Dim] = [batch]
                    if -1 not in target:
                        if in_int is not None and in_int != known_prod:
                            issues.append({"code": "SHAPE-008", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "reshape_elements", "message": f"Element count mismatch: input product {in_int} vs target {known_prod}", "fixes": ["Adjust target_shape or use -1"]})
                        for v in target:
                            out_dims.append(d_int(v))
                    else:
                        if in_int is not None and in_int % known_prod != 0:
                            issues.append({"code": "SHAPE-008", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "reshape_div", "message": f"Input product {in_int} is not divisible by {known_prod}", "fixes": ["Adjust target_shape factors"]})
                        for v in target:
                            out_dims.append(d_floordiv(in_prod, d_int(known_prod)) if v == -1 else d_int(v))
                    new_layout = "NCHW" if len(out_dims) == 4 else ("BTD" if len(out_dims) == 3 else ("BD" if len(out_dims) == 2 else "ANY"))
                    out_spec = mk_out(out_dims, new_layout)

        elif rule_kind == "transpose":
            d0 = _int_param(params, "dim0", 1)
            d1 = _int_param(params, "dim1", 2)
            rank = len(in_spec["dims"])
            if d0 >= rank or d1 >= rank or d0 < 0 or d1 < 0:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "transpose_axis", "message": f"Transpose axes ({d0}, {d1}) out of bounds for rank {rank}", "fixes": [f"Use axes in 0..{rank - 1}"]})
            else:
                copy = list(in_spec["dims"])
                copy[d0], copy[d1] = copy[d1], copy[d0]
                out_spec = mk_out(copy, in_spec["layout"])

        elif rule_kind == "squeeze":
            ax_raw = _int_param(params, "dim", -1)
            ax = len(in_spec["dims"]) + ax_raw if ax_raw < 0 else ax_raw
            if ax < 0 or ax >= len(in_spec["dims"]) or dim_as_int(in_spec["dims"][ax]) != 1:
                cur_sz = format_dim(in_spec["dims"][ax]) if 0 <= ax < len(in_spec["dims"]) else "OOB"
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "squeeze_dim", "message": f"Cannot squeeze axis {ax_raw} (size {cur_sz} != 1)", "fixes": ["Select a singleton axis of size 1"]})
            else:
                next_dims = [d for i, d in enumerate(in_spec["dims"]) if i != ax]
                new_layout = "BD" if len(next_dims) == 2 else ("BTD" if len(next_dims) == 3 else "ANY")
                out_spec = mk_out(next_dims, new_layout)

        elif rule_kind == "unsqueeze":
            ax = _int_param(params, "dim", 1)
            if ax < 0 or ax > len(in_spec["dims"]):
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "unsqueeze_dim", "message": f"Unsqueeze axis {ax} out of bounds", "fixes": [f"Use axis 0..{len(in_spec['dims'])}"]})
            else:
                next_dims = [*in_spec["dims"][:ax], d_int(1), *in_spec["dims"][ax:]]
                new_layout = "NCHW" if len(next_dims) == 4 else ("BTD" if len(next_dims) == 3 else "ANY")
                out_spec = mk_out(next_dims, new_layout)

        elif rule_kind == "upsample_2d":
            if len(in_spec["dims"]) != 4:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "upsample_rank", "message": "Requires 4D NCHW input", "fixes": []})
            else:
                scale = _int_param(params, "scale_factor", 2)
                b, c, h, w = in_spec["dims"]
                h_out, w_out = d_mul(h, d_int(scale)), d_mul(w, d_int(scale))
                out_spec = mk_out([b, c, h_out, w_out], "NCHW")
                tpl_vars.update({"H_out": format_dim(h_out), "W_out": format_dim(w_out)})

        elif rule_kind == "zero_pad2d":
            if len(in_spec["dims"]) != 4:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "pad_rank", "message": "Requires 4D NCHW input", "fixes": []})
            else:
                pad = _int_param(params, "padding", 1)
                b, c, h, w = in_spec["dims"]
                h_out, w_out = d_add(h, d_int(2 * pad)), d_add(w, d_int(2 * pad))
                out_spec = mk_out([b, c, h_out, w_out], "NCHW")
                tpl_vars.update({"H_out": format_dim(h_out), "W_out": format_dim(w_out)})

        elif rule_kind == "pixel_shuffle":
            if len(in_spec["dims"]) != 4:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "ps_rank", "message": "Requires 4D NCHW input", "fixes": []})
            else:
                r = _int_param(params, "upscale_factor", 2)
                b, c, h, w = in_spec["dims"]
                c_int = dim_as_int(c)
                if c_int is not None and c_int % (r * r) != 0:
                    issues.append({"code": "SHAPE-004", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "ps_div", "message": f"Channels C={c_int} must be divisible by r^2={r * r}", "fixes": [f"Adjust upstream conv out_channels to a multiple of {r * r}"]})
                out_spec = mk_out([b, d_floordiv(c, d_int(r * r)), d_mul(h, d_int(r)), d_mul(w, d_int(r))], "NCHW")

        elif rule_kind == "view_sequence":
            if len(in_spec["dims"]) != 4:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "vseq_rank", "message": "Requires 4D NCHW input", "fixes": []})
            else:
                b, c, h, w = in_spec["dims"]
                out_spec = mk_out([b, d_mul(h, w), c], "BTD")

        elif rule_kind == "elementwise_merge":
            port_b = desc["ports"]["inputs"][1]["id"] if len(desc["ports"]["inputs"]) > 1 else "b"
            spec_b = inputs.get(port_b)
            if spec_b is None:
                out_spec = dict(in_spec)
            else:
                bcast, bad_axis = _broadcast_dims(in_spec["dims"], spec_b["dims"])
                if bcast is None:
                    issues.append({"code": "SHAPE-002", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "broadcast_merge", "message": f"Cannot broadcast {format_shape(in_spec['dims'])} and {format_shape(spec_b['dims'])} at axis {bad_axis}", "fixes": ["Match dimensions or insert 1x1 Conv2d/Linear projection on one branch"]})
                    out_spec = dict(in_spec)
                else:
                    out_spec = mk_out(bcast, in_spec["layout"])
                tpl_vars.update({"A": format_shape(in_spec["dims"]), "B": format_shape(spec_b["dims"]), "main": format_shape(in_spec["dims"]), "skip": format_shape(spec_b["dims"]), "Gate": format_shape(spec_b["dims"])})

        elif rule_kind == "concat":
            spec_b = inputs.get("b")
            if spec_b is None:
                out_spec = dict(in_spec)
            elif len(in_spec["dims"]) != len(spec_b["dims"]):
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "concat_rank", "message": f"Concat rank mismatch: {len(in_spec['dims'])} vs {len(spec_b['dims'])}", "fixes": ["Ensure both inputs have the same rank"]})
            else:
                ax_raw = _int_param(params, "dim", 1)
                ax = len(in_spec["dims"]) + ax_raw if ax_raw < 0 else ax_raw
                if ax < 0 or ax >= len(in_spec["dims"]):
                    issues.append({"code": "SHAPE-006", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "concat_axis", "message": f"Concat axis {ax_raw} invalid for rank {len(in_spec['dims'])}", "fixes": ["Set dim=1"]})
                else:
                    out_dims = []
                    for i in range(len(in_spec["dims"])):
                        if i == ax:
                            out_dims.append(d_add(in_spec["dims"][i], spec_b["dims"][i]))
                        else:
                            if not dim_equals(in_spec["dims"][i], spec_b["dims"][i]):
                                issues.append({"code": "SHAPE-006", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "concat_align", "message": f"Non-concat axis {i} mismatch: {format_dim(in_spec['dims'][i])} vs {format_dim(spec_b['dims'][i])}", "fixes": ["Align spatial/sequence dims before Concat"]})
                            out_dims.append(in_spec["dims"][i])
                    out_spec = mk_out(out_dims, in_spec["layout"])
                    tpl_vars.update({"A": format_shape(in_spec["dims"]), "B": format_shape(spec_b["dims"])})

        elif rule_kind == "layer_scale":
            ch_idx = 1 if in_spec["layout"] in ("NCHW", "BCL") else len(in_spec["dims"]) - 1
            dim_val = dim_as_int(in_spec["dims"][ch_idx] if ch_idx < len(in_spec["dims"]) else in_spec["dims"][-1])
            if dim_val is not None:
                derived_params["dim"] = dim_val
                if primary_port_id in upstream_owners:
                    locked_params["dim"] = upstream_owners[primary_port_id]
            eff_dim = dim_val if dim_val is not None else _int_param(params, "dim", 64)
            params_count = eff_dim
            flops_count = _estimate_spatial_elements(in_spec["dims"])
            out_spec = dict(in_spec)

        elif rule_kind == "se_block":
            if len(in_spec["dims"]) != 4:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "se_rank", "message": f"{desc['name']} expects 4D NCHW input", "fixes": ["Connect a 4D NCHW spatial feature map"]})
            else:
                c_int = dim_as_int(in_spec["dims"][1])
                if c_int is not None:
                    derived_params["channels"] = c_int
                    if primary_port_id in upstream_owners:
                        locked_params["channels"] = upstream_owners[primary_port_id]
                eff_c = c_int if c_int is not None else _int_param(params, "channels", 64)
                red = max(1, _int_param(params, "reduction", 16))
                hid = max(1, int(eff_c / red))
                params_count = 2 * eff_c * hid
                flops_count = _estimate_spatial_elements(in_spec["dims"]) + 2 * eff_c * hid
                out_spec = dict(in_spec)

        elif rule_kind == "channel_shuffle":
            if len(in_spec["dims"]) != 4:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "shuffle_rank", "message": f"{desc['name']} requires 4D NCHW input", "fixes": ["Connect a 4D NCHW tensor"]})
            else:
                c_int = dim_as_int(in_spec["dims"][1])
                groups = max(1, _int_param(params, "groups", 2))
                if c_int is not None and c_int % groups != 0:
                    issues.append({"code": "SHAPE-004", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "shuffle_groups", "message": f"Channels C={c_int} must be divisible by groups={groups}", "fixes": [f"Set groups dividing {c_int}"]})
                out_spec = dict(in_spec)

        elif rule_kind == "rope":
            if len(in_spec["dims"]) != 3:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "rope_rank", "message": f"{desc['name']} expects 3D (B, T, D) sequence", "fixes": ["Connect a BTD sequence"]})
            else:
                d_val = dim_as_int(in_spec["dims"][2])
                if d_val is not None:
                    derived_params["embed_dim"] = d_val
                    if primary_port_id in upstream_owners:
                        locked_params["embed_dim"] = upstream_owners[primary_port_id]
                    if d_val % 2 != 0:
                        issues.append({"code": "SHAPE-004", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "rope_even_dim", "message": f"RoPE requires even embed_dim D={d_val}", "fixes": ["Make upstream width D even"]})
                flops_count = _estimate_spatial_elements(in_spec["dims"]) * 4
                out_spec = dict(in_spec)

        elif rule_kind == "swiglu":
            if len(in_spec["dims"]) < 2:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "swiglu_rank", "message": f"{desc['name']} requires rank >= 2 input", "fixes": ["Connect BD or BTD tensor"]})
            else:
                in_f = dim_as_int(in_spec["dims"][-1])
                if in_f is not None:
                    derived_params["in_features"] = in_f
                    if primary_port_id in upstream_owners:
                        locked_params["in_features"] = upstream_owners[primary_port_id]
                eff_in = in_f if in_f is not None else _int_param(params, "in_features", 256)
                hid_dim = max(1, _int_param(params, "hidden_dim", 512))
                params_count = 3 * eff_in * hid_dim
                tokens = (dim_as_int(in_spec["dims"][1]) or 32) if len(in_spec["dims"]) == 3 else 1
                flops_count = 6 * eff_in * hid_dim * tokens
                out_spec = dict(in_spec)

        elif rule_kind == "vae_reparameterize":
            logvar = inputs.get("logvar")
            if logvar is None:
                out_spec = dict(in_spec)
            else:
                bcast, _ = _broadcast_dims(in_spec["dims"], logvar["dims"])
                if bcast is None:
                    issues.append({"code": "SHAPE-002", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "vae_shape_match", "message": f"Mu {format_shape(in_spec['dims'])} and LogVar {format_shape(logvar['dims'])} shapes incompatible", "fixes": ["Match mu and logvar tensor dimensions"]})
                    out_spec = dict(in_spec)
                else:
                    out_spec = mk_out(bcast, in_spec["layout"])
            flops_count = _estimate_spatial_elements(in_spec["dims"]) * 3

        elif rule_kind == "head_classification":
            accepts_btd = bool(rule_cfg.get("accepts_btd", False))
            accepts_bcl = bool(rule_cfg.get("accepts_bcl", False))
            rank_ok = (
                len(in_spec["dims"]) == 2
                or (accepts_btd and in_spec["layout"] == "BTD" and len(in_spec["dims"]) == 3)
                or (accepts_bcl and in_spec["layout"] == "BCL" and len(in_spec["dims"]) == 3)
                or (accepts_btd and not accepts_bcl and len(in_spec["dims"]) == 3)
            )
            if not rank_ok:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "head_rank", "message": f"{desc['name']} expects 2D (B, D) input, got {format_shape(in_spec['dims'])}", "fixes": ["Insert GlobalAvgPool2d or Flatten before head"]})
            feat_dim = in_spec["dims"][1] if (in_spec["layout"] == "BCL" and len(in_spec["dims"]) == 3) else in_spec["dims"][-1]
            in_f = dim_as_int(feat_dim)
            if in_f is not None:
                derived_params["in_features"] = in_f
                if primary_port_id in upstream_owners:
                    locked_params["in_features"] = upstream_owners[primary_port_id]
            n_classes = _int_param(params, "num_classes", 10)
            if task_card:
                head_matches = (
                    desc["id"] == task_card["required_head"]
                    or (task_card["task"] == "audio_classification" and desc["id"] == "head_audio_classification")
                )
                if not head_matches:
                    issues.append({"code": "DATA-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "task_head_type", "message": f"Task Card requires head '{task_card['required_head']}', found '{desc['id']}'", "fixes": [f"Replace with {task_card['required_head']}"]})
                if n_classes != task_card["num_classes"]:
                    issues.append({"code": "DATA-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "task_num_classes", "message": f"Head num_classes={n_classes} differs from Task Card num_classes={task_card['num_classes']}", "fixes": [f"Update num_classes to {task_card['num_classes']}"]})
            eff_in = in_f if in_f is not None else _int_param(params, "in_features", 256)
            params_count = eff_in * n_classes + n_classes
            flops_count = 2 * eff_in * n_classes
            out_spec = mk_out([in_spec["dims"][0], d_int(n_classes)], "BD")

        elif rule_kind == "head_regression":
            in_f = dim_as_int(in_spec["dims"][-1])
            if in_f is not None:
                derived_params["in_features"] = in_f
                if primary_port_id in upstream_owners:
                    locked_params["in_features"] = upstream_owners[primary_port_id]
            out_f = _int_param(params, "out_features", 1)
            eff_in = in_f if in_f is not None else 128
            params_count = eff_in * out_f + out_f
            flops_count = 2 * eff_in * out_f
            out_spec = mk_out([in_spec["dims"][0], d_int(out_f)], "BD")

        elif rule_kind in ("head_detection", "head_segmentation"):
            if len(in_spec["dims"]) != 4:
                issues.append({"code": "SHAPE-001", "severity": "error", "node_id": node["id"], "edge_id": None, "rule": "spatial_head_rank", "message": "Requires 4D NCHW input", "fixes": []})
            else:
                b, c_dim, h, w = in_spec["dims"]
                c_in = dim_as_int(c_dim) or _int_param(params, "in_channels", 64)
                derived_params["in_channels"] = c_in
                n_classes = _int_param(params, "num_classes", 21)
                c_out = _int_param(params, "num_anchors", 9) * (4 + n_classes) if rule_kind == "head_detection" else n_classes
                params_count = c_in * c_out + c_out
                out_spec = mk_out([b, d_int(c_out), h, w], "NCHW")
                tpl_vars["C_out"] = c_out

        elif rule_kind == "opaque":
            op_name = _str_param(params, "op_name", "OpaqueOp")
            shape_confirmed = _bool_param(params, "shape_confirmed", False)
            declared = _list_param(params, "output_shape", [])
            valid_declared = [d for d in declared if d > 0]
            if not shape_confirmed or not valid_declared or len(valid_declared) != len(declared):
                issues.append({
                    "code": "CUSTOM-001",
                    "severity": "error",
                    "node_id": node["id"],
                    "edge_id": None,
                    "rule": "opaque_shape_declaration",
                    "message": f"Opaque module '{op_name}' requires positive output_shape dimensions and shape_confirmed=true",
                    "fixes": ["Set positive output_shape dimensions and confirm shape in Inspector"],
                })
                out_spec = dict(in_spec)
            else:
                out_dims = [in_spec["dims"][0], *[d_int(v) for v in valid_declared]]
                raw_layout = _str_param(params, "output_layout", "ANY")
                if raw_layout == "ANY":
                    eff_layout = "NCHW" if len(out_dims) == 4 else ("BTD" if len(out_dims) == 3 else ("BD" if len(out_dims) == 2 else "ANY"))
                else:
                    eff_layout = raw_layout
                out_spec = mk_out(out_dims, eff_layout, in_spec["dtype"], in_spec.get("has_runtime_dim", False))
                issues.append({
                    "code": "CUSTOM-001",
                    "severity": "warning",
                    "node_id": node["id"],
                    "edge_id": None,
                    "rule": "opaque_best_effort",
                    "message": f"Opaque module '{op_name}' uses best-effort declared shape; weight round-trip is not claimed",
                    "fixes": [],
                })
            params_count = max(0, _int_param(params, "params_count_override", 0))
            tpl_vars["op_name"] = op_name

        outputs[out_port_id] = out_spec
        tpl_vars["out_shape"] = format_shape(out_spec["dims"])

    has_err = any(i["severity"] == "error" for i in issues)
    has_warn = any(i["severity"] == "warning" for i in issues)
    return {
        "node_id": node["id"],
        "status": "error" if has_err else ("warning" if has_warn else "valid"),
        "inputs": inputs,
        "outputs": outputs,
        "derived_params": derived_params,
        "locked_params": locked_params,
        "derivation": _format_template(desc["derivation_template"], {**tpl_vars, **derived_params}),
        "params_count": params_count,
        "flops_count": flops_count,
        "issues": issues,
    }
