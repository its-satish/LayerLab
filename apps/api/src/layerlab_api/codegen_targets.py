from __future__ import annotations

from typing import Any

import libcst as cst

from .engine.dim import dim_as_int, format_shape


def _tuple_pair(val: Any, default: tuple[int, int]) -> tuple[int, int]:
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        return (int(val[0]), int(val[1]))
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        iv = int(val)
        return (iv, iv)
    return default


def _concrete_input_tuple(dims: list[Any] | None) -> tuple[int, ...]:
    if not dims:
        return (3, 48, 48)
    out: list[int] = []
    for idx, d in enumerate(dims):
        if idx == 0:
            continue  # omit batch dim for keras.Input(shape=...)
        iv = dim_as_int(d)
        out.append(iv if (iv is not None and iv > 0) else 64)
    return tuple(out) or (64,)


_KERAS_HELPERS: dict[str, str] = {
    "LayerLabPosEmbedding": '''class LayerLabPosEmbedding(layers.Layer):
    def __init__(self, max_len: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.max_len = int(max_len)
        self.embed_dim = int(embed_dim)
        self.pos_emb = layers.Embedding(self.max_len, self.embed_dim)

    def call(self, x):
        t = keras.ops.shape(x)[1]
        pos = keras.ops.arange(t) % self.max_len
        return x + self.pos_emb(pos)[None, :, :]''',
    "LayerLabSinusoidalPosEnc": '''class LayerLabSinusoidalPosEnc(layers.Layer):
    def __init__(self, max_len: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.max_len = int(max_len)
        self.embed_dim = int(embed_dim)

    def call(self, x):
        t = keras.ops.shape(x)[1]
        d = self.embed_dim
        pos = keras.ops.cast(keras.ops.arange(t)[:, None], "float32")
        half = max(d // 2, 1)
        div = keras.ops.exp(keras.ops.cast(keras.ops.arange(half), "float32") * (-math.log(10000.0) / max(half, 1)))
        ang = pos * div[None, :]
        pe = keras.ops.concatenate([keras.ops.sin(ang), keras.ops.cos(ang)], axis=-1)[:, :d]
        if keras.ops.shape(pe)[-1] < d:
            pe = keras.ops.pad(pe, [[0, 0], [0, d - keras.ops.shape(pe)[-1]]])
        return x + keras.ops.cast(pe[None, :, :], x.dtype)''',
    "LayerLabCLSToken": '''class LayerLabCLSToken(layers.Layer):
    def __init__(self, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = int(embed_dim)

    def build(self, input_shape):
        self.cls_token = self.add_weight(shape=(1, 1, self.embed_dim), initializer="zeros", trainable=True, name="cls")

    def call(self, x):
        b = keras.ops.shape(x)[0]
        cls = keras.ops.broadcast_to(self.cls_token, (b, 1, self.embed_dim))
        return keras.ops.concatenate([cls, x], axis=1)''',
    "LayerLabRMSNorm": '''class LayerLabRMSNorm(layers.Layer):
    def __init__(self, eps: float = 1e-6, **kwargs):
        super().__init__(**kwargs)
        self.eps = float(eps)

    def build(self, input_shape):
        dim = int(input_shape[-1])
        self.weight = self.add_weight(shape=(dim,), initializer="ones", trainable=True, name="scale")

    def call(self, x):
        norm = keras.ops.rsqrt(keras.ops.mean(keras.ops.square(x), axis=-1, keepdims=True) + self.eps)
        return x * norm * self.weight''',
    "LayerLabAdaptivePool2D": '''class LayerLabAdaptivePool2D(layers.Layer):
    def __init__(self, output_size: tuple[int, int] = (1, 1), mode: str = "avg", **kwargs):
        super().__init__(**kwargs)
        self.output_size = tuple(output_size)
        self.mode = mode

    def call(self, x):
        th, tw = self.output_size
        if th == 1 and tw == 1:
            fn = keras.ops.max if self.mode == "max" else keras.ops.mean
            return fn(x, axis=(1, 2), keepdims=True)
        return keras.ops.image.resize(x, (th, tw), interpolation="bilinear")''',
    "LayerLabGroupNorm": '''class LayerLabGroupNorm(layers.Layer):
    def __init__(self, groups: int = 8, eps: float = 1e-5, **kwargs):
        super().__init__(**kwargs)
        self.norm = layers.GroupNormalization(groups=int(groups), axis=-1, epsilon=float(eps))

    def call(self, x):
        return self.norm(x)''',
    "LayerLabDropPath": '''class LayerLabDropPath(layers.Layer):
    def __init__(self, drop_prob: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.drop_prob = float(drop_prob)

    def call(self, x, training=False):
        if not training or self.drop_prob <= 0.0:
            return x
        return x''',
    "LayerLabSequencePoolHead": '''class LayerLabSequencePoolHead(layers.Layer):
    def __init__(self, num_classes: int, pooling: str = "cls", **kwargs):
        super().__init__(**kwargs)
        self.pooling = pooling
        self.proj = layers.Dense(int(num_classes))

    def call(self, x):
        pooled = x[:, 0, :] if self.pooling == "cls" else keras.ops.mean(x, axis=1)
        return self.proj(pooled)''',
    "LayerLabSpatialToSequence": '''class LayerLabSpatialToSequence(layers.Layer):
    def call(self, x):
        # Input is canonical NCHW: (B, C, H, W) -> (B, H*W, C)
        sh = keras.ops.shape(x)
        b, c = sh[0], sh[1]
        x_t = keras.ops.transpose(x, (0, 2, 3, 1))
        return keras.ops.reshape(x_t, (b, -1, c))''',
    "LayerLabOpaqueLayer": '''class LayerLabOpaqueLayer(layers.Layer):
    """Opaque Custom Module preserving declared target shape in Keras Functional graphs."""
    def __init__(self, op_name: str, target_shape: tuple[int, ...], **kwargs):
        super().__init__(**kwargs)
        self.op_name = op_name
        self.target_shape = tuple(target_shape)

    def call(self, x):
        if not self.target_shape or len(self.target_shape) <= 1:
            return x
        b = keras.ops.shape(x)[0]
        return keras.ops.zeros((b, *self.target_shape[1:]), dtype="float32")''',
    "LayerLabMelSpectrogram": '''class LayerLabMelSpectrogram(layers.Layer):
    def __init__(self, n_fft: int = 400, hop_length: int = 160, n_mels: int = 64, **kwargs):
        super().__init__(**kwargs)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)

    def call(self, x):
        sh = keras.ops.shape(x)
        b, c, l = sh[0], sh[1], sh[2]
        t_frames = (l - self.n_fft) // self.hop_length + 1
        return keras.ops.zeros((b, c, self.n_mels, t_frames), dtype="float32")''',
    "LayerLabLayerNorm2d": '''class LayerLabLayerNorm2d(layers.Layer):
    def __init__(self, eps: float = 1e-6, affine: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.norm = layers.LayerNormalization(axis=-1, epsilon=float(eps), center=bool(affine), scale=bool(affine))

    def call(self, x):
        return self.norm(x)''',
    "LayerLabLayerScale": '''class LayerLabLayerScale(layers.Layer):
    def __init__(self, init_value: float = 1e-6, **kwargs):
        super().__init__(**kwargs)
        self.init_value = float(init_value)

    def build(self, input_shape):
        dim = int(input_shape[-1])
        self.gamma = self.add_weight(shape=(dim,), initializer=keras.initializers.Constant(self.init_value), trainable=True, name="gamma")

    def call(self, x):
        return x * self.gamma''',
    "LayerLabSEBlock": '''class LayerLabSEBlock(layers.Layer):
    def __init__(self, channels: int, reduction: int = 16, **kwargs):
        super().__init__(**kwargs)
        hid = max(1, int(channels) // max(1, int(reduction)))
        self.fc1 = layers.Dense(hid, use_bias=False, activation="relu")
        self.fc2 = layers.Dense(int(channels), use_bias=False, activation="sigmoid")

    def call(self, x):
        w = keras.ops.mean(x, axis=(1, 2), keepdims=True)
        return x * self.fc2(self.fc1(w))''',
    "LayerLabChannelShuffle": '''class LayerLabChannelShuffle(layers.Layer):
    def __init__(self, groups: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.groups = max(1, int(groups))

    def call(self, x):
        sh = keras.ops.shape(x)
        b, h, w, c = sh[0], sh[1], sh[2], sh[3]
        g = self.groups
        z = keras.ops.reshape(x, (b, h, w, g, c // g))
        z = keras.ops.transpose(z, (0, 1, 2, 4, 3))
        return keras.ops.reshape(z, (b, h, w, c))''',
    "LayerLabSwiGLU": '''class LayerLabSwiGLU(layers.Layer):
    def __init__(self, in_features: int, hidden_dim: int = 512, **kwargs):
        super().__init__(**kwargs)
        self.w_gate = layers.Dense(int(hidden_dim), use_bias=False)
        self.w_up = layers.Dense(int(hidden_dim), use_bias=False)
        self.w_down = layers.Dense(int(in_features), use_bias=False)

    def call(self, x):
        return self.w_down(keras.ops.silu(self.w_gate(x)) * self.w_up(x))''',
    "LayerLabRoPE": '''class LayerLabRoPE(layers.Layer):
    def __init__(self, embed_dim: int, max_len: int = 2048, theta: float = 10000.0, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = int(embed_dim)
        self.max_len = int(max_len)
        self.theta = float(theta)

    def call(self, x):
        t = keras.ops.shape(x)[1]
        half = max(self.embed_dim // 2, 1)
        pos = keras.ops.cast(keras.ops.arange(t)[:, None], "float32")
        inv = 1.0 / (self.theta ** (keras.ops.cast(keras.ops.arange(half), "float32") * 2.0 / max(self.embed_dim, 2)))
        ang = pos * inv[None, :]
        cos = keras.ops.cast(keras.ops.cos(ang)[None, :, :], x.dtype)
        sin = keras.ops.cast(keras.ops.sin(ang)[None, :, :], x.dtype)
        xe, xo = x[..., 0::2], x[..., 1::2]
        re = xe * cos - xo * sin
        ro = xe * sin + xo * cos
        sh = keras.ops.shape(x)
        return keras.ops.reshape(keras.ops.stack([re, ro], axis=-1), sh)''',
    "LayerLabAdaptivePool1D": '''class LayerLabAdaptivePool1D(layers.Layer):
    def __init__(self, output_size: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.output_size = max(1, int(output_size))

    def call(self, x):
        sh = keras.ops.shape(x)
        b, c = sh[0], sh[2]
        x_2d = keras.ops.expand_dims(x, axis=2)
        resized = keras.ops.image.resize(x_2d, (self.output_size, 1), interpolation="bilinear")
        return keras.ops.reshape(resized, (b, self.output_size, c))''',
    "LayerLabAudioClassifierHead": '''class LayerLabAudioClassifierHead(layers.Layer):
    def __init__(self, num_classes: int, pool_axis: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.pool_axis = int(pool_axis)
        self.proj = layers.Dense(int(num_classes))

    def call(self, x):
        pooled = keras.ops.mean(x, axis=self.pool_axis) if len(x.shape) == 3 else x
        return self.proj(pooled)''',
}


def _keras_ensure_layout(
    var_name: str,
    cur_layout: str,
    want_layout: str,
    step_name: str,
    lines: list[str],
) -> tuple[str, str]:
    if cur_layout == want_layout or want_layout == "ANY" or cur_layout == "ANY":
        return var_name, want_layout if want_layout != "ANY" else cur_layout
    if cur_layout == "NCHW" and want_layout == "NHWC":
        out = f"{var_name}_nhwc"
        lines.append(f'    {out} = layers.Permute((2, 3, 1), name="{step_name}_to_nhwc")({var_name})')
        return out, "NHWC"
    if cur_layout == "NHWC" and want_layout == "NCHW":
        out = f"{var_name}_nchw"
        lines.append(f'    {out} = layers.Permute((3, 1, 2), name="{step_name}_to_nchw")({var_name})')
        return out, "NCHW"
    if cur_layout == "BCL" and want_layout == "BLC":
        out = f"{var_name}_blc"
        lines.append(f'    {out} = layers.Permute((2, 1), name="{step_name}_to_blc")({var_name})')
        return out, "BLC"
    if cur_layout == "BLC" and want_layout == "BCL":
        out = f"{var_name}_bcl"
        lines.append(f'    {out} = layers.Permute((2, 1), name="{step_name}_to_bcl")({var_name})')
        return out, "BCL"
    return var_name, cur_layout


_SPATIAL_NHWC_OPS = {
    "conv2d",
    "depthwise_conv2d",
    "separable_conv2d",
    "conv_transpose2d",
    "max_pool2d",
    "avg_pool2d",
    "adaptive_avg_pool2d",
    "adaptive_max_pool2d",
    "global_avg_pool2d",
    "global_max_pool2d",
    "batch_norm2d",
    "group_norm",
    "instance_norm2d",
    "layer_norm2d",
    "se_block",
    "channel_shuffle",
    "upsample_2d",
    "zero_pad2d",
    "reflection_pad2d",
    "replication_pad2d",
    "dropout2d",
    "patch_embed",
    "head_detection_box",
    "head_segmentation_mask",
}

_SEQ_1D_OPS = {
    "conv1d",
    "conv_transpose1d",
    "max_pool1d",
    "avg_pool1d",
    "global_avg_pool1d",
    "global_max_pool1d",
    "adaptive_avg_pool1d",
    "batch_norm1d",
    "instance_norm1d",
}

_CANONICAL_AXIS_OPS = {"flatten", "reshape", "transpose", "squeeze", "unsqueeze", "view_sequence", "mel_spectrogram"}


def emit_keras_module(
    ir: dict[str, Any],
    task_card: dict[str, Any] | None = None,
    class_name: str = "LayerLabModel",
    project_name: str = "LayerLab Architecture",
) -> dict[str, Any]:
    """Emit deterministic Keras 3 Functional API code with explicit NHWC/NCHW transposes (FR-M06-03 / FR-M06-11)."""
    helpers_needed: set[str] = set()
    need_math = False
    body_lines: list[str] = []
    var_layout: dict[str, str] = {}
    node_line_spans: dict[str, dict[str, Any]] = {}

    input_vars: list[str] = []
    for entry in ir["nodes"]:
        cid = entry["catalog_id"]
        nid = entry["id"]
        attr = entry["attr_name"]
        out_var = entry["var_name"]
        p = entry["resolved_params"]
        spec = entry["primary_output"]
        ir_layout = spec["layout"] if spec else "ANY"
        shape_str = format_shape(spec["dims"]) if spec else "?"
        note_comment = f"  # Note: {entry['notes'].splitlines()[0]}" if entry["notes"].strip() else ""

        if entry["rule_kind"] == "input_source":
            in_dims = _concrete_input_tuple(spec["dims"] if spec else None)
            in_dtype = spec.get("dtype", "float32") if spec else "float32"
            dtype_arg = ', dtype="int64"' if in_dtype == "int64" else ""
            body_lines.append(
                f'    {out_var} = keras.Input(shape={in_dims!r}, name="{attr}"{dtype_arg})  # [{nid}] {ir_layout} ({shape_str}){note_comment}'
            )
            input_vars.append(out_var)
            var_layout[out_var] = ir_layout
            continue

        bindings = entry["in_bindings"]
        src_vars: list[str] = []
        src_layouts: list[str] = []
        for b in bindings:
            sv = b["source_var"]
            src_vars.append(sv)
            src_layouts.append(var_layout.get(sv, (b.get("spec") or {}).get("layout", "ANY")))
        if not src_vars:
            fallback_v = ir["inputs"][0]["arg_name"] if ir["inputs"] else "x"
            src_vars = [fallback_v]
            src_layouts = [var_layout.get(fallback_v, "NCHW")]

        if cid in _SPATIAL_NHWC_OPS:
            x_v, _ = _keras_ensure_layout(src_vars[0], src_layouts[0], "NHWC", attr, body_lines)
            out_layout = "BD" if (cid in ("global_avg_pool2d", "global_max_pool2d") and bool(p.get("flatten_out", True))) else ("BTD" if cid == "patch_embed" else "NHWC")
        elif cid in _SEQ_1D_OPS:
            want = "BLC" if src_layouts[0] in ("BCL", "BLC") else src_layouts[0]
            x_v, cur_l = _keras_ensure_layout(src_vars[0], src_layouts[0], want, attr, body_lines)
            out_layout = "BD" if (cid in ("global_avg_pool1d", "global_max_pool1d") and bool(p.get("flatten_out", True))) else cur_l
        elif cid == "layer_scale":
            want = "NHWC" if src_layouts[0] == "NCHW" else ("BLC" if src_layouts[0] == "BCL" else src_layouts[0])
            x_v, out_layout = _keras_ensure_layout(src_vars[0], src_layouts[0], want, attr, body_lines)
        elif cid == "head_audio_classification":
            want = "BCL" if src_layouts[0] in ("BCL", "BLC") else src_layouts[0]
            x_v, _ = _keras_ensure_layout(src_vars[0], src_layouts[0], want, attr, body_lines)
            out_layout = "BD"
        elif cid in _CANONICAL_AXIS_OPS:
            want = "NCHW" if src_layouts[0] == "NHWC" else ("BCL" if src_layouts[0] == "BLC" else src_layouts[0])
            x_v, _ = _keras_ensure_layout(src_vars[0], src_layouts[0], want, attr, body_lines)
            out_layout = ir_layout
        elif len(src_vars) >= 2:
            target_l = "NHWC" if "NHWC" in src_layouts else src_layouts[0]
            conv_vars: list[str] = []
            for idx_b, (sv, sl) in enumerate(zip(src_vars, src_layouts, strict=True)):
                cv, _ = _keras_ensure_layout(sv, sl, target_l, f"{attr}_b{idx_b}", body_lines)
                conv_vars.append(cv)
            src_vars = conv_vars
            x_v = src_vars[0]
            out_layout = target_l
        else:
            x_v = src_vars[0]
            out_layout = src_layouts[0]

        if cid == "custom_module":
            op_name = str(p.get("op_name", "OpaqueOp"))
            body_lines.append(f"    # Custom / Opaque Module: {op_name} (best-effort declared shape)")

        # Build Keras functional call expression
        expr = None
        if cid == "conv2d":
            k = _tuple_pair(p.get("kernel_size"), (3, 3))
            s = _tuple_pair(p.get("stride"), (1, 1))
            pad = _tuple_pair(p.get("padding"), (1, 1))
            dil = _tuple_pair(p.get("dilation"), (1, 1))
            grp = int(p.get("groups", 1))
            oc = int(p.get("out_channels", 64))
            bias = bool(p.get("bias", True))
            if pad != (0, 0):
                body_lines.append(f'    {x_v}_pad = layers.ZeroPadding2D(padding={pad!r}, name="{attr}_pad")({x_v})')
                x_v = f"{x_v}_pad"
            expr = (
                f'layers.Conv2D({oc}, kernel_size={k!r}, strides={s!r}, padding="valid", '
                f'dilation_rate={dil!r}, groups={grp}, use_bias={bias}, name="{attr}")({x_v})'
            )
        elif cid == "depthwise_conv2d":
            k = _tuple_pair(p.get("kernel_size"), (3, 3))
            s = _tuple_pair(p.get("stride"), (1, 1))
            pad = _tuple_pair(p.get("padding"), (1, 1))
            mult = int(p.get("depth_multiplier", 1))
            bias = bool(p.get("bias", False))
            if pad != (0, 0):
                body_lines.append(f'    {x_v}_pad = layers.ZeroPadding2D(padding={pad!r}, name="{attr}_pad")({x_v})')
                x_v = f"{x_v}_pad"
            expr = f'layers.DepthwiseConv2D(kernel_size={k!r}, strides={s!r}, depth_multiplier={mult}, padding="valid", use_bias={bias}, name="{attr}")({x_v})'
        elif cid == "separable_conv2d":
            k = _tuple_pair(p.get("kernel_size"), (3, 3))
            s = _tuple_pair(p.get("stride"), (1, 1))
            pad = _tuple_pair(p.get("padding"), (1, 1))
            oc = int(p.get("out_channels", 128))
            bias = bool(p.get("bias", True))
            if pad != (0, 0):
                body_lines.append(f'    {x_v}_pad = layers.ZeroPadding2D(padding={pad!r}, name="{attr}_pad")({x_v})')
                x_v = f"{x_v}_pad"
            expr = f'layers.SeparableConv2D({oc}, kernel_size={k!r}, strides={s!r}, padding="valid", use_bias={bias}, name="{attr}")({x_v})'
        elif cid == "conv_transpose2d":
            k = _tuple_pair(p.get("kernel_size"), (2, 2))
            s = _tuple_pair(p.get("stride"), (2, 2))
            oc = int(p.get("out_channels", 32))
            bias = bool(p.get("bias", True))
            pad_mode = "same" if _tuple_pair(p.get("padding"), (0, 0)) != (0, 0) else "valid"
            expr = f'layers.Conv2DTranspose({oc}, kernel_size={k!r}, strides={s!r}, padding={pad_mode!r}, use_bias={bias}, name="{attr}")({x_v})'
        elif cid == "conv1d":
            k = int(p.get("kernel_size", 3))
            s = int(p.get("stride", 1))
            pad = int(p.get("padding", 1))
            oc = int(p.get("out_channels", 128))
            bias = bool(p.get("bias", True))
            if pad > 0:
                body_lines.append(f'    {x_v}_pad = layers.ZeroPadding1D(padding={pad}, name="{attr}_pad")({x_v})')
                x_v = f"{x_v}_pad"
            expr = f'layers.Conv1D({oc}, kernel_size={k}, strides={s}, padding="valid", use_bias={bias}, name="{attr}")({x_v})'
        elif cid == "conv_transpose1d":
            k = int(p.get("kernel_size", 4))
            s = int(p.get("stride", 2))
            oc = int(p.get("out_channels", 64))
            bias = bool(p.get("bias", True))
            pad_mode = "same" if int(p.get("padding", 1)) > 0 else "valid"
            expr = f'layers.Conv1DTranspose({oc}, kernel_size={k}, strides={s}, padding={pad_mode!r}, use_bias={bias}, name="{attr}")({x_v})'
        elif cid == "max_pool2d":
            k = _tuple_pair(p.get("kernel_size"), (2, 2))
            s = _tuple_pair(p.get("stride"), (2, 2))
            pad = _tuple_pair(p.get("padding"), (0, 0))
            if pad != (0, 0):
                body_lines.append(f'    {x_v}_pad = layers.ZeroPadding2D(padding={pad!r}, name="{attr}_pad")({x_v})')
                x_v = f"{x_v}_pad"
            expr = f'layers.MaxPooling2D(pool_size={k!r}, strides={s!r}, padding="valid", name="{attr}")({x_v})'
        elif cid == "avg_pool2d":
            k = _tuple_pair(p.get("kernel_size"), (2, 2))
            s = _tuple_pair(p.get("stride"), (2, 2))
            pad = _tuple_pair(p.get("padding"), (0, 0))
            if pad != (0, 0):
                body_lines.append(f'    {x_v}_pad = layers.ZeroPadding2D(padding={pad!r}, name="{attr}_pad")({x_v})')
                x_v = f"{x_v}_pad"
            expr = f'layers.AveragePooling2D(pool_size={k!r}, strides={s!r}, padding="valid", name="{attr}")({x_v})'
        elif cid in ("adaptive_avg_pool2d", "adaptive_max_pool2d"):
            helpers_needed.add("LayerLabAdaptivePool2D")
            osz = _tuple_pair(p.get("output_size"), (1, 1))
            mode = "max" if "max" in cid else "avg"
            expr = f'LayerLabAdaptivePool2D(output_size={osz!r}, mode={mode!r}, name="{attr}")({x_v})'
        elif cid == "global_avg_pool2d":
            keep = not bool(p.get("flatten_out", True))
            expr = f'layers.GlobalAveragePooling2D(keepdims={keep}, name="{attr}")({x_v})'
        elif cid == "global_max_pool2d":
            keep = not bool(p.get("flatten_out", True))
            expr = f'layers.GlobalMaxPooling2D(keepdims={keep}, name="{attr}")({x_v})'
        elif cid == "global_avg_pool1d":
            keep = not bool(p.get("flatten_out", True))
            expr = f'layers.GlobalAveragePooling1D(keepdims={keep}, name="{attr}")({x_v})'
        elif cid == "global_max_pool1d":
            keep = not bool(p.get("flatten_out", True))
            expr = f'layers.GlobalMaxPooling1D(keepdims={keep}, name="{attr}")({x_v})'
        elif cid == "adaptive_avg_pool1d":
            helpers_needed.add("LayerLabAdaptivePool1D")
            expr = f'LayerLabAdaptivePool1D(output_size={int(p.get("output_size", 16))}, name="{attr}")({x_v})'
        elif cid == "mel_spectrogram":
            helpers_needed.add("LayerLabMelSpectrogram")
            expr = f'LayerLabMelSpectrogram(n_fft={int(p.get("n_fft", 400))}, hop_length={int(p.get("hop_length", 160))}, n_mels={int(p.get("n_mels", 64))}, name="{attr}")({x_v})'
        elif cid == "max_pool1d":
            k = int(p.get("kernel_size", 2))
            s = int(p.get("stride", 2))
            expr = f'layers.MaxPooling1D(pool_size={k}, strides={s}, padding="valid", name="{attr}")({x_v})'
        elif cid == "avg_pool1d":
            k = int(p.get("kernel_size", 2))
            s = int(p.get("stride", 2))
            expr = f'layers.AveragePooling1D(pool_size={k}, strides={s}, padding="valid", name="{attr}")({x_v})'
        elif cid in ("batch_norm2d", "batch_norm1d"):
            eps = float(p.get("eps", 1e-5))
            mom = 1.0 - float(p.get("momentum", 0.1))
            expr = f'layers.BatchNormalization(axis=-1, momentum={mom}, epsilon={eps}, name="{attr}")({x_v})'
        elif cid == "layer_norm":
            eps = float(p.get("eps", 1e-5))
            expr = f'layers.LayerNormalization(axis=-1, epsilon={eps}, name="{attr}")({x_v})'
        elif cid == "rms_norm":
            helpers_needed.add("LayerLabRMSNorm")
            expr = f'LayerLabRMSNorm(eps={float(p.get("eps", 1e-6))}, name="{attr}")({x_v})'
        elif cid == "group_norm":
            helpers_needed.add("LayerLabGroupNorm")
            expr = f'LayerLabGroupNorm(groups={int(p.get("num_groups", 8))}, eps={float(p.get("eps", 1e-5))}, name="{attr}")({x_v})'
        elif cid in ("instance_norm2d", "instance_norm1d"):
            helpers_needed.add("LayerLabGroupNorm")
            expr = f'LayerLabGroupNorm(groups=1, eps=1e-5, name="{attr}")({x_v})'
        elif cid == "layer_norm2d":
            helpers_needed.add("LayerLabLayerNorm2d")
            expr = f'LayerLabLayerNorm2d(eps={float(p.get("eps", 1e-6))}, affine={bool(p.get("affine", True))}, name="{attr}")({x_v})'
        elif cid == "layer_scale":
            helpers_needed.add("LayerLabLayerScale")
            expr = f'LayerLabLayerScale(init_value={float(p.get("init_value", 1e-6))}, name="{attr}")({x_v})'
        elif cid == "relu":
            expr = f'layers.ReLU(name="{attr}")({x_v})'
        elif cid == "relu6":
            expr = f'layers.ReLU(max_value=6.0, name="{attr}")({x_v})'
        elif cid == "hardswish":
            expr = f'layers.Activation("hard_silu", name="{attr}")({x_v})'
        elif cid == "hardsigmoid":
            expr = f'layers.Activation("hard_sigmoid", name="{attr}")({x_v})'
        elif cid == "selu":
            expr = f'layers.Activation("selu", name="{attr}")({x_v})'
        elif cid == "prelu":
            expr = f'layers.PReLU(name="{attr}")({x_v})'
        elif cid == "softplus":
            expr = f'layers.Activation("softplus", name="{attr}")({x_v})'
        elif cid == "gelu":
            expr = f'layers.Activation("gelu", name="{attr}")({x_v})'
        elif cid == "silu":
            expr = f'layers.Activation("swish", name="{attr}")({x_v})'
        elif cid == "leaky_relu":
            expr = f'layers.LeakyReLU(negative_slope={float(p.get("negative_slope", 0.01))}, name="{attr}")({x_v})'
        elif cid == "elu":
            expr = f'layers.ELU(alpha={float(p.get("alpha", 1.0))}, name="{attr}")({x_v})'
        elif cid == "tanh":
            expr = f'layers.Activation("tanh", name="{attr}")({x_v})'
        elif cid == "sigmoid":
            expr = f'layers.Activation("sigmoid", name="{attr}")({x_v})'
        elif cid == "mish":
            expr = f'layers.Activation("mish", name="{attr}")({x_v})'
        elif cid in ("softmax", "log_softmax"):
            dim = int(p.get("dim", -1))
            if out_layout == "NHWC" and dim == 1:
                x_v, out_layout = _keras_ensure_layout(x_v, out_layout, "NCHW", attr, body_lines)
            base_s = f'layers.Softmax(axis={dim}, name="{attr}")({x_v})'
            expr = f"keras.ops.log(keras.ops.clip({base_s}, 1e-9, 1.0))" if cid == "log_softmax" else base_s
        elif cid in ("linear", "head_image_classification", "head_tabular_classification", "head_tabular_regression"):
            out_f = int(p.get("out_features", p.get("num_classes", 256)))
            bias = bool(p.get("bias", True))
            expr = f'layers.Dense({out_f}, use_bias={bias}, name="{attr}")({x_v})'
        elif cid == "head_text_classification":
            helpers_needed.add("LayerLabSequencePoolHead")
            expr = f'LayerLabSequencePoolHead({int(p.get("num_classes", 4))}, pooling={str(p.get("pooling", "cls"))!r}, name="{attr}")({x_v})'
        elif cid == "head_audio_classification":
            helpers_needed.add("LayerLabAudioClassifierHead")
            pool_ax = 2 if src_layouts[0] in ("BCL", "BLC") else 1
            expr = f'LayerLabAudioClassifierHead({int(p.get("num_classes", 10))}, pool_axis={pool_ax}, name="{attr}")({x_v})'
        elif cid == "se_block":
            helpers_needed.add("LayerLabSEBlock")
            expr = f'LayerLabSEBlock(channels={int(p.get("channels", 64))}, reduction={int(p.get("reduction", 16))}, name="{attr}")({x_v})'
        elif cid == "rope":
            helpers_needed.add("LayerLabRoPE")
            expr = f'LayerLabRoPE(embed_dim={int(p.get("embed_dim", 256))}, max_len={int(p.get("max_len", 2048))}, theta={float(p.get("theta", 10000.0))}, name="{attr}")({x_v})'
        elif cid == "swiglu":
            helpers_needed.add("LayerLabSwiGLU")
            expr = f'LayerLabSwiGLU(in_features={int(p.get("in_features", 256))}, hidden_dim={int(p.get("hidden_dim", 512))}, name="{attr}")({x_v})'
        elif cid == "head_detection_box":
            out_ch = int(p.get("num_anchors", 9)) * (4 + int(p.get("num_classes", 20)))
            expr = f'layers.Conv2D({out_ch}, kernel_size=1, padding="valid", name="{attr}")({x_v})'
        elif cid == "head_segmentation_mask":
            expr = f'layers.Conv2D({int(p.get("num_classes", 21))}, kernel_size=1, padding="valid", name="{attr}")({x_v})'
        elif cid in ("multihead_attention", "self_attention", "cross_attention", "flash_attention"):
            q_v = src_vars[0]
            kv_v = src_vars[1] if len(src_vars) > 1 else q_v
            nh = max(int(p.get("num_heads", 8)), 1)
            ed = max(int(p.get("embed_dim", 256)), nh)
            kd = max(ed // nh, 1)
            causal = bool(p.get("causal", False))
            expr = f'layers.MultiHeadAttention(num_heads={nh}, key_dim={kd}, dropout={float(p.get("dropout", 0.1))}, use_bias={bool(p.get("bias", True))}, name="{attr}")(query={q_v}, value={kv_v}, key={kv_v}, use_causal_mask={causal})'
        elif cid in ("lstm", "gru", "rnn"):
            hs = int(p.get("hidden_size", 256))
            nl = max(int(p.get("num_layers", 1)), 1)
            bidir = bool(p.get("bidirectional", False))
            cls_name = "LSTM" if cid == "lstm" else ("GRU" if cid == "gru" else "SimpleRNN")
            cur_v = x_v
            for st in range(nl):
                inner = f'layers.{cls_name}({hs}, return_sequences=True, dropout={float(p.get("dropout", 0.0))}, name="{attr}_l{st}")'
                wrapped = f'layers.Bidirectional({inner}, name="{attr}_bi{st}")' if bidir else inner
                nxt = out_var if st == nl - 1 else f"{out_var}_l{st}"
                body_lines.append(f"    {nxt} = {wrapped}({cur_v}){note_comment if st == nl - 1 else ''}")
                cur_v = nxt
            var_layout[out_var] = out_layout
            continue
        elif cid == "embedding":
            expr = f'layers.Embedding(input_dim={int(p.get("num_embeddings", 30522))}, output_dim={int(p.get("embedding_dim", 256))}, name="{attr}")({x_v})'
        elif cid == "pos_encoding_learned":
            helpers_needed.add("LayerLabPosEmbedding")
            expr = f'LayerLabPosEmbedding(max_len={int(p.get("max_len", 512))}, embed_dim={int(p.get("embed_dim", 256))}, name="{attr}")({x_v})'
        elif cid == "pos_encoding_sinusoidal":
            need_math = True
            helpers_needed.add("LayerLabSinusoidalPosEnc")
            expr = f'LayerLabSinusoidalPosEnc(max_len={int(p.get("max_len", 1024))}, embed_dim={int(p.get("embed_dim", 256))}, name="{attr}")({x_v})'
        elif cid == "patch_embed":
            ed = int(p.get("embed_dim", 256))
            ps = int(p.get("patch_size", 16))
            body_lines.append(f'    {out_var}_conv = layers.Conv2D({ed}, kernel_size={ps}, strides={ps}, padding="valid", name="{attr}_proj")({x_v})')
            expr = f'layers.Reshape((-1, {ed}), name="{attr}_flat")({out_var}_conv)'
        elif cid == "cls_token_prepend":
            helpers_needed.add("LayerLabCLSToken")
            expr = f'LayerLabCLSToken(embed_dim={int(p.get("embed_dim", 256))}, name="{attr}")({x_v})'
        elif cid == "flatten":
            expr = f'layers.Flatten(name="{attr}")({x_v})'
        elif cid == "reshape":
            ts = tuple(int(v) for v in p.get("target_shape", [-1, 256]))
            inner_ts = ts[1:] if len(ts) >= 2 and ts[0] == -1 else ts
            expr = f'layers.Reshape({inner_ts!r}, name="{attr}")({x_v})'
        elif cid == "transpose":
            d0 = int(p.get("dim0", 1))
            d1 = int(p.get("dim1", 2))
            ndim = len(spec["dims"]) if spec and spec.get("dims") else 3
            perm = list(range(1, ndim))
            if 1 <= d0 < ndim and 1 <= d1 < ndim:
                perm[d0 - 1], perm[d1 - 1] = perm[d1 - 1], perm[d0 - 1]
            expr = f'layers.Permute({tuple(perm)!r}, name="{attr}")({x_v})'
        elif cid == "upsample_2d":
            sf = int(float(p.get("scale_factor", 2)))
            mode = "bilinear" if str(p.get("mode", "bilinear")) in ("bilinear", "bicubic") else "nearest"
            expr = f'layers.UpSampling2D(size=({sf}, {sf}), interpolation={mode!r}, name="{attr}")({x_v})'
        elif cid == "zero_pad2d":
            pad = int(p.get("padding", 1))
            expr = f'layers.ZeroPadding2D(padding={pad}, name="{attr}")({x_v})'
        elif cid == "reflection_pad2d":
            pad = int(p.get("padding", 1))
            expr = f"keras.ops.pad({x_v}, ((0, 0), ({pad}, {pad}), ({pad}, {pad}), (0, 0)), mode='reflect')"
        elif cid == "replication_pad2d":
            pad = int(p.get("padding", 1))
            expr = f"keras.ops.pad({x_v}, ((0, 0), ({pad}, {pad}), ({pad}, {pad}), (0, 0)), mode='symmetric')"
        elif cid == "channel_shuffle":
            helpers_needed.add("LayerLabChannelShuffle")
            expr = f'LayerLabChannelShuffle(groups={int(p.get("groups", 2))}, name="{attr}")({x_v})'
        elif cid == "view_sequence":
            helpers_needed.add("LayerLabSpatialToSequence")
            expr = f'LayerLabSpatialToSequence(name="{attr}")({x_v})'
        elif cid == "squeeze":
            dim = int(p.get("dim", -1))
            expr = f"keras.ops.squeeze({x_v}, axis={dim})"
        elif cid == "unsqueeze":
            dim = int(p.get("dim", 1))
            expr = f"keras.ops.expand_dims({x_v}, axis={dim})"
        elif cid == "pixel_shuffle":
            uf = int(p.get("upscale_factor", 2))
            x_nhwc, out_layout = _keras_ensure_layout(x_v, out_layout, "NHWC", attr, body_lines)
            expr = f"keras.ops.depth_to_space({x_nhwc}, {uf})"
        elif cid in ("add", "residual_add", "vae_reparameterize"):
            a_v = src_vars[0]
            b_v = src_vars[1] if len(src_vars) > 1 else src_vars[0]
            expr = a_v if cid == "vae_reparameterize" and len(src_vars) <= 1 else f'layers.Add(name="{attr}")([{a_v}, {b_v}])'
        elif cid == "subtract":
            a_v = src_vars[0]
            b_v = src_vars[1] if len(src_vars) > 1 else src_vars[0]
            expr = f'layers.Subtract(name="{attr}")([{a_v}, {b_v}])'
        elif cid == "mean_merge":
            a_v = src_vars[0]
            b_v = src_vars[1] if len(src_vars) > 1 else src_vars[0]
            expr = f'layers.Average(name="{attr}")([{a_v}, {b_v}])'
        elif cid == "identity_skip":
            expr = f'layers.Identity(name="{attr}")({x_v})'
        elif cid == "multiply":
            a_v = src_vars[0]
            b_v = src_vars[1] if len(src_vars) > 1 else src_vars[0]
            expr = f'layers.Multiply(name="{attr}")([{a_v}, {b_v}])'
        elif cid == "gated_fusion":
            a_v = src_vars[0]
            b_v = src_vars[1] if len(src_vars) > 1 else src_vars[0]
            expr = f'layers.Multiply(name="{attr}")([{a_v}, layers.Activation("sigmoid", name="{attr}_gate")({b_v})])'
        elif cid == "concat":
            ax = int(p.get("dim", 1))
            if out_layout == "NHWC" and ax == 1:
                ax = -1
            args_list = ", ".join(src_vars)
            expr = f'layers.Concatenate(axis={ax}, name="{attr}")([{args_list}])'
        elif cid in ("dropout", "alpha_dropout"):
            expr = f'layers.Dropout(rate={float(p.get("p", 0.1))}, name="{attr}")({x_v})'
        elif cid == "dropout2d":
            expr = f'layers.SpatialDropout2D(rate={float(p.get("p", 0.1))}, name="{attr}")({x_v})'
        elif cid == "drop_path":
            helpers_needed.add("LayerLabDropPath")
            expr = f'LayerLabDropPath(drop_prob={float(p.get("drop_prob", 0.1))}, name="{attr}")({x_v})'
        elif cid == "gaussian_noise":
            expr = f'layers.GaussianNoise(stddev={float(p.get("std", 0.05))}, name="{attr}")({x_v})'
        elif cid == "custom_module":
            helpers_needed.add("LayerLabOpaqueLayer")
            op_name = str(p.get("op_name", "OpaqueOp"))
            osz = tuple(int(v) for v in (p.get("output_shape") or []) if int(v) > 0)
            expr = f'LayerLabOpaqueLayer(op_name={op_name!r}, target_shape={osz!r}, name="{attr}")({x_v})'
        else:
            expr = f'layers.Identity(name="{attr}")({x_v})'

        body_lines.append(f"    {out_var} = {expr}  # [{nid}] ({shape_str}){note_comment}")
        var_layout[out_var] = out_layout

    # Convert final outputs back to canonical IR layout (NCHW / BCL) for cross-target parity (FR-M06-11 / T9)
    final_out_vars: list[str] = []
    for idx_o, o in enumerate(ir["outputs"]):
        ov = o["var_name"]
        want_l = (o.get("spec") or {}).get("layout", "ANY")
        cur_l = var_layout.get(ov, want_l)
        conv_v, _ = _keras_ensure_layout(ov, cur_l, want_l, f"{o.get('node_id', idx_o)}_out", body_lines)
        final_out_vars.append(conv_v)

    in_arg = input_vars[0] if len(input_vars) == 1 else f"[{', '.join(input_vars)}]" if input_vars else "x"
    out_arg = final_out_vars[0] if len(final_out_vars) == 1 else f"[{', '.join(final_out_vars)}]" if final_out_vars else "x"

    parts: list[str] = ["from __future__ import annotations", ""]
    if need_math:
        parts.append("import math")
    parts.extend(["import keras", "from keras import layers", ""])
    for h_name in sorted(helpers_needed):
        parts.append(_KERAS_HELPERS[h_name])
        parts.append("")

    task_summary = f"Task: {task_card['task']} ({task_card['modality']})" if task_card else "Task: custom architecture"
    parts.extend([
        f"def build_layerlab_model(name: str = {class_name!r}) -> keras.Model:",
        f'    """{project_name} ({class_name}) — Keras Functional API.',
        "",
        f"    {task_summary}",
        f"    Estimated Params: {ir['total_params']:,} | Explicit NCHW<->NHWC layout transitions.",
        '    """',
    ])
    if body_lines:
        parts.extend(body_lines)
    else:
        parts.append("    x = keras.Input(shape=(3, 48, 48))")
        in_arg = "x"
        out_arg = "x"
    parts.append(f"    return keras.Model(inputs={in_arg}, outputs={out_arg}, name=name)")

    formatted_code = cst.parse_module("\n".join(parts) + "\n").code
    lines = formatted_code.splitlines()
    for entry in ir["nodes"]:
        tok = f"{entry['var_name']} ="
        ln = next((idx + 1 for idx, line in enumerate(lines) if tok in line), None)
        node_line_spans[entry["id"]] = {
            "attr_name": entry["attr_name"],
            "init_line": ln,
            "forward_line": ln,
            "pytorch_class": f"keras.{entry['catalog_id']}",
            "status": entry["status"],
        }

    return {
        "target": "keras",
        "class_name": class_name,
        "ir": ir,
        "code": formatted_code,
        "node_line_spans": node_line_spans,
        "lora_enabled": False,
        "lora_adapted_nodes": [],
    }


def _flax_ensure_layout(
    var_name: str,
    cur_layout: str,
    want_layout: str,
    step_id: str,
    lines: list[str],
) -> tuple[str, str]:
    if cur_layout == want_layout or want_layout == "ANY" or cur_layout == "ANY":
        return var_name, want_layout if want_layout != "ANY" else cur_layout
    if cur_layout == "NCHW" and want_layout == "NHWC":
        out = f"{var_name}_nhwc"
        lines.append(f"        {out} = jnp.transpose({var_name}, (0, 2, 3, 1))  # [{step_id}] NCHW -> NHWC")
        return out, "NHWC"
    if cur_layout == "NHWC" and want_layout == "NCHW":
        out = f"{var_name}_nchw"
        lines.append(f"        {out} = jnp.transpose({var_name}, (0, 3, 1, 2))  # [{step_id}] NHWC -> NCHW")
        return out, "NCHW"
    if cur_layout == "BCL" and want_layout == "BLC":
        out = f"{var_name}_blc"
        lines.append(f"        {out} = jnp.transpose({var_name}, (0, 2, 1))  # [{step_id}] BCL -> BLC")
        return out, "BLC"
    if cur_layout == "BLC" and want_layout == "BCL":
        out = f"{var_name}_bcl"
        lines.append(f"        {out} = jnp.transpose({var_name}, (0, 2, 1))  # [{step_id}] BLC -> BCL")
        return out, "BCL"
    return var_name, cur_layout


def emit_flax_module(
    ir: dict[str, Any],
    task_card: dict[str, Any] | None = None,
    class_name: str = "LayerLabModel",
    project_name: str = "LayerLab Architecture",
) -> dict[str, Any]:
    """Emit deterministic Flax Linen module with explicit NHWC transposes (FR-M06-04 / FR-M06-11)."""
    fwd_lines: list[str] = []
    var_layout: dict[str, str] = {}
    need_math = False

    for entry in ir["nodes"]:
        cid = entry["catalog_id"]
        nid = entry["id"]
        attr = entry["attr_name"]
        out_var = entry["var_name"]
        p = entry["resolved_params"]
        spec = entry["primary_output"]
        ir_layout = spec["layout"] if spec else "ANY"
        shape_str = format_shape(spec["dims"]) if spec else "?"
        note_comment = f"  # Note: {entry['notes'].splitlines()[0]}" if entry["notes"].strip() else ""

        if entry["rule_kind"] == "input_source":
            var_layout[out_var] = ir_layout
            fwd_lines.append(f"        # Input {out_var}: {ir_layout} ({shape_str}){note_comment}")
            continue

        bindings = entry["in_bindings"]
        src_vars: list[str] = [b["source_var"] for b in bindings] or ([ir["inputs"][0]["arg_name"]] if ir["inputs"] else ["x"])
        src_layouts: list[str] = [
            var_layout.get(b["source_var"], (b.get("spec") or {}).get("layout", "ANY")) for b in bindings
        ] or [var_layout.get(src_vars[0], "NCHW")]

        if cid in _SPATIAL_NHWC_OPS:
            x_v, _ = _flax_ensure_layout(src_vars[0], src_layouts[0], "NHWC", nid, fwd_lines)
            out_layout = "BD" if (cid in ("global_avg_pool2d", "global_max_pool2d") and bool(p.get("flatten_out", True))) else ("BTD" if cid == "patch_embed" else "NHWC")
        elif cid in _SEQ_1D_OPS:
            want = "BLC" if src_layouts[0] in ("BCL", "BLC") else src_layouts[0]
            x_v, cur_l = _flax_ensure_layout(src_vars[0], src_layouts[0], want, nid, fwd_lines)
            out_layout = "BD" if (cid in ("global_avg_pool1d", "global_max_pool1d") and bool(p.get("flatten_out", True))) else cur_l
        elif cid == "layer_scale":
            want = "NHWC" if src_layouts[0] == "NCHW" else ("BLC" if src_layouts[0] == "BCL" else src_layouts[0])
            x_v, out_layout = _flax_ensure_layout(src_vars[0], src_layouts[0], want, nid, fwd_lines)
        elif cid == "head_audio_classification":
            want = "BCL" if src_layouts[0] in ("BCL", "BLC") else src_layouts[0]
            x_v, _ = _flax_ensure_layout(src_vars[0], src_layouts[0], want, nid, fwd_lines)
            out_layout = "BD"
        elif cid in _CANONICAL_AXIS_OPS:
            want = "NCHW" if src_layouts[0] == "NHWC" else ("BCL" if src_layouts[0] == "BLC" else src_layouts[0])
            x_v, _ = _flax_ensure_layout(src_vars[0], src_layouts[0], want, nid, fwd_lines)
            out_layout = ir_layout
        elif len(src_vars) >= 2:
            target_l = "NHWC" if "NHWC" in src_layouts else src_layouts[0]
            conv_vars: list[str] = []
            for idx_b, (sv, sl) in enumerate(zip(src_vars, src_layouts, strict=True)):
                cv, _ = _flax_ensure_layout(sv, sl, target_l, f"{nid}_{idx_b}", fwd_lines)
                conv_vars.append(cv)
            src_vars = conv_vars
            x_v = src_vars[0]
            out_layout = target_l
        else:
            x_v = src_vars[0]
            out_layout = src_layouts[0]

        if cid == "custom_module":
            fwd_lines.append(f"        # Custom / Opaque Module: {p.get('op_name', 'OpaqueOp')} (best-effort declared shape)")

        expr: str
        if cid == "conv2d":
            k = _tuple_pair(p.get("kernel_size"), (3, 3))
            s = _tuple_pair(p.get("stride"), (1, 1))
            pad = _tuple_pair(p.get("padding"), (1, 1))
            dil = _tuple_pair(p.get("dilation"), (1, 1))
            grp = int(p.get("groups", 1))
            oc = int(p.get("out_channels", 64))
            bias = bool(p.get("bias", True))
            expr = f"nn.Conv(features={oc}, kernel_size={k!r}, strides={s!r}, padding=(({pad[0]}, {pad[0]}), ({pad[1]}, {pad[1]})), kernel_dilation={dil!r}, feature_group_count={grp}, use_bias={bias}, name={attr!r})({x_v})"
        elif cid == "depthwise_conv2d":
            k = _tuple_pair(p.get("kernel_size"), (3, 3))
            s = _tuple_pair(p.get("stride"), (1, 1))
            pad = _tuple_pair(p.get("padding"), (1, 1))
            c = max(int(p.get("channels", 64)), 1)
            mult = max(int(p.get("depth_multiplier", 1)), 1)
            expr = f"nn.Conv(features={c * mult}, kernel_size={k!r}, strides={s!r}, padding=(({pad[0]}, {pad[0]}), ({pad[1]}, {pad[1]})), feature_group_count={c}, use_bias={bool(p.get('bias', False))}, name={attr!r})({x_v})"
        elif cid == "separable_conv2d":
            k = _tuple_pair(p.get("kernel_size"), (3, 3))
            s = _tuple_pair(p.get("stride"), (1, 1))
            pad = _tuple_pair(p.get("padding"), (1, 1))
            ic = max(int(p.get("in_channels", 64)), 1)
            oc = int(p.get("out_channels", 128))
            fwd_lines.append(
                f"        {out_var}_dw = nn.Conv(features={ic}, kernel_size={k!r}, strides={s!r}, padding=(({pad[0]}, {pad[0]}), ({pad[1]}, {pad[1]})), feature_group_count={ic}, use_bias=False, name={attr + '_dw'!r})({x_v})"
            )
            expr = f"nn.Conv(features={oc}, kernel_size=(1, 1), use_bias={bool(p.get('bias', True))}, name={attr + '_pw'!r})({out_var}_dw)"
        elif cid == "conv_transpose2d":
            k = _tuple_pair(p.get("kernel_size"), (2, 2))
            s = _tuple_pair(p.get("stride"), (2, 2))
            pad_mode = "SAME" if _tuple_pair(p.get("padding"), (0, 0)) != (0, 0) else "VALID"
            expr = f"nn.ConvTranspose(features={int(p.get('out_channels', 32))}, kernel_size={k!r}, strides={s!r}, padding={pad_mode!r}, use_bias={bool(p.get('bias', True))}, name={attr!r})({x_v})"
        elif cid == "conv1d":
            k = int(p.get("kernel_size", 3))
            s = int(p.get("stride", 1))
            pad = int(p.get("padding", 1))
            expr = f"nn.Conv(features={int(p.get('out_channels', 128))}, kernel_size=({k},), strides=({s},), padding=(({pad}, {pad}),), use_bias={bool(p.get('bias', True))}, name={attr!r})({x_v})"
        elif cid == "conv_transpose1d":
            k = int(p.get("kernel_size", 4))
            s = int(p.get("stride", 2))
            pad_mode = "SAME" if int(p.get("padding", 1)) > 0 else "VALID"
            expr = f"nn.ConvTranspose(features={int(p.get('out_channels', 64))}, kernel_size=({k},), strides=({s},), padding={pad_mode!r}, use_bias={bool(p.get('bias', True))}, name={attr!r})({x_v})"
        elif cid == "max_pool2d":
            k = _tuple_pair(p.get("kernel_size"), (2, 2))
            s = _tuple_pair(p.get("stride"), (2, 2))
            pad = _tuple_pair(p.get("padding"), (0, 0))
            expr = f"nn.max_pool({x_v}, window_shape={k!r}, strides={s!r}, padding=(({pad[0]}, {pad[0]}), ({pad[1]}, {pad[1]})))"
        elif cid == "avg_pool2d":
            k = _tuple_pair(p.get("kernel_size"), (2, 2))
            s = _tuple_pair(p.get("stride"), (2, 2))
            pad = _tuple_pair(p.get("padding"), (0, 0))
            expr = f"nn.avg_pool({x_v}, window_shape={k!r}, strides={s!r}, padding=(({pad[0]}, {pad[0]}), ({pad[1]}, {pad[1]})))"
        elif cid in ("adaptive_avg_pool2d", "adaptive_max_pool2d"):
            osz = _tuple_pair(p.get("output_size"), (1, 1))
            if osz == (1, 1):
                fn = "jnp.max" if "max" in cid else "jnp.mean"
                expr = f"{fn}({x_v}, axis=(1, 2), keepdims=True)"
            else:
                expr = f"jax.image.resize({x_v}, ({x_v}.shape[0], {osz[0]}, {osz[1]}, {x_v}.shape[3]), method='bilinear')"
        elif cid == "global_avg_pool2d":
            keep = not bool(p.get("flatten_out", True))
            expr = f"jnp.mean({x_v}, axis=(1, 2), keepdims={keep})"
        elif cid == "global_max_pool2d":
            keep = not bool(p.get("flatten_out", True))
            expr = f"jnp.max({x_v}, axis=(1, 2), keepdims={keep})"
        elif cid == "global_avg_pool1d":
            keep = not bool(p.get("flatten_out", True))
            expr = f"jnp.mean({x_v}, axis=1, keepdims={keep})"
        elif cid == "global_max_pool1d":
            keep = not bool(p.get("flatten_out", True))
            expr = f"jnp.max({x_v}, axis=1, keepdims={keep})"
        elif cid == "adaptive_avg_pool1d":
            osz = max(1, int(p.get("output_size", 16)))
            expr = f"jax.image.resize(jnp.expand_dims({x_v}, axis=2), ({x_v}.shape[0], {osz}, 1, {x_v}.shape[2]), method='bilinear')[:, :, 0, :]"
        elif cid == "mel_spectrogram":
            nf = max(2, int(p.get("n_fft", 400)))
            hop = max(1, int(p.get("hop_length", 160)))
            nm = max(1, int(p.get("n_mels", 64)))
            expr = f"jnp.zeros(({x_v}.shape[0], {x_v}.shape[1], {nm}, ({x_v}.shape[2] - {nf}) // {hop} + 1), dtype={x_v}.dtype)"
        elif cid == "max_pool1d":
            expr = f"nn.max_pool({x_v}, window_shape=({int(p.get('kernel_size', 2))},), strides=({int(p.get('stride', 2))},), padding='VALID')"
        elif cid == "avg_pool1d":
            expr = f"nn.avg_pool({x_v}, window_shape=({int(p.get('kernel_size', 2))},), strides=({int(p.get('stride', 2))},), padding='VALID')"
        elif cid in ("batch_norm2d", "batch_norm1d"):
            mom = 1.0 - float(p.get("momentum", 0.1))
            expr = f"nn.BatchNorm(use_running_average=not training, momentum={mom}, epsilon={float(p.get('eps', 1e-5))}, name={attr!r})({x_v})"
        elif cid == "layer_norm":
            expr = f"nn.LayerNorm(epsilon={float(p.get('eps', 1e-5))}, name={attr!r})({x_v})"
        elif cid == "rms_norm":
            expr = f"nn.RMSNorm(epsilon={float(p.get('eps', 1e-6))}, name={attr!r})({x_v})"
        elif cid == "group_norm":
            expr = f"nn.GroupNorm(num_groups={int(p.get('num_groups', 8))}, epsilon={float(p.get('eps', 1e-5))}, name={attr!r})({x_v})"
        elif cid in ("instance_norm2d", "instance_norm1d"):
            expr = f"nn.GroupNorm(num_groups=1, epsilon=1e-5, name={attr!r})({x_v})"
        elif cid == "layer_norm2d":
            expr = f"nn.LayerNorm(epsilon={float(p.get('eps', 1e-6))}, name={attr!r})({x_v})"
        elif cid == "layer_scale":
            d_val = max(1, int(p.get("dim", 64)))
            iv = float(p.get("init_value", 1e-6))
            fwd_lines.append(f"        _ls_{attr} = self.param({attr + '_gamma'!r}, nn.initializers.constant({iv}), ({d_val},))")
            expr = f"{x_v} * _ls_{attr}"
        elif cid == "relu":
            expr = f"nn.relu({x_v})"
        elif cid == "relu6":
            expr = f"jnp.clip({x_v}, 0.0, 6.0)"
        elif cid == "hardswish":
            expr = f"nn.hard_swish({x_v})"
        elif cid == "hardsigmoid":
            expr = f"nn.hard_sigmoid({x_v})"
        elif cid == "selu":
            expr = f"nn.selu({x_v})"
        elif cid == "prelu":
            np_c = max(1, int(p.get("num_parameters", 1)))
            fwd_lines.append(f"        _pa_{attr} = self.param({attr + '_alpha'!r}, nn.initializers.constant(0.25), ({np_c},))")
            expr = f"jnp.where({x_v} > 0, {x_v}, _pa_{attr} * {x_v})"
        elif cid == "softplus":
            expr = f"nn.softplus({x_v})"
        elif cid == "gelu":
            expr = f"nn.gelu({x_v})"
        elif cid == "silu":
            expr = f"nn.silu({x_v})"
        elif cid == "leaky_relu":
            expr = f"nn.leaky_relu({x_v}, negative_slope={float(p.get('negative_slope', 0.01))})"
        elif cid == "elu":
            expr = f"nn.elu({x_v}, alpha={float(p.get('alpha', 1.0))})"
        elif cid == "tanh":
            expr = f"jnp.tanh({x_v})"
        elif cid == "sigmoid":
            expr = f"nn.sigmoid({x_v})"
        elif cid == "mish":
            expr = f"{x_v} * jnp.tanh(nn.softplus({x_v}))"
        elif cid in ("softmax", "log_softmax"):
            dim = int(p.get("dim", -1))
            if out_layout == "NHWC" and dim == 1:
                x_v, out_layout = _flax_ensure_layout(x_v, out_layout, "NCHW", nid, fwd_lines)
            fn = "nn.log_softmax" if cid == "log_softmax" else "nn.softmax"
            expr = f"{fn}({x_v}, axis={dim})"
        elif cid in ("linear", "head_image_classification", "head_tabular_classification", "head_tabular_regression"):
            out_f = int(p.get("out_features", p.get("num_classes", 256)))
            expr = f"nn.Dense(features={out_f}, use_bias={bool(p.get('bias', True))}, name={attr!r})({x_v})"
        elif cid == "head_text_classification":
            pool = str(p.get("pooling", "cls"))
            nc = int(p.get("num_classes", 4))
            pooled_expr = f"{x_v}[:, 0, :]" if pool == "cls" else f"jnp.mean({x_v}, axis=1)"
            fwd_lines.append(f"        {out_var}_pooled = {pooled_expr}")
            expr = f"nn.Dense(features={nc}, name={attr!r})({out_var}_pooled)"
        elif cid == "head_audio_classification":
            nc = int(p.get("num_classes", 10))
            p_ax = 2 if src_layouts[0] in ("BCL", "BLC") else 1
            fwd_lines.append(f"        {out_var}_pooled = jnp.mean({x_v}, axis={p_ax}) if {x_v}.ndim == 3 else {x_v}")
            expr = f"nn.Dense(features={nc}, name={attr!r})({out_var}_pooled)"
        elif cid == "se_block":
            ch = max(1, int(p.get("channels", 64)))
            red = max(1, int(p.get("reduction", 16)))
            hid = max(1, ch // red)
            fwd_lines.append(f"        _se_{attr} = jnp.mean({x_v}, axis=(1, 2), keepdims=True)")
            fwd_lines.append(f"        _se_{attr} = nn.relu(nn.Dense(features={hid}, use_bias=False, name={attr + '_fc1'!r})(_se_{attr}))")
            fwd_lines.append(f"        _se_{attr} = nn.sigmoid(nn.Dense(features={ch}, use_bias=False, name={attr + '_fc2'!r})(_se_{attr}))")
            expr = f"{x_v} * _se_{attr}"
        elif cid == "rope":
            ed = max(2, int(p.get("embed_dim", 256)))
            th = float(p.get("theta", 10000.0))
            half = max(ed // 2, 1)
            fwd_lines.append(f"        _rpos_{attr} = jnp.arange({x_v}.shape[1])[:, None]")
            fwd_lines.append(f"        _rinv_{attr} = 1.0 / ({th} ** (jnp.arange({half}) * 2.0 / {ed}))")
            fwd_lines.append(f"        _rang_{attr} = _rpos_{attr} * _rinv_{attr}[None, :]")
            fwd_lines.append(f"        _rcos_{attr}, _rsin_{attr} = jnp.cos(_rang_{attr})[None, :, :], jnp.sin(_rang_{attr})[None, :, :]")
            fwd_lines.append(f"        _rxe_{attr}, _rxo_{attr} = {x_v}[..., 0::2], {x_v}[..., 1::2]")
            expr = f"jnp.reshape(jnp.concatenate([(_rxe_{attr} * _rcos_{attr} - _rxo_{attr} * _rsin_{attr})[..., None], (_rxe_{attr} * _rsin_{attr} + _rxo_{attr} * _rcos_{attr})[..., None]], axis=-1), {x_v}.shape)"
        elif cid == "swiglu":
            inf = max(1, int(p.get("in_features", 256)))
            hid = max(1, int(p.get("hidden_dim", 512)))
            expr = f"nn.Dense(features={inf}, use_bias=False, name={attr + '_down'!r})(nn.silu(nn.Dense(features={hid}, use_bias=False, name={attr + '_gate'!r})({x_v})) * nn.Dense(features={hid}, use_bias=False, name={attr + '_up'!r})({x_v}))"
        elif cid == "head_detection_box":
            out_ch = int(p.get("num_anchors", 9)) * (4 + int(p.get("num_classes", 20)))
            expr = f"nn.Conv(features={out_ch}, kernel_size=(1, 1), name={attr!r})({x_v})"
        elif cid == "head_segmentation_mask":
            expr = f"nn.Conv(features={int(p.get('num_classes', 21))}, kernel_size=(1, 1), name={attr!r})({x_v})"
        elif cid in ("multihead_attention", "self_attention", "cross_attention", "flash_attention"):
            q_v = src_vars[0]
            kv_v = src_vars[1] if len(src_vars) > 1 else q_v
            nh = max(int(p.get("num_heads", 8)), 1)
            expr = f"nn.MultiHeadDotProductAttention(num_heads={nh}, dropout_rate={float(p.get('dropout', 0.1))}, deterministic=not training, name={attr!r})({q_v}, {kv_v})"
        elif cid == "embedding":
            expr = f"nn.Embed(num_embeddings={int(p.get('num_embeddings', 30522))}, features={int(p.get('embedding_dim', 256))}, name={attr!r})({x_v}.astype(jnp.int32))"
        elif cid == "pos_encoding_learned":
            ml = int(p.get("max_len", 512))
            ed = int(p.get("embed_dim", 256))
            expr = f"{x_v} + nn.Embed(num_embeddings={ml}, features={ed}, name={attr!r})(jnp.arange({x_v}.shape[1]) % {ml})[None, :, :]"
        elif cid == "pos_encoding_sinusoidal":
            need_math = True
            ed = int(p.get("embed_dim", 256))
            half = max(ed // 2, 1)
            fwd_lines.append(f"        _pos_{attr} = jnp.arange({x_v}.shape[1])[:, None]")
            fwd_lines.append(f"        _div_{attr} = jnp.exp(jnp.arange({half}) * (-math.log(10000.0) / {half}))")
            fwd_lines.append(f"        _pe_{attr} = jnp.concatenate([jnp.sin(_pos_{attr} * _div_{attr}[None, :]), jnp.cos(_pos_{attr} * _div_{attr}[None, :])], axis=-1)[:, :{ed}]")
            expr = f"{x_v} + _pe_{attr}[None, :, :]"
        elif cid == "patch_embed":
            ed = int(p.get("embed_dim", 256))
            ps = int(p.get("patch_size", 16))
            fwd_lines.append(f"        {out_var}_p = nn.Conv(features={ed}, kernel_size=({ps}, {ps}), strides=({ps}, {ps}), padding='VALID', name={attr!r})({x_v})")
            expr = f"jnp.reshape({out_var}_p, ({out_var}_p.shape[0], -1, {ed}))"
        elif cid == "cls_token_prepend":
            ed = int(p.get("embed_dim", 256))
            fwd_lines.append(f"        _cls_{attr} = self.param({attr + '_cls'!r}, nn.initializers.zeros, (1, 1, {ed}))")
            expr = f"jnp.concatenate([jnp.broadcast_to(_cls_{attr}, ({x_v}.shape[0], 1, {ed})), {x_v}], axis=1)"
        elif cid == "flatten":
            expr = f"jnp.reshape({x_v}, ({x_v}.shape[0], -1))"
        elif cid == "reshape":
            ts = tuple(int(v) for v in p.get("target_shape", [-1, 256]))
            expr = f"jnp.reshape({x_v}, ({x_v}.shape[0], *{ts[1:]!r}))" if len(ts) >= 2 and ts[0] == -1 else f"jnp.reshape({x_v}, {ts!r})"
        elif cid == "upsample_2d":
            sf = int(float(p.get("scale_factor", 2)))
            expr = f"jax.image.resize({x_v}, ({x_v}.shape[0], {x_v}.shape[1] * {sf}, {x_v}.shape[2] * {sf}, {x_v}.shape[3]), method='bilinear')"
        elif cid == "zero_pad2d":
            pad = int(p.get("padding", 1))
            expr = f"jnp.pad({x_v}, ((0, 0), ({pad}, {pad}), ({pad}, {pad}), (0, 0)))"
        elif cid == "reflection_pad2d":
            pad = int(p.get("padding", 1))
            expr = f"jnp.pad({x_v}, ((0, 0), ({pad}, {pad}), ({pad}, {pad}), (0, 0)), mode='reflect')"
        elif cid == "replication_pad2d":
            pad = int(p.get("padding", 1))
            expr = f"jnp.pad({x_v}, ((0, 0), ({pad}, {pad}), ({pad}, {pad}), (0, 0)), mode='edge')"
        elif cid == "channel_shuffle":
            grp = max(1, int(p.get("groups", 2)))
            fwd_lines.append(f"        _cs_{attr} = jnp.reshape({x_v}, ({x_v}.shape[0], {x_v}.shape[1], {x_v}.shape[2], {grp}, {x_v}.shape[3] // {grp}))")
            expr = f"jnp.reshape(jnp.transpose(_cs_{attr}, (0, 1, 2, 4, 3)), {x_v}.shape)"
        elif cid == "view_sequence":
            expr = f"jnp.reshape(jnp.transpose({x_v}, (0, 2, 3, 1)), ({x_v}.shape[0], -1, {x_v}.shape[1]))"
        elif cid == "transpose":
            d0 = int(p.get("dim0", 1))
            d1 = int(p.get("dim1", 2))
            expr = f"jnp.swapaxes({x_v}, {d0}, {d1})"
        elif cid == "squeeze":
            expr = f"jnp.squeeze({x_v}, axis={int(p.get('dim', -1))})"
        elif cid == "unsqueeze":
            expr = f"jnp.expand_dims({x_v}, axis={int(p.get('dim', 1))})"
        elif cid == "gated_fusion":
            b_v = src_vars[1] if len(src_vars) > 1 else src_vars[0]
            expr = f"{src_vars[0]} * nn.sigmoid({b_v})"
        elif cid in ("add", "residual_add", "vae_reparameterize"):
            b_v = src_vars[1] if len(src_vars) > 1 else src_vars[0]
            expr = src_vars[0] if cid == "vae_reparameterize" and len(src_vars) <= 1 else f"{src_vars[0]} + {b_v}"
        elif cid == "subtract":
            b_v = src_vars[1] if len(src_vars) > 1 else src_vars[0]
            expr = f"{src_vars[0]} - {b_v}"
        elif cid == "mean_merge":
            b_v = src_vars[1] if len(src_vars) > 1 else src_vars[0]
            expr = f"0.5 * ({src_vars[0]} + {b_v})"
        elif cid == "identity_skip":
            expr = x_v
        elif cid == "multiply":
            b_v = src_vars[1] if len(src_vars) > 1 else src_vars[0]
            expr = f"{src_vars[0]} * {b_v}"
        elif cid == "concat":
            ax = int(p.get("dim", 1))
            if out_layout == "NHWC" and ax == 1:
                ax = -1
            expr = f"jnp.concatenate([{', '.join(src_vars)}], axis={ax})"
        elif cid in ("dropout", "dropout2d", "alpha_dropout"):
            expr = f"nn.Dropout(rate={float(p.get('p', 0.1))}, deterministic=not training)({x_v})"
        elif cid == "custom_module":
            osz = tuple(int(v) for v in (p.get("output_shape") or []) if int(v) > 0)
            if len(osz) > 1:
                expr = f"jnp.zeros(({x_v}.shape[0], *{osz[1:]!r}), dtype={x_v}.dtype)"
            else:
                expr = x_v
        else:
            expr = x_v

        fwd_lines.append(f"        {out_var} = {expr}  # [{nid}] ({shape_str}){note_comment}")
        var_layout[out_var] = out_layout

    final_outs: list[str] = []
    for idx_o, o in enumerate(ir["outputs"]):
        ov = o["var_name"]
        want_l = (o.get("spec") or {}).get("layout", "ANY")
        cur_l = var_layout.get(ov, want_l)
        conv_v, _ = _flax_ensure_layout(ov, cur_l, want_l, f"{o.get('node_id', idx_o)}_out", fwd_lines)
        final_outs.append(conv_v)

    input_args = ", ".join(f"{inp['arg_name']}: jnp.ndarray" for inp in ir["inputs"]) or "x: jnp.ndarray"
    ret_expr = final_outs[0] if len(final_outs) == 1 else f"({', '.join(final_outs)})" if final_outs else "x"
    task_summary = f"Task: {task_card['task']} ({task_card['modality']})" if task_card else "Task: custom architecture"

    parts: list[str] = ["from __future__ import annotations", ""]
    if need_math:
        parts.append("import math")
    parts.extend(["import jax", "import jax.numpy as jnp", "from flax import linen as nn", ""])
    parts.extend([
        f"class {class_name}(nn.Module):",
        f'    """{project_name} ({class_name}) — Flax Linen Module.',
        "",
        f"    {task_summary}",
        f"    Estimated Params: {ir['total_params']:,} | Explicit NCHW<->NHWC layout transitions.",
        '    """',
        "",
        "    @nn.compact",
        f"    def __call__(self, {input_args}, training: bool = False):",
    ])
    parts.extend(fwd_lines if fwd_lines else ["        return x"])
    if fwd_lines:
        parts.append(f"        return {ret_expr}")

    formatted_code = cst.parse_module("\n".join(parts) + "\n").code
    lines = formatted_code.splitlines()
    node_line_spans: dict[str, dict[str, Any]] = {}
    for entry in ir["nodes"]:
        tok = f"{entry['var_name']} ="
        ln = next((idx + 1 for idx, line in enumerate(lines) if tok in line), None)
        node_line_spans[entry["id"]] = {
            "attr_name": entry["attr_name"],
            "init_line": ln,
            "forward_line": ln,
            "pytorch_class": f"flax.{entry['catalog_id']}",
            "status": entry["status"],
        }

    return {
        "target": "flax",
        "class_name": class_name,
        "ir": ir,
        "code": formatted_code,
        "node_line_spans": node_line_spans,
        "lora_enabled": False,
        "lora_adapted_nodes": [],
    }
