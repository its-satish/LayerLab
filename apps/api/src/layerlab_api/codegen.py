from __future__ import annotations

import difflib
import re
from typing import Any

import libcst as cst

from .engine import IncrementalShapeEngine, default_catalog
from .engine.dim import dim_as_int, format_shape


def _sanitize_ident(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", raw)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"n_{cleaned}"
    return cleaned.lower()


def _py_tuple_pair(val: Any, default: tuple[int, int]) -> tuple[int, int]:
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        return (int(val[0]), int(val[1]))
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        iv = int(val)
        return (iv, iv)
    return default


def _merge_node_params(
    desc: dict[str, Any],
    node: dict[str, Any],
    node_eval: dict[str, Any] | None,
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for pd in desc.get("params", []):
        params[pd["name"]] = pd["default"]
    params.update(node.get("arch_params") or {})
    if node_eval and node_eval.get("derived_params"):
        params.update(node_eval["derived_params"])
    return params


def build_typed_ir(
    graph: dict[str, Any],
    task_card: dict[str, Any] | None = None,
    eval_res: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile a LayerLab graph into a deterministic typed IR aligned with the shape engine."""
    engine = IncrementalShapeEngine()
    ev = eval_res or engine.evaluate(graph, task_card)

    nodes_by_id = {n["id"]: n for n in graph.get("nodes", [])}
    topo_order: list[str] = ev.get("topo_order") or [n["id"] for n in graph.get("nodes", [])]

    incoming: dict[str, list[dict[str, Any]]] = {nid: [] for nid in nodes_by_id}
    outgoing_counts: dict[str, int] = {nid: 0 for nid in nodes_by_id}
    for edge in graph.get("edges", []):
        if edge["to_node"] in incoming and edge["from_node"] in nodes_by_id:
            incoming[edge["to_node"]].append(edge)
            outgoing_counts[edge["from_node"]] = outgoing_counts.get(edge["from_node"], 0) + 1

    attr_map: dict[str, str] = {}
    var_map: dict[str, str] = {}
    for idx, nid in enumerate(topo_order):
        safe = _sanitize_ident(nid)
        attr_map[nid] = f"layer_{idx}_{safe}"
        var_map[nid] = f"x_{safe}"

    ir_nodes: list[dict[str, Any]] = []
    ir_inputs: list[dict[str, Any]] = []
    ir_outputs: list[dict[str, Any]] = []

    for nid in topo_order:
        node = nodes_by_id.get(nid)
        if node is None:
            continue
        desc = default_catalog.get(node["catalog_id"])
        if desc is None:
            continue
        node_ev = ev["nodes"].get(nid, {})
        resolved = _merge_node_params(desc, node, node_ev)
        in_edges = incoming.get(nid, [])

        in_bindings: list[dict[str, Any]] = []
        for port in desc["ports"]["inputs"]:
            matching = next((e for e in in_edges if e["to_port"] == port["id"]), None)
            if matching is None and in_edges and port["id"] == desc["ports"]["inputs"][0]["id"]:
                matching = in_edges[0]
            if matching:
                in_bindings.append({
                    "port": port["id"],
                    "source_node": matching["from_node"],
                    "source_var": var_map[matching["from_node"]],
                    "spec": node_ev.get("inputs", {}).get(port["id"]),
                })

        out_specs = node_ev.get("outputs", {})
        primary_out = next(iter(out_specs.values()), None)
        entry = {
            "id": nid,
            "label": node.get("label") or desc["name"],
            "catalog_id": desc["id"],
            "rule_kind": desc["rule"]["kind"],
            "pytorch_class": desc["pytorch_class"],
            "attr_name": attr_map[nid],
            "var_name": var_map[nid],
            "resolved_params": resolved,
            "in_bindings": in_bindings,
            "outputs": out_specs,
            "primary_output": primary_out,
            "notes": node.get("notes", ""),
            "frozen": bool(node.get("frozen", False)),
            "status": node_ev.get("status", "valid"),
            "params_count": int(node_ev.get("params_count", 0)),
        }
        ir_nodes.append(entry)

        if desc["rule"]["kind"] == "input_source":
            arg_name = f"x_{_sanitize_ident(nid)}" if len(ir_inputs) > 0 else "x"
            entry["var_name"] = arg_name
            var_map[nid] = arg_name
            ir_inputs.append({
                "node_id": nid,
                "arg_name": arg_name,
                "spec": primary_out,
            })

        if outgoing_counts.get(nid, 0) == 0 and desc["rule"]["kind"] != "input_source":
            ir_outputs.append({
                "node_id": nid,
                "var_name": entry["var_name"],
                "spec": primary_out,
            })

    # Re-resolve var_name links after input arg naming
    for entry in ir_nodes:
        for binding in entry["in_bindings"]:
            binding["source_var"] = var_map[binding["source_node"]]

    if not ir_outputs and ir_nodes:
        last = ir_nodes[-1]
        ir_outputs.append({"node_id": last["id"], "var_name": last["var_name"], "spec": last["primary_output"]})

    return {
        "schema_version": "1.0",
        "catalog_version": default_catalog.version,
        "valid": bool(ev.get("valid", False)),
        "total_params": int(ev.get("total_params", 0)),
        "total_flops": int(ev.get("total_flops", 0)),
        "topo_order": topo_order,
        "task_card": task_card,
        "inputs": ir_inputs,
        "outputs": ir_outputs,
        "nodes": ir_nodes,
    }


_HELPER_DEFS: dict[str, str] = {
    "LayerLabSeparableConv2d": """class LayerLabSeparableConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple[int, int] = (3, 3), stride: tuple[int, int] = (1, 1), padding: tuple[int, int] = (1, 1), bias: bool = True) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))""",

    "LayerLabGlobalAvgPool2d": """class LayerLabGlobalAvgPool2d(nn.Module):
    def __init__(self, flatten_out: bool = True) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten_out = flatten_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pool(x)
        return torch.flatten(y, 1) if self.flatten_out else y""",

    "LayerLabGlobalMaxPool2d": """class LayerLabGlobalMaxPool2d(nn.Module):
    def __init__(self, flatten_out: bool = True) -> None:
        super().__init__()
        self.pool = nn.AdaptiveMaxPool2d((1, 1))
        self.flatten_out = flatten_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pool(x)
        return torch.flatten(y, 1) if self.flatten_out else y""",

    "LayerLabGlobalPool1d": """class LayerLabGlobalPool1d(nn.Module):
    def __init__(self, mode: str = "avg", flatten_out: bool = True) -> None:
        super().__init__()
        self.pool = nn.AdaptiveMaxPool1d(1) if mode == "max" else nn.AdaptiveAvgPool1d(1)
        self.flatten_out = flatten_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pool(x)
        return y.squeeze(-1) if self.flatten_out else y""",

    "LayerLabMelSpectrogram": """class LayerLabMelSpectrogram(nn.Module):
    def __init__(self, n_fft: int = 400, hop_length: int = 160, n_mels: int = 64, sample_rate: int = 16000) -> None:
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        n_freqs = self.n_fft // 2 + 1
        self.register_buffer("window", torch.hann_window(self.n_fft))
        f_min, f_max = 0.0, float(sample_rate) / 2.0
        mel_min = 2595.0 * torch.log10(torch.tensor(1.0 + f_min / 700.0))
        mel_max = 2595.0 * torch.log10(torch.tensor(1.0 + f_max / 700.0))
        mels = torch.linspace(mel_min, mel_max, self.n_mels + 2)
        hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
        freqs = torch.linspace(f_min, f_max, n_freqs)
        fb = torch.zeros(n_freqs, self.n_mels)
        for m in range(self.n_mels):
            lo, mid, hi = hz[m], hz[m + 1], hz[m + 2]
            up = (freqs - lo) / torch.clamp(mid - lo, min=1e-6)
            dn = (hi - freqs) / torch.clamp(hi - mid, min=1e-6)
            fb[:, m] = torch.clamp(torch.minimum(up, dn), min=0.0)
        self.register_buffer("fb", fb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, l = x.shape
        flat = x.reshape(b * c, l)
        win = self.window.to(device=x.device, dtype=x.dtype)
        stft = torch.stft(flat, n_fft=self.n_fft, hop_length=self.hop_length, window=win, center=False, return_complex=True)
        power = stft.abs().pow(2.0).transpose(1, 2)  # (B*C, T, F)
        mel = torch.matmul(power, self.fb.to(device=x.device, dtype=x.dtype)).transpose(1, 2)  # (B*C, M, T)
        mel = torch.log(torch.clamp(mel, min=1e-6))
        return mel.reshape(b, c, self.n_mels, mel.size(-1))""",

    "LayerLabLayerNorm2d": """class LayerLabLayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6, affine: bool = True) -> None:
        super().__init__()
        self.eps = float(eps)
        if affine:
            self.weight = nn.Parameter(torch.ones(num_channels))
            self.bias = nn.Parameter(torch.zeros(num_channels))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        y = (x - mean) / torch.sqrt(var + self.eps)
        if self.weight is not None and self.bias is not None:
            y = y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)
        return y""",

    "LayerLabLayerScale": """class LayerLabLayerScale(nn.Module):
    def __init__(self, dim: int, init_value: float = 1e-6, channel_first: bool = False) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), float(init_value)))
        self.channel_first = channel_first

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            return x * self.gamma.view(1, -1, 1, 1)
        if x.ndim == 3 and self.channel_first:
            return x * self.gamma.view(1, -1, 1)
        return x * self.gamma""",

    "LayerLabSEBlock": """class LayerLabSEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, int(channels) // max(1, int(reduction)))
        self.fc1 = nn.Linear(channels, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, channels, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3))
        w = torch.sigmoid(self.fc2(torch.relu(self.fc1(w))))
        return x * w.unsqueeze(-1).unsqueeze(-1)""",

    "LayerLabRoPE": """class LayerLabRoPE(nn.Module):
    def __init__(self, embed_dim: int, max_len: int = 2048, theta: float = 10000.0) -> None:
        super().__init__()
        half = max(embed_dim // 2, 1)
        inv = 1.0 / (float(theta) ** (torch.arange(0, half, dtype=torch.float32) * 2.0 / max(embed_dim, 2)))
        pos = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv)
        self.register_buffer("cos_cached", torch.cos(freqs))
        self.register_buffer("sin_cached", torch.sin(freqs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        cos = self.cos_cached[:t].to(device=x.device, dtype=x.dtype).unsqueeze(0)
        sin = self.sin_cached[:t].to(device=x.device, dtype=x.dtype).unsqueeze(0)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x_even * cos - x_odd * sin
        out[..., 1::2] = x_even * sin + x_odd * cos
        return out""",

    "LayerLabSwiGLU": """class LayerLabSwiGLU(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.w_gate = nn.Linear(in_features, hidden_dim, bias=False)
        self.w_up = nn.Linear(in_features, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, in_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(torch.nn.functional.silu(self.w_gate(x)) * self.w_up(x))""",

    "LayerLabMultiheadAttention": """class LayerLabMultiheadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True, causal: bool = False) -> None:
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, bias=bias, batch_first=True)
        self.causal = causal

    def forward(self, query: torch.Tensor, key_value: torch.Tensor | None = None) -> torch.Tensor:
        kv = query if key_value is None else key_value
        attn_mask = None
        if self.causal and query.size(1) == kv.size(1):
            t = query.size(1)
            attn_mask = torch.triu(torch.full((t, t), float("-inf"), device=query.device, dtype=query.dtype), diagonal=1)
        out, _ = self.mha(query, kv, kv, attn_mask=attn_mask, need_weights=False)
        return out""",

    "LayerLabRecurrent": """class LayerLabRecurrent(nn.Module):
    def __init__(self, kind: str, input_size: int, hidden_size: int, num_layers: int = 1, bidirectional: bool = False, dropout: float = 0.0) -> None:
        super().__init__()
        cls = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[kind]
        eff_drop = dropout if num_layers > 1 else 0.0
        self.rnn = cls(input_size, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=bidirectional, dropout=eff_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return out""",

    "LayerLabLearnedPosEmbed": """class LayerLabLearnedPosEmbed(nn.Module):
    def __init__(self, max_len: int, embed_dim: int) -> None:
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, max_len, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos[:, : x.size(1), :]""",

    "LayerLabSinusoidalPosEnc": """class LayerLabSinusoidalPosEnc(nn.Module):
    def __init__(self, max_len: int, embed_dim: int) -> None:
        super().__init__()
        pe = torch.zeros(1, max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / max(embed_dim, 1)))
        pe[0, :, 0::2] = torch.sin(position * div_term)
        if embed_dim > 1:
            pe[0, :, 1::2] = torch.cos(position * div_term[: embed_dim // 2])
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), : x.size(2)]""",

    "LayerLabPatchEmbed": """class LayerLabPatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)""",

    "LayerLabCLSTokenPrepend": """class LayerLabCLSTokenPrepend(nn.Module):
    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cls = self.cls_token.expand(x.size(0), -1, -1)
        return torch.cat((cls, x), dim=1)""",

    "LayerLabReshape": """class LayerLabReshape(nn.Module):
    def __init__(self, target_shape: tuple[int, ...]) -> None:
        super().__init__()
        self.target_shape = target_shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.size(0), *self.target_shape)""",

    "LayerLabTranspose": """class LayerLabTranspose(nn.Module):
    def __init__(self, dim0: int, dim1: int) -> None:
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(self.dim0, self.dim1)""",

    "LayerLabSqueeze": """class LayerLabSqueeze(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.squeeze(self.dim)""",

    "LayerLabUnsqueeze": """class LayerLabUnsqueeze(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(self.dim)""",

    "LayerLabSpatialToSequence": """class LayerLabSpatialToSequence(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(2).transpose(1, 2)""",

    "LayerLabAdd": """class LayerLabAdd(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        return a if b is None else a + b""",

    "LayerLabMultiply": """class LayerLabMultiply(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        return a if b is None else a * b""",

    "LayerLabSubtract": """class LayerLabSubtract(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        return a if b is None else a - b""",

    "LayerLabMeanMerge": """class LayerLabMeanMerge(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        return a if b is None else 0.5 * (a + b)""",

    "LayerLabVAEReparameterize": """class LayerLabVAEReparameterize(nn.Module):
    def forward(self, mu: torch.Tensor, logvar: torch.Tensor | None = None) -> torch.Tensor:
        if logvar is None or not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std""",

    "LayerLabAudioClassifierHead": """class LayerLabAudioClassifierHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, pool_axis: int = 2) -> None:
        super().__init__()
        self.pool_axis = pool_axis
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=self.pool_axis) if x.ndim == 3 else x
        return self.fc(pooled)""",

    "LayerLabGatedFusion": """class LayerLabGatedFusion(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        return a if b is None else a * torch.sigmoid(b)""",

    "LayerLabConcat": """class LayerLabConcat(nn.Module):
    def __init__(self, dim: int = 1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, a: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        return a if b is None else torch.cat((a, b), dim=self.dim)""",

    "LayerLabDropPath": """class LayerLabDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.1) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob <= 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep) * mask.floor_()""",

    "LayerLabGaussianNoise": """class LayerLabGaussianNoise(nn.Module):
    def __init__(self, std: float = 0.05) -> None:
        super().__init__()
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.std <= 0.0:
            return x
        return x + torch.randn_like(x) * self.std""",

    "LayerLabSequencePoolHead": """class LayerLabSequencePoolHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, pooling: str = "cls") -> None:
        super().__init__()
        self.pooling = pooling
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            if self.pooling == "mean":
                pooled = x.mean(dim=1)
            elif self.pooling == "last":
                pooled = x[:, -1, :]
            else:
                pooled = x[:, 0, :]
        else:
            pooled = x
        return self.fc(pooled)""",

    "LayerLabOpaqueModule": """class LayerLabOpaqueModule(nn.Module):
    \"\"\"Best-effort placeholder for unsupported ONNX / Keras operations (FR-M06-07 / FR-M08-03).\"\"\"

    def __init__(self, op_name: str, target_shape: tuple[int, ...]) -> None:
        super().__init__()
        self.op_name = op_name
        self.target_shape = target_shape
        self.opaque_marker = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.target_shape:
            return x
        batch = x.size(0)
        flat = x.reshape(batch, -1)
        need = 1
        for d in self.target_shape:
            need *= max(int(d), 1)
        cur = flat.size(1)
        if cur >= need:
            adapted = flat[:, :need]
        else:
            pad = torch.zeros(batch, need - cur, dtype=x.dtype, device=x.device)
            adapted = torch.cat((flat, pad), dim=1)
        return adapted.reshape(batch, *self.target_shape)""",

    "LayerLabLoRALinear": """class LayerLabLoRALinear(nn.Module):
    \"\"\"Low-Rank Adaptation (LoRA) wrapper for Linear layers with exact merge support (FR-M06-08).\"\"\"

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
        bias_mode: str = "none",
    ) -> None:
        super().__init__()
        self.base = base
        self.rank = max(1, int(rank))
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.merged = False
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(bias_mode == "all")
        self.lora_drop = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        if bias_mode in ("lora_only", "all") and self.base.bias is None:
            self.lora_bias = nn.Parameter(torch.zeros(base.out_features))
        else:
            self.register_parameter("lora_bias", None)

    def merge(self) -> None:
        if self.merged:
            return
        with torch.no_grad():
            delta = (self.lora_B @ self.lora_A) * self.scaling
            self.base.weight.add_(delta)
            if self.lora_bias is not None:
                if self.base.bias is None:
                    self.base.bias = nn.Parameter(self.lora_bias.detach().clone())
                else:
                    self.base.bias.add_(self.lora_bias)
        self.merged = True

    def unmerge(self) -> None:
        if not self.merged:
            return
        with torch.no_grad():
            delta = (self.lora_B @ self.lora_A) * self.scaling
            self.base.weight.sub_(delta)
            if self.lora_bias is not None and self.base.bias is not None:
                self.base.bias.sub_(self.lora_bias)
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.merged:
            lora_out = torch.nn.functional.linear(
                torch.nn.functional.linear(self.lora_drop(x), self.lora_A),
                self.lora_B,
            ) * self.scaling
            out = out + lora_out
            if self.lora_bias is not None:
                out = out + self.lora_bias
        return out""",

    "LayerLabLoRAAttention": """class LayerLabLoRAAttention(nn.Module):
    \"\"\"LoRA-enabled Multi-Head Attention adapting Q, V, and output projections (FR-M06-08).\"\"\"

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        causal: bool = False,
        rank: int = 8,
        alpha: float = 16.0,
        lora_dropout: float = 0.05,
        bias_mode: str = "none",
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.causal = causal
        self.attn_dropout = float(dropout)
        self.q_proj = LayerLabLoRALinear(nn.Linear(embed_dim, embed_dim, bias=bias), rank, alpha, lora_dropout, bias_mode)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj.requires_grad_(False)
        self.v_proj = LayerLabLoRALinear(nn.Linear(embed_dim, embed_dim, bias=bias), rank, alpha, lora_dropout, bias_mode)
        self.out_proj = LayerLabLoRALinear(nn.Linear(embed_dim, embed_dim, bias=bias), rank, alpha, lora_dropout, bias_mode)

    def merge(self) -> None:
        self.q_proj.merge()
        self.v_proj.merge()
        self.out_proj.merge()

    def unmerge(self) -> None:
        self.q_proj.unmerge()
        self.v_proj.unmerge()
        self.out_proj.unmerge()

    def forward(self, query: torch.Tensor, key_value: torch.Tensor | None = None) -> torch.Tensor:
        kv = query if key_value is None else key_value
        bsz, t_q, d = query.shape
        t_k = kv.size(1)
        q = self.q_proj(query).view(bsz, t_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(bsz, t_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(bsz, t_k, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=bool(self.causal and t_q == t_k),
        )
        merged = attn.transpose(1, 2).contiguous().view(bsz, t_q, d)
        return self.out_proj(merged)""",
}


def _emit_init_expr(
    entry: dict[str, Any],
    helpers_needed: set[str],
    lora_config: dict[str, Any] | None = None,
) -> tuple[str, bool]:
    """Emit constructor expression and return (expr, is_lora_adapted)."""
    cid = entry["catalog_id"]
    p = entry["resolved_params"]
    lora_on = bool(lora_config and lora_config.get("enabled")) and not bool(entry.get("frozen", False))
    lora_targets = set(lora_config.get("target_modules") or ["linear", "attention"]) if lora_on else set()
    lora_r = int((lora_config or {}).get("rank", 8))
    lora_alpha = float((lora_config or {}).get("alpha", 16.0))
    lora_drop = float((lora_config or {}).get("dropout", 0.05))
    lora_bias = str((lora_config or {}).get("bias", "none"))

    if cid in ("multihead_attention", "self_attention", "cross_attention", "flash_attention"):
        causal = cid == "self_attention" and bool(p.get("causal", False))
        if lora_on and "attention" in lora_targets:
            helpers_needed.add("LayerLabLoRALinear")
            helpers_needed.add("LayerLabLoRAAttention")
            expr = (
                f"LayerLabLoRAAttention(embed_dim={int(p.get('embed_dim', 256))}, "
                f"num_heads={int(p.get('num_heads', 8))}, dropout={float(p.get('dropout', 0.1))}, "
                f"bias={bool(p.get('bias', True))}, causal={causal}, "
                f"rank={lora_r}, alpha={lora_alpha}, lora_dropout={lora_drop}, bias_mode={lora_bias!r})"
            )
            return expr, True
        helpers_needed.add("LayerLabMultiheadAttention")
        expr = (
            f"LayerLabMultiheadAttention(embed_dim={int(p.get('embed_dim', 256))}, "
            f"num_heads={int(p.get('num_heads', 8))}, dropout={float(p.get('dropout', 0.1))}, "
            f"bias={bool(p.get('bias', True))}, causal={causal})"
        )
        return expr, False

    if cid == "linear":
        base_expr = f"nn.Linear({int(p.get('in_features', 256))}, {int(p.get('out_features', 256))}, bias={bool(p.get('bias', True))})"
        if lora_on and "linear" in lora_targets:
            helpers_needed.add("LayerLabLoRALinear")
            return (
                f"LayerLabLoRALinear({base_expr}, rank={lora_r}, alpha={lora_alpha}, dropout={lora_drop}, bias_mode={lora_bias!r})",
                True,
            )
        return base_expr, False

    if cid == "layer_scale":
        in_layout = ((entry["in_bindings"][0].get("spec") or {}).get("layout", "ANY")) if entry["in_bindings"] else "ANY"
        helpers_needed.add("LayerLabLayerScale")
        ls_expr = (
            f"LayerLabLayerScale(dim={int(p.get('dim', 64))}, init_value={float(p.get('init_value', 1e-6))}, "
            f"channel_first={in_layout in ('NCHW', 'BCL')})"
        )
        return ls_expr, False

    if cid == "head_audio_classification":
        in_layout = ((entry["in_bindings"][0].get("spec") or {}).get("layout", "BD")) if entry["in_bindings"] else "BD"
        helpers_needed.add("LayerLabAudioClassifierHead")
        pool_ax = 2 if in_layout == "BCL" else 1
        return (
            f"LayerLabAudioClassifierHead({int(p.get('in_features', 128))}, {int(p.get('num_classes', 10))}, pool_axis={pool_ax})",
            False,
        )

    if cid == "custom_module":
        helpers_needed.add("LayerLabOpaqueModule")
        op_name = str(p.get("op_name", "OpaqueOp"))
        out_shape = tuple(int(v) for v in (p.get("output_shape") or []) if int(v) > 0)
        return f"LayerLabOpaqueModule(op_name={op_name!r}, target_shape={out_shape!r})", False

    return _emit_base_init_expr(cid, p, helpers_needed), False


def _emit_base_init_expr(cid: str, p: dict[str, Any], helpers_needed: set[str]) -> str:

    if cid in ("input_image", "input_sequence", "input_tabular", "input_audio"):
        return "nn.Identity()"
    if cid == "conv2d":
        return (
            f"nn.Conv2d({int(p.get('in_channels', 3))}, {int(p.get('out_channels', 64))}, "
            f"kernel_size={_py_tuple_pair(p.get('kernel_size'), (3, 3))}, "
            f"stride={_py_tuple_pair(p.get('stride'), (1, 1))}, "
            f"padding={_py_tuple_pair(p.get('padding'), (1, 1))}, "
            f"dilation={_py_tuple_pair(p.get('dilation'), (1, 1))}, "
            f"groups={int(p.get('groups', 1))}, bias={bool(p.get('bias', True))})"
        )
    if cid == "depthwise_conv2d":
        c = int(p.get("channels", 64))
        mult = int(p.get("depth_multiplier", 1))
        return (
            f"nn.Conv2d({c}, {c * mult}, "
            f"kernel_size={_py_tuple_pair(p.get('kernel_size'), (3, 3))}, "
            f"stride={_py_tuple_pair(p.get('stride'), (1, 1))}, "
            f"padding={_py_tuple_pair(p.get('padding'), (1, 1))}, "
            f"groups={max(c, 1)}, bias={bool(p.get('bias', False))})"
        )
    if cid == "separable_conv2d":
        helpers_needed.add("LayerLabSeparableConv2d")
        return (
            f"LayerLabSeparableConv2d({int(p.get('in_channels', 64))}, {int(p.get('out_channels', 128))}, "
            f"kernel_size={_py_tuple_pair(p.get('kernel_size'), (3, 3))}, "
            f"stride={_py_tuple_pair(p.get('stride'), (1, 1))}, "
            f"padding={_py_tuple_pair(p.get('padding'), (1, 1))}, bias={bool(p.get('bias', True))})"
        )
    if cid == "conv_transpose2d":
        return (
            f"nn.ConvTranspose2d({int(p.get('in_channels', 64))}, {int(p.get('out_channels', 32))}, "
            f"kernel_size={_py_tuple_pair(p.get('kernel_size'), (2, 2))}, "
            f"stride={_py_tuple_pair(p.get('stride'), (2, 2))}, "
            f"padding={_py_tuple_pair(p.get('padding'), (0, 0))}, "
            f"output_padding={_py_tuple_pair(p.get('output_padding'), (0, 0))}, "
            f"dilation={_py_tuple_pair(p.get('dilation'), (1, 1))}, "
            f"groups={int(p.get('groups', 1))}, bias={bool(p.get('bias', True))})"
        )
    if cid == "conv1d":
        return (
            f"nn.Conv1d({int(p.get('in_channels', 64))}, {int(p.get('out_channels', 128))}, "
            f"kernel_size={int(p.get('kernel_size', 3))}, stride={int(p.get('stride', 1))}, "
            f"padding={int(p.get('padding', 1))}, dilation={int(p.get('dilation', 1))}, "
            f"groups={int(p.get('groups', 1))}, bias={bool(p.get('bias', True))})"
        )
    if cid == "conv_transpose1d":
        return (
            f"nn.ConvTranspose1d({int(p.get('in_channels', 128))}, {int(p.get('out_channels', 64))}, "
            f"kernel_size={int(p.get('kernel_size', 4))}, stride={int(p.get('stride', 2))}, "
            f"padding={int(p.get('padding', 1))}, output_padding={int(p.get('output_padding', 0))}, "
            f"bias={bool(p.get('bias', True))})"
        )
    if cid == "max_pool2d":
        return (
            f"nn.MaxPool2d(kernel_size={_py_tuple_pair(p.get('kernel_size'), (2, 2))}, "
            f"stride={_py_tuple_pair(p.get('stride'), (2, 2))}, "
            f"padding={_py_tuple_pair(p.get('padding'), (0, 0))}, "
            f"dilation={_py_tuple_pair(p.get('dilation'), (1, 1))}, ceil_mode={bool(p.get('ceil_mode', False))})"
        )
    if cid == "avg_pool2d":
        return (
            f"nn.AvgPool2d(kernel_size={_py_tuple_pair(p.get('kernel_size'), (2, 2))}, "
            f"stride={_py_tuple_pair(p.get('stride'), (2, 2))}, "
            f"padding={_py_tuple_pair(p.get('padding'), (0, 0))}, ceil_mode={bool(p.get('ceil_mode', False))})"
        )
    if cid == "adaptive_avg_pool2d":
        return f"nn.AdaptiveAvgPool2d({_py_tuple_pair(p.get('output_size'), (1, 1))})"
    if cid == "adaptive_max_pool2d":
        return f"nn.AdaptiveMaxPool2d({_py_tuple_pair(p.get('output_size'), (1, 1))})"
    if cid == "global_avg_pool2d":
        helpers_needed.add("LayerLabGlobalAvgPool2d")
        return f"LayerLabGlobalAvgPool2d(flatten_out={bool(p.get('flatten_out', True))})"
    if cid == "global_max_pool2d":
        helpers_needed.add("LayerLabGlobalMaxPool2d")
        return f"LayerLabGlobalMaxPool2d(flatten_out={bool(p.get('flatten_out', True))})"
    if cid in ("global_avg_pool1d", "global_max_pool1d"):
        helpers_needed.add("LayerLabGlobalPool1d")
        mode = "max" if "max" in cid else "avg"
        return f"LayerLabGlobalPool1d(mode={mode!r}, flatten_out={bool(p.get('flatten_out', True))})"
    if cid == "adaptive_avg_pool1d":
        return f"nn.AdaptiveAvgPool1d({int(p.get('output_size', 16))})"
    if cid == "mel_spectrogram":
        helpers_needed.add("LayerLabMelSpectrogram")
        return (
            f"LayerLabMelSpectrogram(n_fft={int(p.get('n_fft', 400))}, "
            f"hop_length={int(p.get('hop_length', 160))}, "
            f"n_mels={int(p.get('n_mels', 64))}, "
            f"sample_rate={int(p.get('sample_rate', 16000))})"
        )
    if cid == "max_pool1d":
        return f"nn.MaxPool1d(kernel_size={int(p.get('kernel_size', 2))}, stride={int(p.get('stride', 2))}, padding={int(p.get('padding', 0))}, ceil_mode={bool(p.get('ceil_mode', False))})"
    if cid == "avg_pool1d":
        return f"nn.AvgPool1d(kernel_size={int(p.get('kernel_size', 2))}, stride={int(p.get('stride', 2))}, padding={int(p.get('padding', 0))}, ceil_mode={bool(p.get('ceil_mode', False))})"
    if cid == "batch_norm2d":
        return f"nn.BatchNorm2d({int(p.get('num_features', 64))}, eps={float(p.get('eps', 1e-5))}, momentum={float(p.get('momentum', 0.1))}, affine={bool(p.get('affine', True))})"
    if cid == "batch_norm1d":
        return f"nn.BatchNorm1d({int(p.get('num_features', 64))}, eps={float(p.get('eps', 1e-5))}, momentum={float(p.get('momentum', 0.1))}, affine={bool(p.get('affine', True))})"
    if cid == "layer_norm":
        return f"nn.LayerNorm({int(p.get('normalized_shape', 256))}, eps={float(p.get('eps', 1e-5))}, elementwise_affine={bool(p.get('elementwise_affine', True))})"
    if cid == "rms_norm":
        return f"nn.RMSNorm({int(p.get('normalized_shape', 256))}, eps={float(p.get('eps', 1e-6))})"
    if cid == "group_norm":
        return f"nn.GroupNorm({int(p.get('num_groups', 8))}, {int(p.get('num_channels', 64))}, eps={float(p.get('eps', 1e-5))}, affine={bool(p.get('affine', True))})"
    if cid == "instance_norm2d":
        return f"nn.InstanceNorm2d({int(p.get('num_features', 64))}, affine={bool(p.get('affine', False))})"
    if cid == "instance_norm1d":
        return f"nn.InstanceNorm1d({int(p.get('num_features', 64))}, eps={float(p.get('eps', 1e-5))}, affine={bool(p.get('affine', False))})"
    if cid == "layer_norm2d":
        helpers_needed.add("LayerLabLayerNorm2d")
        return f"LayerLabLayerNorm2d({int(p.get('num_features', 64))}, eps={float(p.get('eps', 1e-6))}, affine={bool(p.get('affine', True))})"
    if cid == "relu":
        return "nn.ReLU(inplace=False)"
    if cid == "relu6":
        return "nn.ReLU6(inplace=False)"
    if cid == "hardswish":
        return "nn.Hardswish()"
    if cid == "hardsigmoid":
        return "nn.Hardsigmoid()"
    if cid == "selu":
        return "nn.SELU(inplace=False)"
    if cid == "prelu":
        return f"nn.PReLU(num_parameters={int(p.get('num_parameters', 1))})"
    if cid == "softplus":
        return f"nn.Softplus(beta={float(p.get('beta', 1.0))}, threshold={float(p.get('threshold', 20.0))})"
    if cid == "gelu":
        approx = str(p.get("approximate", "none"))
        return f"nn.GELU(approximate={approx!r})"
    if cid == "silu":
        return "nn.SiLU(inplace=False)"
    if cid == "leaky_relu":
        return f"nn.LeakyReLU(negative_slope={float(p.get('negative_slope', 0.01))})"
    if cid == "elu":
        return f"nn.ELU(alpha={float(p.get('alpha', 1.0))})"
    if cid == "tanh":
        return "nn.Tanh()"
    if cid == "sigmoid":
        return "nn.Sigmoid()"
    if cid == "mish":
        return "nn.Mish()"
    if cid == "softmax":
        return f"nn.Softmax(dim={int(p.get('dim', -1))})"
    if cid == "log_softmax":
        return f"nn.LogSoftmax(dim={int(p.get('dim', -1))})"
    if cid in ("lstm", "gru", "rnn"):
        helpers_needed.add("LayerLabRecurrent")
        return (
            f"LayerLabRecurrent({cid!r}, input_size={int(p.get('input_size', 128))}, "
            f"hidden_size={int(p.get('hidden_size', 256))}, num_layers={int(p.get('num_layers', 1))}, "
            f"bidirectional={bool(p.get('bidirectional', False))}, dropout={float(p.get('dropout', 0.0))})"
        )
    if cid == "se_block":
        helpers_needed.add("LayerLabSEBlock")
        return f"LayerLabSEBlock(channels={int(p.get('channels', 64))}, reduction={int(p.get('reduction', 16))})"
    if cid == "rope":
        helpers_needed.add("LayerLabRoPE")
        return f"LayerLabRoPE(embed_dim={int(p.get('embed_dim', 256))}, max_len={int(p.get('max_len', 2048))}, theta={float(p.get('theta', 10000.0))})"
    if cid == "swiglu":
        helpers_needed.add("LayerLabSwiGLU")
        return f"LayerLabSwiGLU(in_features={int(p.get('in_features', 256))}, hidden_dim={int(p.get('hidden_dim', 512))})"
    if cid == "bilinear":
        return f"nn.Bilinear({int(p.get('in1_features', 64))}, {int(p.get('in2_features', 64))}, {int(p.get('out_features', 64))}, bias={bool(p.get('bias', True))})"
    if cid == "embedding":
        return f"nn.Embedding({int(p.get('num_embeddings', 30522))}, {int(p.get('embedding_dim', 256))})"
    if cid == "pos_encoding_learned":
        helpers_needed.add("LayerLabLearnedPosEmbed")
        return f"LayerLabLearnedPosEmbed(max_len={int(p.get('max_len', 512))}, embed_dim={int(p.get('embed_dim', 256))})"
    if cid == "pos_encoding_sinusoidal":
        helpers_needed.add("LayerLabSinusoidalPosEnc")
        return f"LayerLabSinusoidalPosEnc(max_len={int(p.get('max_len', 1024))}, embed_dim={int(p.get('embed_dim', 256))})"
    if cid == "patch_embed":
        helpers_needed.add("LayerLabPatchEmbed")
        return f"LayerLabPatchEmbed(in_channels={int(p.get('in_channels', 3))}, embed_dim={int(p.get('embed_dim', 256))}, patch_size={int(p.get('patch_size', 16))})"
    if cid == "cls_token_prepend":
        helpers_needed.add("LayerLabCLSTokenPrepend")
        return f"LayerLabCLSTokenPrepend(embed_dim={int(p.get('embed_dim', 256))})"
    if cid == "flatten":
        return f"nn.Flatten(start_dim={int(p.get('start_dim', 1))}, end_dim={int(p.get('end_dim', -1))})"
    if cid == "reshape":
        helpers_needed.add("LayerLabReshape")
        ts = tuple(int(v) for v in p.get("target_shape", [-1, 256]))
        return f"LayerLabReshape(target_shape={ts!r})"
    if cid == "transpose":
        helpers_needed.add("LayerLabTranspose")
        return f"LayerLabTranspose(dim0={int(p.get('dim0', 1))}, dim1={int(p.get('dim1', 2))})"
    if cid == "squeeze":
        helpers_needed.add("LayerLabSqueeze")
        return f"LayerLabSqueeze(dim={int(p.get('dim', -1))})"
    if cid == "unsqueeze":
        helpers_needed.add("LayerLabUnsqueeze")
        return f"LayerLabUnsqueeze(dim={int(p.get('dim', 1))})"
    if cid == "upsample_2d":
        mode = str(p.get("mode", "bilinear"))
        if mode in ("bilinear", "bicubic"):
            return f"nn.Upsample(scale_factor={float(p.get('scale_factor', 2))}, mode={mode!r}, align_corners=False)"
        return f"nn.Upsample(scale_factor={float(p.get('scale_factor', 2))}, mode={mode!r})"
    if cid == "zero_pad2d":
        return f"nn.ZeroPad2d(padding={int(p.get('padding', 1))})"
    if cid == "reflection_pad2d":
        return f"nn.ReflectionPad2d(padding={int(p.get('padding', 1))})"
    if cid == "replication_pad2d":
        return f"nn.ReplicationPad2d(padding={int(p.get('padding', 1))})"
    if cid == "channel_shuffle":
        return f"nn.ChannelShuffle(groups={int(p.get('groups', 2))})"
    if cid == "pixel_shuffle":
        return f"nn.PixelShuffle(upscale_factor={int(p.get('upscale_factor', 2))})"
    if cid == "view_sequence":
        helpers_needed.add("LayerLabSpatialToSequence")
        return "LayerLabSpatialToSequence()"
    if cid in ("add", "residual_add"):
        helpers_needed.add("LayerLabAdd")
        return "LayerLabAdd()"
    if cid == "subtract":
        helpers_needed.add("LayerLabSubtract")
        return "LayerLabSubtract()"
    if cid == "mean_merge":
        helpers_needed.add("LayerLabMeanMerge")
        return "LayerLabMeanMerge()"
    if cid == "identity_skip":
        return "nn.Identity()"
    if cid == "multiply":
        helpers_needed.add("LayerLabMultiply")
        return "LayerLabMultiply()"
    if cid == "vae_reparameterize":
        helpers_needed.add("LayerLabVAEReparameterize")
        return "LayerLabVAEReparameterize()"
    if cid == "gated_fusion":
        helpers_needed.add("LayerLabGatedFusion")
        return "LayerLabGatedFusion()"
    if cid == "concat":
        helpers_needed.add("LayerLabConcat")
        return f"LayerLabConcat(dim={int(p.get('dim', 1))})"
    if cid == "dropout":
        return f"nn.Dropout(p={float(p.get('p', 0.1))})"
    if cid == "dropout2d":
        return f"nn.Dropout2d(p={float(p.get('p', 0.1))})"
    if cid == "drop_path":
        helpers_needed.add("LayerLabDropPath")
        return f"LayerLabDropPath(drop_prob={float(p.get('drop_prob', 0.1))})"
    if cid == "alpha_dropout":
        return f"nn.AlphaDropout(p={float(p.get('p', 0.1))})"
    if cid == "gaussian_noise":
        helpers_needed.add("LayerLabGaussianNoise")
        return f"LayerLabGaussianNoise(std={float(p.get('std', 0.05))})"
    if cid in ("head_image_classification", "head_tabular_classification"):
        return f"nn.Linear({int(p.get('in_features', 256))}, {int(p.get('num_classes', 10))})"
    if cid == "head_text_classification":
        helpers_needed.add("LayerLabSequencePoolHead")
        return f"LayerLabSequencePoolHead({int(p.get('in_features', 256))}, {int(p.get('num_classes', 4))}, pooling={str(p.get('pooling', 'cls'))!r})"
    if cid == "head_tabular_regression":
        return f"nn.Linear({int(p.get('in_features', 64))}, {int(p.get('out_features', 1))})"
    if cid == "head_detection_box":
        out_ch = int(p.get("num_anchors", 9)) * (4 + int(p.get("num_classes", 20)))
        return f"nn.Conv2d({int(p.get('in_channels', 64))}, {out_ch}, kernel_size=1)"
    if cid == "head_segmentation_mask":
        return f"nn.Conv2d({int(p.get('in_channels', 64))}, {int(p.get('num_classes', 21))}, kernel_size=1)"
    return "nn.Identity()"


def _emit_forward_args(entry: dict[str, Any]) -> str:
    bindings = entry["in_bindings"]
    if not bindings:
        return "x"
    if len(bindings) == 1:
        return bindings[0]["source_var"]
    # Preserve deterministic port order matching helper signatures
    cid = entry["catalog_id"]
    if cid == "residual_add":
        main_v = next((b["source_var"] for b in bindings if b["port"] == "main"), bindings[0]["source_var"])
        skip_v = next((b["source_var"] for b in bindings if b["port"] == "skip"), bindings[1]["source_var"])
        return f"{main_v}, {skip_v}"
    if cid == "vae_reparameterize":
        mu_v = next((b["source_var"] for b in bindings if b["port"] == "in"), bindings[0]["source_var"])
        lv_v = next((b["source_var"] for b in bindings if b["port"] == "logvar"), bindings[1]["source_var"])
        return f"{mu_v}, {lv_v}"
    if cid in ("multihead_attention", "self_attention", "cross_attention", "flash_attention"):
        q_v = next((b["source_var"] for b in bindings if b["port"] == "query"), bindings[0]["source_var"])
        kv_v = next((b["source_var"] for b in bindings if b["port"] == "key_value"), bindings[1]["source_var"])
        return f"{q_v}, {kv_v}"
    return ", ".join(b["source_var"] for b in bindings)


def emit_pytorch_module(
    graph: dict[str, Any],
    task_card: dict[str, Any] | None = None,
    class_name: str = "LayerLabModel",
    project_name: str = "LayerLab Architecture",
    eval_res: dict[str, Any] | None = None,
    lora_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit deterministic, typed, LibCST-normalized PyTorch code + exact node line spans (FR-M06-08 PEFT aware)."""
    ir = build_typed_ir(graph, task_card, eval_res)
    helpers_needed: set[str] = set()
    init_lines: list[str] = []
    forward_lines: list[str] = []
    lora_on = bool(lora_config and lora_config.get("enabled"))
    lora_adapted_nodes: list[str] = []

    for entry in ir["nodes"]:
        note_comment = f"  # Note: {entry['notes'].splitlines()[0]}" if entry["notes"].strip() else ""
        if entry["rule_kind"] == "input_source":
            spec = entry["primary_output"]
            shape_str = format_shape(spec["dims"]) if spec else "?"
            layout = spec["layout"] if spec else "ANY"
            init_lines.append(f"        self.{entry['attr_name']} = nn.Identity(){note_comment}")
            forward_lines.append(
                f"        {entry['var_name']} = self.{entry['attr_name']}({entry['var_name']})  # [{entry['id']}] {layout} ({shape_str})"
            )
            continue

        if entry["catalog_id"] == "custom_module":
            op_name = entry["resolved_params"].get("op_name", "OpaqueOp")
            doc_hdr = entry["notes"].strip() or f"Opaque Custom Module {op_name}"
            init_lines.append(f"        # Custom / Opaque Module [{entry['id']}]: {op_name}")
            init_lines.append(f"        # Doc: {doc_hdr.splitlines()[0]}")

        expr, is_lora_adapted = _emit_init_expr(entry, helpers_needed, lora_config=lora_config)
        if is_lora_adapted:
            lora_adapted_nodes.append(entry["id"])
        init_lines.append(f"        self.{entry['attr_name']} = {expr}{note_comment}")
        is_head = str(entry["catalog_id"]).startswith("head_")
        if entry["frozen"] or (lora_on and not is_lora_adapted and not is_head):
            init_lines.append(f"        self.{entry['attr_name']}.requires_grad_(False)")

        args_str = _emit_forward_args(entry) if entry["in_bindings"] else (ir["inputs"][0]["arg_name"] if ir["inputs"] else "x")
        spec = entry["primary_output"]
        shape_str = format_shape(spec["dims"]) if spec else "?"
        forward_lines.append(
            f"        {entry['var_name']} = self.{entry['attr_name']}({args_str})  # [{entry['id']}] ({shape_str})"
        )

    helper_blocks = [_HELPER_DEFS[name] for name in sorted(helpers_needed)]
    input_args = ", ".join(f"{inp['arg_name']}: torch.Tensor" for inp in ir["inputs"]) or "x: torch.Tensor"
    if len(ir["outputs"]) <= 1:
        ret_type = "torch.Tensor"
        ret_expr = ir["outputs"][0]["var_name"] if ir["outputs"] else "x"
    else:
        ret_type = "tuple[torch.Tensor, ...]"
        ret_expr = "(" + ", ".join(o["var_name"] for o in ir["outputs"]) + ")"

    task_summary = f"Task: {task_card['task']} ({task_card['modality']})" if task_card else "Task: custom architecture"
    peft_note = (
        f"\n    LoRA Enabled: rank={lora_config.get('rank', 8)}, alpha={lora_config.get('alpha', 16.0)}, "
        f"targets={lora_config.get('target_modules', ['linear', 'attention'])} ({len(lora_adapted_nodes)} adapted layers)"
        if lora_on
        else ""
    )
    doc_lines = [
        f'    """{project_name} ({class_name}).',
        "",
        f"    {task_summary}",
        f"    Estimated Params: {ir['total_params']:,} | Estimated FLOPs: {ir['total_flops']:,}{peft_note}",
        '    Generated deterministically from LayerLab Typed IR v1.0.',
        '    """',
    ]

    parts: list[str] = [
        "from __future__ import annotations",
        "",
        "import torch",
        "import torch.nn as nn",
        "",
    ]
    if helper_blocks:
        parts.extend(helper_blocks)
        parts.append("")

    parts.append(f"class {class_name}(nn.Module):")
    parts.extend(doc_lines)
    parts.append("")
    parts.append("    def __init__(self) -> None:")
    parts.append("        super().__init__()")
    parts.extend(init_lines if init_lines else ["        pass"])
    parts.append("")
    parts.append(f"    def forward(self, {input_args}) -> {ret_type}:")
    parts.extend(forward_lines if forward_lines else ["        return x"])
    if forward_lines:
        parts.append(f"        return {ret_expr}")

    if lora_on:
        parts.extend([
            "",
            "    def merge_lora(self) -> None:",
            "        for m in self.modules():",
            "            if hasattr(m, 'merge') and callable(m.merge):",
            "                m.merge()",
            "",
            "    def unmerge_lora(self) -> None:",
            "        for m in self.modules():",
            "            if hasattr(m, 'unmerge') and callable(m.unmerge):",
            "                m.unmerge()",
            "",
            "    def get_lora_state_dict(self) -> dict[str, torch.Tensor]:",
            "        return {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items() if 'lora_' in k}",
        ])

    raw_code = "\n".join(parts) + "\n"
    # Normalize CST via LibCST for deterministic output (FR-M06-06)
    formatted_code = cst.parse_module(raw_code).code

    # Compute exact line spans after formatting for Code Panel highlight synchronization
    lines = formatted_code.splitlines()
    node_line_spans: dict[str, dict[str, Any]] = {}
    for entry in ir["nodes"]:
        attr_token = f"self.{entry['attr_name']} ="
        fwd_token = f"self.{entry['attr_name']}("
        init_line = next((idx + 1 for idx, ln in enumerate(lines) if attr_token in ln), None)
        fwd_line = next((idx + 1 for idx, ln in enumerate(lines) if fwd_token in ln and "=" in ln and idx + 1 != init_line), None)
        node_line_spans[entry["id"]] = {
            "attr_name": entry["attr_name"],
            "init_line": init_line,
            "forward_line": fwd_line,
            "pytorch_class": entry["pytorch_class"],
            "status": entry["status"],
        }

    return {
        "target": "pytorch",
        "class_name": class_name,
        "ir": ir,
        "code": formatted_code,
        "node_line_spans": node_line_spans,
        "lora_enabled": lora_on,
        "lora_adapted_nodes": lora_adapted_nodes,
    }


def emit_target_module(
    graph: dict[str, Any],
    target: str = "pytorch",
    task_card: dict[str, Any] | None = None,
    class_name: str = "LayerLabModel",
    project_name: str = "LayerLab Architecture",
    eval_res: dict[str, Any] | None = None,
    lora_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit deterministic module code for PyTorch, Keras Functional API, or Flax Linen (FR-M06-02/03/04)."""
    t = (target or "pytorch").lower()
    if t == "pytorch":
        return emit_pytorch_module(
            graph,
            task_card=task_card,
            class_name=class_name,
            project_name=project_name,
            eval_res=eval_res,
            lora_config=lora_config,
        )
    ir = build_typed_ir(graph, task_card, eval_res)
    if t == "keras":
        from .codegen_targets import emit_keras_module

        return emit_keras_module(ir, task_card=task_card, class_name=class_name, project_name=project_name)
    if t == "flax":
        from .codegen_targets import emit_flax_module

        return emit_flax_module(ir, task_card=task_card, class_name=class_name, project_name=project_name)
    raise ValueError(f"Unsupported codegen target: {target!r}. Supported: pytorch, keras, flax")


def _concrete_shape_tuple(dims: list[Any] | None, batch_size: int = 2) -> tuple[int, ...]:
    if not dims:
        return (batch_size, 3, 224, 224)
    out: list[int] = []
    for idx, d in enumerate(dims):
        iv = dim_as_int(d)
        if iv is not None and iv > 0:
            out.append(iv)
        elif idx == 0:
            out.append(batch_size)
        else:
            out.append(64)
    return tuple(out)


def emit_preprocess_module(
    dataset_draft: dict[str, Any] | None,
    task_card: dict[str, Any] | None,
    ir: dict[str, Any],
    preprocess_contract: dict[str, Any] | None = None,
) -> str:
    """Emit versioned preprocessing contract module preprocess.py (FR-M06-09 / FR-M10-12 / FR-M13-08)."""
    cc = preprocess_contract or {}
    modality = cc.get("modality") or (dataset_draft or {}).get("modality") or (task_card or {}).get("modality") or "image"
    task = cc.get("task") or (dataset_draft or {}).get("task") or (task_card or {}).get("task") or "image_classification"
    layout = cc.get("input_layout") or (dataset_draft or {}).get("input_layout") or (task_card or {}).get("locked_input_layout") or "NCHW"
    num_classes = int(cc.get("num_classes") or (task_card or {}).get("num_classes") or (dataset_draft or {}).get("num_classes") or 10)
    raw_shape = (task_card or {}).get("locked_input_shape") or (dataset_draft or {}).get("input_shape") or ["B", 3, 224, 224]

    sample_inputs: list[tuple[str, tuple[int, ...], str]] = []
    for inp in ir.get("inputs", []):
        spec = inp.get("spec")
        if spec:
            sample_inputs.append((inp["arg_name"], _concrete_shape_tuple(spec["dims"], batch_size=2), spec.get("dtype", "float32")))
    if not sample_inputs:
        fallback_dims = [2 if x == "B" else int(x) for x in raw_shape]
        sample_inputs.append(("x", tuple(fallback_dims), "float32"))

    spec_repr = repr([(name, shape, dt) for name, shape, dt in sample_inputs])
    vocab_hint = int(cc.get("vocab_size") or 30522)
    for n in ir.get("nodes", []):
        if n["catalog_id"] == "embedding":
            vocab_hint = int(n["resolved_params"].get("num_embeddings", vocab_hint))
            break

    default_h = int(sample_inputs[0][1][2]) if len(sample_inputs[0][1]) == 4 else 48
    default_w = int(sample_inputs[0][1][3]) if len(sample_inputs[0][1]) == 4 else 48
    target_size = tuple(int(v) for v in (cc.get("target_size") or ([default_h, default_w] if modality == "image" else [int(sample_inputs[0][1][-1])])))
    resize_mode = str(cc.get("resize_mode") or "resize")
    mean_tuple = tuple(float(v) for v in (cc.get("mean") or (0.485, 0.456, 0.406)))
    std_tuple = tuple(float(v) for v in (cc.get("std") or (0.229, 0.224, 0.225)))
    max_length = int(cc.get("max_length") or (sample_inputs[0][1][1] if modality == "text" and len(sample_inputs[0][1]) >= 2 else 64))
    audio_sample_rate = int(cc.get("audio_sample_rate") or 16000)
    n_fft = int(cc.get("n_fft") or 400)
    hop_length = int(cc.get("hop_length") or 160)
    n_mels = int(cc.get("n_mels") or 64)
    token_to_id = dict(cc.get("token_to_id") or {"<pad>": 0, "<unk>": 1})
    class_names = list(cc.get("class_names") or (dataset_draft or {}).get("class_names") or [f"class_{i}" for i in range(num_classes)])
    feature_names = list(cc.get("feature_names") or [])
    feature_means = list(cc.get("feature_means") or [])
    feature_stds = list(cc.get("feature_stds") or [])

    src = f'''from __future__ import annotations

from dataclasses import dataclass, field
import io
import re
from pathlib import Path
import zlib
import torch


@dataclass(frozen=True)
class PreprocessConfig:
    """Versioned preprocessing contract shared by validation, training, Test Bench, and export."""

    task: str = {task!r}
    modality: str = {modality!r}
    input_layout: str = {layout!r}
    num_classes: int = {num_classes}
    class_names: tuple[str, ...] = {tuple(class_names)!r}
    target_size: tuple[int, ...] = {target_size!r}
    resize_mode: str = {resize_mode!r}
    mean: tuple[float, ...] = {mean_tuple!r}
    std: tuple[float, ...] = {std_tuple!r}
    max_length: int = {max_length}
    audio_sample_rate: int = {audio_sample_rate}
    n_fft: int = {n_fft}
    hop_length: int = {hop_length}
    n_mels: int = {n_mels}
    vocab_size: int = {vocab_hint}
    token_to_id: dict[str, int] = field(default_factory=lambda: {token_to_id!r})
    feature_names: tuple[str, ...] = {tuple(feature_names)!r}
    feature_means: tuple[float, ...] = {tuple(feature_means)!r}
    feature_stds: tuple[float, ...] = {tuple(feature_stds)!r}


INPUT_SPECS: list[tuple[str, tuple[int, ...], str]] = {spec_repr}


def preprocess_tensor(tensor: torch.Tensor, config: PreprocessConfig = PreprocessConfig()) -> torch.Tensor:
    """Normalize floating image tensors cleanly without mutating integer token inputs."""
    if not tensor.is_floating_point():
        return tensor
    if tensor.ndim == 4 and tensor.size(1) == 3 and config.modality == "image" and len(config.mean) >= 3:
        mean = torch.tensor(config.mean[:3], device=tensor.device, dtype=tensor.dtype).view(1, 3, 1, 1)
        std = torch.tensor(config.std[:3], device=tensor.device, dtype=tensor.dtype).view(1, 3, 1, 1)
        return (tensor - mean) / std
    return tensor


def load_image_tensor(source: str | Path | bytes, config: PreprocessConfig = PreprocessConfig()) -> torch.Tensor:
    """Decode raw image bytes or file path into normalized CHW float32 tensor."""
    from PIL import Image, ImageOps

    raw = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    h = config.target_size[0] if len(config.target_size) >= 2 else INPUT_SPECS[0][1][2]
    w = config.target_size[1] if len(config.target_size) >= 2 else INPUT_SPECS[0][1][3]
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        if config.resize_mode == "letterbox":
            rgb = ImageOps.pad(rgb, (w, h), color=(0, 0, 0))
        else:
            rgb = rgb.resize((w, h), Image.Resampling.BILINEAR)
        raw_bytes = rgb.tobytes()
    t = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8).reshape(h, w, 3).permute(2, 0, 1).float() / 255.0
    if len(config.mean) >= 3:
        mean = torch.tensor(config.mean[:3], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(config.std[:3], dtype=torch.float32).view(3, 1, 1)
        t = (t - mean) / std
    return t


def encode_text_ids(text: str, config: PreprocessConfig = PreprocessConfig()) -> torch.Tensor:
    """Tokenize and encode text sequence into fixed int64 tensor matching max_length and vocab_size."""
    seq_len = INPUT_SPECS[0][1][1] if len(INPUT_SPECS[0][1]) >= 2 else config.max_length
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    ids = []
    vocab_cap = max(config.vocab_size, 4)
    for tok in tokens[:seq_len]:
        if tok in config.token_to_id:
            ids.append(min(config.token_to_id[tok], vocab_cap - 1))
        else:
            ids.append(2 + (zlib.crc32(tok.encode("utf-8")) % max(vocab_cap - 2, 1)))
    if len(ids) < seq_len:
        ids.extend([0] * (seq_len - len(ids)))
    return torch.tensor(ids, dtype=torch.int64)


def encode_tabular_row(values: list[float], config: PreprocessConfig = PreprocessConfig()) -> torch.Tensor:
    """Standardize tabular numeric feature vector using training-split statistics."""
    dim = INPUT_SPECS[0][1][1] if len(INPUT_SPECS[0][1]) >= 2 else len(values)
    vec = [float(values[i]) if i < len(values) else 0.0 for i in range(dim)]
    out = []
    for i, val in enumerate(vec):
        m = config.feature_means[i] if i < len(config.feature_means) else 0.0
        s = config.feature_stds[i] if i < len(config.feature_stds) else 1.0
        out.append((val - m) / (s if abs(s) > 1e-8 else 1.0))
    return torch.tensor(out, dtype=torch.float32)


def encode_timeseries_seq(seq: list[list[float]], config: PreprocessConfig = PreprocessConfig()) -> torch.Tensor:
    """Encode fixed [T, D] time-series window using training-split standardization."""
    t_len = INPUT_SPECS[0][1][1] if len(INPUT_SPECS[0][1]) >= 2 else max(len(seq), 1)
    d_dim = INPUT_SPECS[0][1][2] if len(INPUT_SPECS[0][1]) >= 3 else (len(seq[0]) if seq else 1)
    rows = []
    for t in range(t_len):
        raw_row = seq[t] if t < len(seq) else (seq[-1] if seq else [0.0] * d_dim)
        row_out = []
        for j in range(d_dim):
            val = float(raw_row[j]) if j < len(raw_row) else 0.0
            m = config.feature_means[j] if j < len(config.feature_means) else 0.0
            s = config.feature_stds[j] if j < len(config.feature_stds) else 1.0
            row_out.append((val - m) / (s if abs(s) > 1e-8 else 1.0))
        rows.append(row_out)
    return torch.tensor(rows, dtype=torch.float32)


def load_audio_tensor(source: str | Path | None, config: PreprocessConfig = PreprocessConfig()) -> torch.Tensor:
    """Decode WAV PCM audio file into normalized [1, L] float32 waveform tensor."""
    import wave as _wave

    target_len = INPUT_SPECS[0][1][2] if len(INPUT_SPECS[0][1]) >= 3 else max(config.max_length, 1024)
    if source and Path(source).exists() and Path(source).suffix.lower() == ".wav":
        with _wave.open(str(source), "rb") as wf:
            frames = wf.readframes(min(wf.getnframes(), target_len * 2))
            sampwidth = wf.getsampwidth()
            nch = max(wf.getnchannels(), 1)
        if sampwidth == 2 and frames:
            arr = torch.frombuffer(bytearray(frames), dtype=torch.int16).float() / 32768.0
            if nch > 1:
                arr = arr.view(-1, nch).mean(dim=1)
        else:
            arr = torch.zeros(target_len, dtype=torch.float32)
    else:
        arr = torch.zeros(target_len, dtype=torch.float32)
    if arr.numel() >= target_len:
        arr = arr[:target_len]
    else:
        arr = torch.cat([arr, torch.zeros(target_len - arr.numel(), dtype=torch.float32)])
    return arr.unsqueeze(0)


def load_mask_tensor(item: dict, config: PreprocessConfig = PreprocessConfig()) -> torch.Tensor:
    """Load integer segmentation mask PNG/polygons matching target_size [H, W]."""
    from PIL import Image, ImageDraw

    h = config.target_size[0] if len(config.target_size) >= 2 else INPUT_SPECS[0][1][2]
    w = config.target_size[1] if len(config.target_size) >= 2 else INPUT_SPECS[0][1][3]
    mp = item.get("mask_path")
    if mp and Path(mp).exists():
        with Image.open(mp) as m_im:
            gray = m_im.convert("L").resize((w, h), Image.Resampling.NEAREST)
            arr = torch.frombuffer(bytearray(gray.tobytes()), dtype=torch.uint8).reshape(h, w).long()
            if arr.max().item() > config.num_classes and set(arr.unique().tolist()).issubset({{0, 255}}):
                arr = (arr > 0).long()
            return arr.clamp(0, max(config.num_classes - 1, 0))
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    orig_w = float(item.get("width") or w)
    orig_h = float(item.get("height") or h)
    for poly_rec in item.get("polygons") or []:
        cid = max(1, min(int(poly_rec.get("class_idx", 1)), max(config.num_classes - 1, 1)))
        if "norm_polygon" in poly_rec:
            pts = poly_rec["norm_polygon"]
            coords = [(pts[i] * w, pts[i + 1] * h) for i in range(0, len(pts) - 1, 2)]
            if len(coords) >= 3:
                draw.polygon(coords, fill=cid)
        else:
            for seg in poly_rec.get("polygons") or []:
                if isinstance(seg, list) and len(seg) >= 6:
                    coords = [(seg[i] * w / max(orig_w, 1.0), seg[i + 1] * h / max(orig_h, 1.0)) for i in range(0, len(seg) - 1, 2)]
                    if len(coords) >= 3:
                        draw.polygon(coords, fill=cid)
    return torch.frombuffer(bytearray(mask.tobytes()), dtype=torch.uint8).reshape(h, w).long()


def encode_manifest_item(item: dict, config: PreprocessConfig = PreprocessConfig()) -> torch.Tensor:
    """Convert one dataset manifest item into a single sample tensor."""
    if config.modality in ("image", "multimodal") and (item.get("abs_path") or item.get("bytes")):
        src = item.get("abs_path") or item.get("bytes") or item.get("rel_path")
        return load_image_tensor(src, config)
    if config.modality == "audio":
        return load_audio_tensor(item.get("abs_path"), config)
    if config.task.startswith("time_series") and item.get("sequence"):
        return encode_timeseries_seq(item["sequence"], config)
    if config.modality == "text":
        return encode_text_ids(str(item.get("text", "")), config)
    return encode_tabular_row(list(item.get("features", [])), config)


def collate_manifest_batch(items: list[dict], config: PreprocessConfig = PreprocessConfig()) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Collate dataset manifest records into model keyword inputs and targets across all tasks."""
    in_name = INPUT_SPECS[0][0]
    if len(INPUT_SPECS[0][1]) == 2 and config.modality == "multimodal" and items and items[0].get("features") is not None:
        xs = torch.stack([encode_tabular_row(list(it.get("features", [])), config) for it in items], dim=0)
    else:
        xs = torch.stack([encode_manifest_item(it, config) for it in items], dim=0)
    feed = {{in_name: xs}}
    if len(INPUT_SPECS) > 1:
        for extra_name, extra_shape, extra_dtype in INPUT_SPECS[1:]:
            if len(extra_shape) == 2 and extra_dtype == "int64":
                feed[extra_name] = torch.stack([encode_text_ids(str(it.get("text", "")), config) for it in items], dim=0)
            elif len(extra_shape) == 2:
                feed[extra_name] = torch.stack([encode_tabular_row(list(it.get("features", [])), config) for it in items], dim=0)
    if config.task == "semantic_segmentation":
        ys = torch.stack([load_mask_tensor(it, config) for it in items], dim=0)
    elif config.task == "object_detection":
        max_b = 8
        box_tensors = []
        for it in items:
            raw_b = list(it.get("boxes") or [])[:max_b]
            padded = raw_b + [[0.0, 0.0, 0.0, 0.0, 0.0]] * (max_b - len(raw_b))
            box_tensors.append(torch.tensor(padded, dtype=torch.float32))
        ys = torch.stack(box_tensors, dim=0)
    elif "regression" in config.task:
        ys = torch.tensor([[float(it.get("label_idx", it.get("label", 0.0)))] for it in items], dtype=torch.float32)
    else:
        ys = torch.tensor([int(it.get("label_idx", 0)) for it in items], dtype=torch.int64)
    return feed, ys


def make_synthetic_batch(
    batch_size: int = 2,
    seed: int = 42,
    config: PreprocessConfig = PreprocessConfig(),
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Generate deterministic seeded tensors matching INPUT_SPECS and Task Card targets."""
    gen = torch.Generator().manual_seed(seed)
    inputs: dict[str, torch.Tensor] = {{}}
    for name, shape, dtype in INPUT_SPECS:
        sized = (batch_size, *shape[1:])
        if dtype == "int64":
            inputs[name] = torch.randint(0, max(config.vocab_size, 2), sized, generator=gen, dtype=torch.int64)
        else:
            raw = torch.randn(sized, generator=gen, dtype=torch.float32)
            inputs[name] = preprocess_tensor(raw, config) if config.modality != "image" else raw
    if "regression" in config.task:
        targets = torch.randn((batch_size, max(config.num_classes, 1)), generator=gen, dtype=torch.float32)
    else:
        targets = torch.randint(0, max(config.num_classes, 2), (batch_size,), generator=gen, dtype=torch.int64)
    return inputs, targets
'''
    return cst.parse_module(src).code


def emit_train_module(task_card: dict[str, Any] | None, ir: dict[str, Any]) -> str:
    """Emit runnable training harness train.py aligned to model.py and preprocess.py (FR-M06-09)."""
    task = (task_card or {}).get("task", "image_classification")
    is_reg = "regression" in task
    is_seg = task == "semantic_segmentation"
    is_det = task == "object_detection"

    if is_reg:
        loss_block = """    criterion = nn.MSELoss()
    loss = criterion(logits, targets)"""
    elif is_seg or is_det:
        loss_block = """    loss = (logits ** 2).mean()"""
    else:
        loss_block = """    criterion = nn.CrossEntropyLoss()
    loss = criterion(logits, targets)"""

    src = f'''from __future__ import annotations

import torch
import torch.nn as nn

from model import LayerLabModel
from preprocess import PreprocessConfig, make_synthetic_batch


def run_training_step(seed: int = 42, lr: float = 1e-3, batch_size: int = 2) -> float:
    """Execute one deterministic training step to verify forward/loss/backward end-to-end."""
    torch.manual_seed(seed)
    config = PreprocessConfig()
    model = LayerLabModel()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr) if any(p.requires_grad for p in model.parameters()) else None

    inputs, targets = make_synthetic_batch(batch_size=batch_size, seed=seed, config=config)
    outputs = model(**inputs)
    logits = outputs[0] if isinstance(outputs, tuple) else outputs
{loss_block}

    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite training loss observed: {{loss.item()}}")

    if optimizer is not None:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return float(loss.detach().cpu().item())


if __name__ == "__main__":
    step_loss = run_training_step()
    print(f"LayerLab smoke training step passed | loss={{step_loss:.6f}}")
'''
    return cst.parse_module(src).code


def compute_unified_diff(prev_code: str, next_code: str, fromfile: str = "snapshot/model.py", tofile: str = "current/model.py") -> str:
    """Produce unified line diff for synced Code/Diff viewer."""
    lines = list(
        difflib.unified_diff(
            prev_code.splitlines(keepends=True),
            next_code.splitlines(keepends=True),
            fromfile=fromfile,
            tofile=tofile,
        )
    )
    return "".join(lines)
