"""Julia-2 (Supersonic Labs, Apache-2.0) -> weight-free ONNX graph, text part only.

    uv run python -m export_julia.julia2 export --weights <snapshot of SupersonicLabs/Julia-2> --out ./out

The network is a Qwen3.5-style hybrid: 24 causal layers, 18 of them Gated DeltaNet linear attention (a recurrence over the tokens) and
every fourth full attention. `Julia2Scores` is written for export from the published runtime (runtime/julia2/trunk.py) and keeps the
checkpoint's parameter names; tests/test_julia2.py compares it with that runtime. Vision and audio towers are left out.

Graph contract: the one of the other local models, so nothing in the extension's batching changes.

    input_ids [B, T], attention_mask [B, T], marker_pos [B, M], marker_mask [B, M], qtype [B]  ->  scores [B, M]

Julia-2 answers at the last token of its prompt: option m is column m of one 255-wide read-out there. So every marker of a row points at
that token and marker m reads column m. The network is causal and rows are padded on the right, so padding cannot reach the answer:
attention_mask and qtype (which is words in the prompt) are inputs only for the contract.

The recurrence is the model-local function `anofox.GatedDeltaRule` (gated_delta_rule.py in anofox-ggml-adapter, the same file): ONNX
Runtime runs its Scan body, the extension's engine runs ggml's own kernel."""
from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import weight_free as wf
from .export import TENSOR_MAP

REPO, REVISION = "SupersonicLabs/Julia-2", "b3e610b47d140cc4fcbd00d7b58b86184a13bcff"
OPSET = 18
CODES = 255
ADAPTER = Path(__file__).resolve().parents[4] / "vendor" / "anofox-ggml-adapter" / "tools" / "ggml_parity" / "gated_delta_rule.py"

TINY = dict(vocab_size=1000, hidden_size=32, intermediate_size=48, rms_norm_eps=1e-6, layer_types=["linear_attention", "full_attention"],
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
            linear_value_head_dim=16, linear_conv_kernel_dim=4, rope_parameters=dict(rope_theta=1e7, partial_rotary_factor=0.5))


def gated_delta_function():
    spec = importlib.util.spec_from_file_location("gated_delta_rule", ADAPTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.function(OPSET)


class _Weight(nn.Module):
    """A lone `weight`, so a norm keeps its checkpoint name."""

    def __init__(self, n):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n))


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _exporting():
    return torch.onnx.is_in_onnx_export() or torch.compiler.is_exporting()


def _softplus(x):
    """PyTorch exports softplus with a Where for large inputs, which the engine would run on the host in every layer."""
    return torch.onnx.ops.symbolic("Softplus", (x,), dtype=x.dtype, shape=x.shape) if _exporting() else F.softplus(x)


def _recurrence(q, k, v, g, beta):
    """The recurrence of GatedDeltaRule token by token: the eager value. Export replaces the call by the custom node."""
    if _exporting():
        return torch.onnx.ops.symbolic("anofox::GatedDeltaRule", (q, k, v, g, beta), dtype=torch.float32, shape=v.shape)
    d = v.shape[-1]
    state, out = torch.zeros(*v.shape[:1], v.shape[2], d, d), []
    for t in range(v.shape[1]):
        kt = k[:, t]
        state = state * g[:, t].exp().unsqueeze(-1)
        state = state + kt.unsqueeze(-1) @ ((v[:, t] - (kt.unsqueeze(-2) @ state).squeeze(-2)) * beta[:, t]).unsqueeze(-2)
        out.append((q[:, t].unsqueeze(-2) @ state).squeeze(-2))
    return torch.stack(out, 1) / d ** 0.5


class LinearAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads, self.key, self.value = c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"]
        assert c["linear_num_key_heads"] == self.heads and self.key == self.value
        self.kernel, self.eps = c["linear_conv_kernel_dim"], c["rms_norm_eps"]
        width, inner = c["hidden_size"], self.heads * self.key
        self.in_proj_qkv, self.in_proj_z = nn.Linear(width, 3 * inner, bias=False), nn.Linear(width, inner, bias=False)
        self.in_proj_b, self.in_proj_a = nn.Linear(width, self.heads, bias=False), nn.Linear(width, self.heads, bias=False)
        self.conv1d = nn.Conv1d(3 * inner, 3 * inner, self.kernel, groups=3 * inner, bias=False)
        self.dt_bias, self.A_log = nn.Parameter(torch.zeros(self.heads)), nn.Parameter(torch.zeros(self.heads))
        self.norm, self.out_proj = _Weight(self.value), nn.Linear(inner, width, bias=False)

    def forward(self, x):
        b, t = x.shape[0], x.shape[1]
        qkv = self.in_proj_qkv(x)
        # the causal depthwise convolution as its definition: kernel_size shifted copies, so no Conv op and no padding mode
        padded = torch.cat((torch.zeros_like(qkv[:, :1]).expand(-1, self.kernel - 1, -1), qkv), dim=1)
        mixed = sum(padded[:, j:t + j] * self.conv1d.weight[:, 0, j] for j in range(self.kernel))
        q, k, v = (p.unflatten(-1, (self.heads, self.key)) for p in F.silu(mixed).chunk(3, dim=-1))
        q, k = (p / ((p * p).sum(-1, keepdim=True) + 1e-6).sqrt() for p in (q, k))          # a division: Reciprocal runs on the host
        beta = torch.sigmoid(self.in_proj_b(x)).unsqueeze(-1)
        decay = (-self.A_log.exp() * _softplus(self.in_proj_a(x) + self.dt_bias)).unsqueeze(-1)
        out = rms(_recurrence(q, k, v, decay, beta), self.eps) * self.norm.weight
        return self.out_proj((out * F.silu(self.in_proj_z(x)).unflatten(-1, (self.heads, self.value))).flatten(2))


class FullAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads, self.kv, self.dim, self.eps = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["rms_norm_eps"]
        width = c["hidden_size"]
        self.q_proj = nn.Linear(width, 2 * self.heads * self.dim, bias=False)               # the query and an output gate
        self.k_proj, self.v_proj = nn.Linear(width, self.kv * self.dim, bias=False), nn.Linear(width, self.kv * self.dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.dim, width, bias=False)
        self.q_norm, self.k_norm = _Weight(self.dim), _Weight(self.dim)

    def forward(self, x, cos, sin, causal):
        q, gate = self.q_proj(x).unflatten(-1, (self.heads, 2 * self.dim)).chunk(2, dim=-1)
        k, v = (p(x).unflatten(-1, (self.kv, self.dim)) for p in (self.k_proj, self.v_proj))
        q, k = (rms(p, self.eps) * (1 + n.weight) for p, n in ((q, self.q_norm), (k, self.k_norm)))
        q, k, v = (p.transpose(1, 2) for p in (q, k, v))
        n = cos.shape[-1]

        def rotate(p):
            head, tail = p[..., :n], p[..., n:]
            a, b = head.chunk(2, dim=-1)
            return torch.cat((head * cos + torch.cat((-b, a), dim=-1) * sin, tail), dim=-1)

        q, k = rotate(q), rotate(k)
        k, v = (p.unsqueeze(2).expand(-1, -1, self.heads // self.kv, -1, -1).flatten(1, 2) for p in (k, v))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal).transpose(1, 2)
        return self.o_proj((out * torch.sigmoid(gate)).flatten(2))


class Mlp(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj, self.up_proj = (nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False) for _ in range(2))
        self.down_proj = nn.Linear(c["intermediate_size"], c["hidden_size"], bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c, kind):
        super().__init__()
        if kind == "linear_attention":
            self.linear_attn = LinearAttention(c)
        else:
            self.self_attn = FullAttention(c)
        self.full, self.mlp, self.eps = kind != "linear_attention", Mlp(c), c["rms_norm_eps"]
        self.input_layernorm, self.post_attention_layernorm = _Weight(c["hidden_size"]), _Weight(c["hidden_size"])

    def forward(self, x, cos, sin, causal):
        h = rms(x, self.eps) * (1 + self.input_layernorm.weight)
        x = x + (self.self_attn(h, cos, sin, causal) if self.full else self.linear_attn(h))
        return x + self.mlp(rms(x, self.eps) * (1 + self.post_attention_layernorm.weight))


class Julia2Scores(nn.Module):
    def __init__(self, c, codes=CODES):
        super().__init__()
        self.trunk = nn.Module()
        lm = self.trunk.language_model = nn.Module()
        lm.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        lm.layers = nn.ModuleList(Layer(c, kind) for kind in c["layer_types"])
        lm.norm = _Weight(c["hidden_size"])
        self.readout = nn.Linear(c["hidden_size"], codes)
        rope = c["rope_parameters"]
        self.rotary, self.theta, self.eps = int(c["head_dim"] * rope["partial_rotary_factor"]), rope["rope_theta"], c["rms_norm_eps"]

    def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype):
        lm, t = self.trunk.language_model, input_ids.shape[1]
        position = torch.arange(t, device=input_ids.device)
        inverse = 1.0 / (self.theta ** (torch.arange(0, self.rotary, 2, dtype=torch.float32) / self.rotary))
        angles = position.float().unsqueeze(-1) * inverse
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin, causal = angles.cos(), angles.sin(), position.unsqueeze(0) <= position.unsqueeze(-1)
        x = lm.embed_tokens(input_ids)
        for layer in lm.layers:
            x = layer(x, cos, sin, causal)
        x = rms(x, self.eps) * (1 + lm.norm.weight)
        at = x.gather(1, marker_pos.unsqueeze(-1).expand(-1, -1, x.shape[-1]))               # [B, M, hidden]
        m = marker_pos.shape[1]
        scores = (at * self.readout.weight[:m]).sum(dim=-1) + self.readout.bias[:m]
        # attention_mask and qtype stay graph inputs: `* 0` keeps them in the traced graph
        unused = (attention_mask.sum() + qtype.sum()).to(scores.dtype) * 0.0
        return torch.where(marker_mask, scores, torch.full_like(scores, TENSOR_MAP["masked_fill"])) + unused


def load(snapshot: Path) -> Julia2Scores:
    from safetensors import safe_open

    model = Julia2Scores(json.loads((snapshot / "trunk" / "config.json").read_text())["text_config"]).eval()
    with safe_open(str(snapshot / "model.safetensors"), "pt") as f:
        state = {k: f.get_tensor(k).float() for k in f.keys() if k.startswith(("trunk.language_model.", "readout."))}
    model.load_state_dict(state, strict=True, assign=True)
    return model


def tiny(seed=0) -> Julia2Scores:
    torch.manual_seed(seed)
    model = Julia2Scores(TINY).eval()
    with torch.no_grad():
        for p in model.parameters():
            if torch.count_nonzero(p) == 0:
                p.normal_(std=0.3)
    return model


def example(b=2, t=9, m=3, vocab=1000):
    g = torch.Generator().manual_seed(0)
    last = torch.tensor([[t - 1], [t - 3]])[:b].expand(-1, m)
    return (torch.randint(0, vocab, (b, t), generator=g), torch.ones(b, t, dtype=torch.long), last.clone(),
            torch.ones(b, m, dtype=torch.bool), torch.zeros(b, dtype=torch.long))


def export_full(model: Julia2Scores, path: Path) -> None:
    """The graph with its weights, in the checkpoint's parameter names, with the GatedDeltaRule function attached."""
    dim = torch.export.Dim.AUTO
    with torch.no_grad():
        torch.onnx.export(model, example(vocab=model.trunk.language_model.embed_tokens.num_embeddings), str(path), dynamo=True, opset_version=OPSET,
                          input_names=TENSOR_MAP["inputs"], output_names=["scores"], external_data=True, optimize=False,
                          dynamic_shapes=({0: dim, 1: dim}, {0: dim, 1: dim}, {0: dim, 1: dim}, {0: dim, 1: dim}, {0: dim}))
    proto = onnx.load(str(path), load_external_data=False)
    proto.functions.append(gated_delta_function())
    if not any(o.domain == "anofox" for o in proto.opset_import):
        proto.opset_import.append(onnx.helper.make_opsetid("anofox", 1))
    onnx.save(proto, str(path))


def export_weight_free(model: Julia2Scores, out: Path, arch="julia-2") -> dict:
    """graph_<arch>.onnx and tensor_map_<arch>.json. The parameters carry the checkpoint's names, so the map is the identity."""
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    graph = out / f"graph_{arch}.onnx"
    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp) / "full.onnx"
        export_full(model, full)
        tmap = wf.postprocess(full, state, graph)
    wf.assert_weight_free(graph, tmap)
    missing = sorted(set(state) - set(tmap["initializers"].values()))
    if missing:
        raise RuntimeError(f"checkpoint tensors the graph does not use: {missing[:5]}")
    wf.write_tensor_map(out / f"tensor_map_{arch}.json", tmap, arch=arch, encoder={"hidden_size": model.readout.in_features}, opset=OPSET,
                        checkpoint_keys=len(state))
    return {"graph_bytes": graph.stat().st_size, "mapped": len(tmap["initializers"]), "inline": tmap["unmatched_small"], "map": tmap}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m export_julia.julia2")
    ap.add_argument("cmd", choices=["export"])
    ap.add_argument("--weights", required=True, type=Path, help=f"a snapshot of {REPO} @ {REVISION}")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    report = export_weight_free(load(args.weights), args.out)
    print({k: v for k, v in report.items() if k != "map"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
