"""Fixtures of the oQ3e kernel tests (D-025): real tensors of the checkpoint, cut small, and the
expected results computed with MLX's own `mx.dequantize` followed by a float product.

    python -I tools/make_oq_fixtures.py \
        <oq3e_dir> <out_dir>      # out_dir = tests/fixtures

Writes `<out_dir>/oq3e_proj/{model,expected}.safetensors + config.json` (8-bit projections and
embedding, 6-bit head, real dimensions) and `<out_dir>/oq3e_experts/...` (affine 3-bit experts of
layer 0 cut to hidden 256 / intermediate 128, eight experts the router is forced to pick). Only
the tensors named are evaluated (`mx.load` is lazy). Seeded: the output is reproducible.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

OQ, OUT = Path(sys.argv[1]), Path(sys.argv[2])
weight_map = json.loads((OQ / "model.safetensors.index.json").read_text())["weight_map"]
_shards = {}


def oq(name):
    shard = weight_map[name]
    if shard not in _shards:
        _shards[shard] = mx.load(str(OQ / shard))
    return _shards[shard][name]


def bf16(a):
    return mx.array(np.asarray(a, dtype=np.float32)).astype(mx.bfloat16).astype(mx.float32)


def f64(a):
    return np.asarray(a.astype(mx.float32), dtype=np.float64)


def deq(w, s, b, bits):
    return f64(mx.dequantize(w, s, b, group_size=64, bits=bits, mode="affine"))


def rel(a):
    return np.asarray(a, dtype=np.float32)


rng = np.random.default_rng(809)


def activations(*shape, scale=1.0):
    """BF16-valued activations (what the kernels are fed)."""
    return np.asarray(bf16(rng.standard_normal(shape) * scale), dtype=np.float32)


def quantised_rows(base, first, rows, bits_name):
    return {
        part: oq(f"{base}.{part}")[first : first + rows] for part in ("weight", "scales", "biases")
    }


def save_config(directory, edit):
    config = json.loads((OQ / "config.json").read_text())
    edit(config)
    (directory / "config.json").write_text(json.dumps(config, indent=1))


def projections():
    directory = OUT / "oq3e_proj"
    directory.mkdir(parents=True, exist_ok=True)
    lm = "language_model.model.layers.0.self_attn"
    in_proj = "model.layers.0.attn.in_proj"
    tensors, expected = {}, {}

    q = quantised_rows(in_proj, 0, 61, 8)          # q rows of the merged matrix
    k = quantised_rows(in_proj, 3072, 40, 8)       # k rows
    o = quantised_rows("model.layers.0.attn.o_proj", 0, 64, 8)
    embed = quantised_rows("model.embed", 0, 160, 8)
    head = quantised_rows("lm_head", 0, 96, 6)
    for prefix, parts in ((f"{lm}.q_proj", q), (f"{lm}.k_proj", k), (f"{lm}.o_proj", o),
                          ("language_model.model.embed_tokens", embed), ("language_model.lm_head", head)):
        for part, array in parts.items():
            tensors[f"{prefix}.{part}"] = array
    tensors["language_model.model.embed_norm.weight"] = oq("model.embed_norm.weight")
    mx.save_safetensors(str(directory / "model.safetensors"), tensors)

    def matrix(parts, bits):
        return deq(parts["weight"], parts["scales"], parts["biases"], bits)

    wq, wk, wo = matrix(q, 8), matrix(k, 8), matrix(o, 8)
    x = activations(2304)
    expected["x"] = x
    expected["q_out"] = rel(bf16(wq @ x))
    expected["k_out"] = rel(bf16(wk @ x))
    xo = activations(3072)
    expected["x_o"] = xo
    expected["o_out"] = rel(bf16(wo @ xo))
    tokens = 37
    xg = activations(tokens, 2304)
    expected["x_gemm"] = xg
    expected["gemm_out"] = rel(bf16(np.concatenate([xg @ wq.T, xg @ wk.T], axis=1)))

    ids = np.array([0, 7, 159, 63], dtype=np.int32)
    idx = mx.array(ids)
    rows = mx.dequantize(embed["weight"][idx], embed["scales"][idx], embed["biases"][idx],
                         group_size=64, bits=8, mode="affine")
    normed = mx.fast.rms_norm(rows, oq("model.embed_norm.weight"), 1e-6)
    expected["token_ids"] = ids.astype(np.float32)
    expected["embed_out"] = np.asarray(normed.astype(mx.float32), dtype=np.float32)

    wh = matrix(head, 6)
    h = activations(2304)
    logits = 30.0 * np.tanh((wh @ h) / 30.0)
    expected["h"] = h
    expected["logits"] = logits.astype(np.float32)
    expected["top"] = np.array([int(np.argmax(logits))], dtype=np.float32)
    mx.save_safetensors(str(directory / "expected.safetensors"), {n: mx.array(a) for n, a in expected.items()})

    def edit(config):
        config["text_config"]["unpadded_vocab_size"] = 96
        table = {"group_size": 64, "bits": 8, "mode": "affine"}
        for name in (f"{lm}.q_proj", f"{lm}.k_proj", f"{lm}.o_proj", "language_model.model.embed_tokens"):
            table[name] = {"group_size": 64, "bits": 8, "mode": "affine"}
        table["language_model.lm_head"] = {"group_size": 64, "bits": 6, "mode": "affine"}
        config["quantization"] = table
        config.pop("quantization_config", None)

    save_config(directory, edit)


def experts():
    directory = OUT / "oq3e_experts"
    directory.mkdir(parents=True, exist_ok=True)
    hidden, inter, n_experts, tokens = 256, 128, 8, 45
    # Real tensors of layer 0 cut to the first 8 experts, the first 128 (gate, up) row pairs of
    # w13 (rows are interleaved, so the first 256 rows) and the first 256 inputs; w2 cut to its
    # first 256 outputs and 128 inputs. A row is a bit stream, so a column window is a prefix.
    w13 = {p: oq(f"model.layers.0.mlp.experts.w13.{p}") for p in ("weight", "scales", "biases")}
    w2 = {p: oq(f"model.layers.0.mlp.experts.w2.{p}") for p in ("weight", "scales", "biases")}
    cut13 = {"weight": w13["weight"][:n_experts, : 2 * inter, : hidden * 3 // 32],
             "scales": w13["scales"][:n_experts, : 2 * inter, : hidden // 64],
             "biases": w13["biases"][:n_experts, : 2 * inter, : hidden // 64]}
    cut2 = {"weight": w2["weight"][:n_experts, :hidden, : inter * 3 // 32],
            "scales": w2["scales"][:n_experts, :hidden, : inter // 64],
            "biases": w2["biases"][:n_experts, :hidden, : inter // 64]}
    router_w = bf16(np.asarray(oq("model.layers.0.mlp.router_weight")[:, :hidden], dtype=np.float32))
    bias = np.zeros(128, dtype=np.float32)
    bias[:n_experts] = 100.0   # the router can only pick the eight experts that are in the file
    tensors = {f"model.layers.0.mlp.experts.w13.{p}": a for p, a in cut13.items()}
    tensors.update({f"model.layers.0.mlp.experts.w2.{p}": a for p, a in cut2.items()})
    tensors["language_model.model.layers.0.mlp.gate_weight"] = router_w.astype(mx.bfloat16)
    tensors["language_model.model.layers.0.mlp.e_score_correction_bias"] = mx.array(bias)
    tensors["language_model.model.layers.0.mlp_sconv.conv.weight"] = oq("model.layers.0.mlp_conv")[:hidden].reshape(hidden, 4, 1)
    mx.save_safetensors(str(directory / "model.safetensors"), tensors)

    deq13 = [deq(cut13["weight"][e], cut13["scales"][e], cut13["biases"][e], 3) for e in range(n_experts)]
    deq2 = [deq(cut2["weight"][e], cut2["scales"][e], cut2["biases"][e], 3) for e in range(n_experts)]
    gate_w = f64(router_w)
    gate_cap, up_cap, route_scale = 4.0, 25.0, 8.0

    def moe(x):
        """The reference MoE of one token with its rounding points (BF16 after each projection,
        the activation and each route's down result; FP32 weighted sum, BF16 at the end)."""
        scores = 1.0 / (1.0 + np.exp(-(gate_w @ x)))
        key = scores + bias
        picked = sorted(range(128), key=lambda i: (-key[i], i))[:8]
        weights = scores[picked] / (scores[picked].sum() + 1e-20) * route_scale
        total = np.zeros(hidden)
        for e, w in zip(picked, weights):
            gate = f64(bf16(deq13[e][0::2] @ x))
            up = f64(bf16(deq13[e][1::2] @ x))
            sig = 1.0 / (1.0 + np.exp(-gate))
            act = f64(bf16(np.tanh(gate / gate_cap) * gate_cap * sig * np.tanh(up / up_cap) * up_cap))
            total += w * f64(bf16(deq2[e] @ act))
        return picked, weights, f64(bf16(total))

    x = activations(hidden)
    picked, weights, out = moe(x)
    xp = activations(tokens, hidden)
    outp = np.stack([moe(row)[2] for row in xp])
    expected = {
        "x": x, "indices": np.array(picked, dtype=np.float32), "weights": weights.astype(np.float32),
        "out": out.astype(np.float32), "xp": xp, "outp": outp.astype(np.float32),
    }
    mx.save_safetensors(str(directory / "expected.safetensors"), {n: mx.array(a) for n, a in expected.items()})

    def edit(config):
        config["text_config"]["hidden_size"] = hidden
        config["text_config"]["intermediate_size"] = inter
        config["quantization"] = {"group_size": 64, "bits": 3, "mode": "affine"}
        config.pop("quantization_config", None)

    save_config(directory, edit)


if __name__ == "__main__":
    projections()
    experts()
    print("fixtures written to", OUT)
