"""Find and verify how the oQ3e checkpoint's tensors map onto the LM Studio 4-bit ones (D-025).

    python -I tools/check_oq_layout.py <oq3e_dir> <lmstudio_4bit_dir>

Both conversions quantise the same BF16 weights, so a matrix of one is, after dequantisation,
nearly parallel (cosine > 0.95) to the same matrix of the other, and a row range of the oQ3e
`in_proj` matches the 4-bit `q_proj`, `k_proj`, ... rows. Small unquantised tensors must agree
after rounding to BF16. Every claim of `src/layout.rs` is printed here as a measured number.
Only the tensors named are evaluated (`mx.load` is lazy); nothing large is materialised.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx

OQ, LM = Path(sys.argv[1]), Path(sys.argv[2])


def index(directory):
    weight_map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}
    for name, shard in weight_map.items():
        files.setdefault(shard, mx.load(str(directory / shard)))
    return {name: files[shard] for name, shard in weight_map.items()}, files


oq_files, _ = index(OQ)
lm_files, _ = index(LM)


def oq(name):
    return oq_files[name][name]


def lm(name):
    return lm_files[name][name]


def dequant(table, base, bits, group=64):
    w, s, b = (table(f"{base}.{p}") for p in ("weight", "scales", "biases"))
    return mx.dequantize(w, s, b, group_size=group, bits=bits, mode="affine").astype(mx.float32)


def cosine_rows(a, b):
    """Cosine of matching rows of a and b."""
    num = (a * b).sum(axis=-1)
    den = mx.sqrt((a * a).sum(axis=-1)) * mx.sqrt((b * b).sum(axis=-1)) + 1e-30
    return num / den


def find_block(old, new, rows):
    """Row offset of `new` at which `old` (rows x K) sits: compare the first row of `old`
    against every row of `new`, then the whole block at the winner."""
    first = old[0:1]
    cos = cosine_rows(mx.broadcast_to(first, new.shape), new)
    start = int(mx.argmax(cos).item())
    block = cosine_rows(old, new[start : start + rows])
    return start, float(block.min().item()), float(block.mean().item())


def report(label, *values):
    print(f"{label:48s}", *values, flush=True)


def check_projections():
    lp = "language_model.model.layers"
    for layer, sliding in [(0, True), (6, True), (5, False), (11, False)]:
        p = f"model.layers.{layer}.attn"
        c = f"{lp}.{layer}.self_attn"
        olds = {n: dequant(lm, f"{c}.{n}", 4) for n in ("q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "sink_proj")}
        if sliding:
            new = dequant(oq, f"{p}.in_proj", 8)
            for n, old in olds.items():
                start, lo, mean = find_block(old, new, old.shape[0])
                report(f"layer {layer} in_proj <- {n}", f"rows {start}..{start + old.shape[0]}", f"cos min {lo:.4f} mean {mean:.4f}")
        else:
            new_q = dequant(oq, f"{p}.q_proj", 8)
            for n in ("q_proj", "r_proj", "gate_proj", "sink_proj"):
                start, lo, mean = find_block(olds[n], new_q, olds[n].shape[0])
                report(f"layer {layer} q_proj <- {n}", f"rows {start}..{start + olds[n].shape[0]}", f"cos min {lo:.4f} mean {mean:.4f}")
            for kv in ("k", "v"):
                new = dequant(oq, f"{p}.{kv}_proj", 8)
                for n, old in ((f"{kv}_proj", olds[f"{kv}_proj"]), (f"{kv}_sconv.weight_proj", dequant(lm, f"{c}.{kv}_sconv.weight_proj", 4))):
                    start, lo, mean = find_block(old, new, old.shape[0])
                    report(f"layer {layer} {kv}_proj <- {n}", f"rows {start}..{start + old.shape[0]}", f"cos min {lo:.4f} mean {mean:.4f}")
        o_old, o_new = dequant(lm, f"{c}.o_proj", 4), dequant(oq, f"{p}.o_proj", 8)
        report(f"layer {layer} o_proj", f"cos min {float(cosine_rows(o_old, o_new).min().item()):.4f}")
    emb_old = mx.dequantize(*(lm(f"language_model.model.embed_tokens.{p}") for p in ("weight", "scales", "biases")), group_size=64, bits=4)[:2000].astype(mx.float32)
    emb_new = mx.dequantize(*(oq(f"model.embed.{p}") for p in ("weight", "scales", "biases")), group_size=64, bits=8)[:2000].astype(mx.float32)
    report("embed (first 2000 rows)", f"cos min {float(cosine_rows(emb_old, emb_new).min().item()):.4f}")
    head_old = mx.dequantize(*(lm(f"language_model.lm_head.{p}") for p in ("weight", "scales", "biases")), group_size=64, bits=4)[:2000].astype(mx.float32)
    head_new = mx.dequantize(*(oq(f"lm_head.{p}") for p in ("weight", "scales", "biases")), group_size=64, bits=6)[:2000].astype(mx.float32)
    report("lm_head (first 2000 rows, 6-bit)", f"cos min {float(cosine_rows(head_old, head_new).min().item()):.4f}")


def check_experts():
    """w13 [E, 2 * 1152, K]: row 2i is gate row i, row 2i + 1 is up row i. Cosine is blind to the
    per-expert FP32 scale of the NVFP4 reference; 3-bit against 4-bit gives ~0.98."""
    lp = "language_model.model.layers"
    for layer in (0, 6, 13):
        w13 = {p: oq(f"model.layers.{layer}.mlp.experts.w13.{p}") for p in ("weight", "scales", "biases")}
        for expert in (0, 77):
            new = mx.dequantize(w13["weight"][expert], w13["scales"][expert], w13["biases"][expert], group_size=64, bits=3, mode="affine").astype(mx.float32)
            for name, rows in (("gate_proj", new[0::2]), ("up_proj", new[1::2]), ("up_proj as even rows", new[0::2])):
                base = f"{lp}.{layer}.mlp.switch_mlp.{name.split()[0]}"
                old = mx.dequantize(lm(f"{base}.weight")[expert], lm(f"{base}.scales")[expert], group_size=16, bits=4, mode="nvfp4").astype(mx.float32)
                c = cosine_rows(old, rows)
                report(f"layer {layer} expert {expert} {name}", f"cos min {float(c.min().item()):.4f} mean {float(c.mean().item()):.4f}")
        w2 = {p: oq(f"model.layers.{layer}.mlp.experts.w2.{p}") for p in ("weight", "scales", "biases")}
        new = mx.dequantize(w2["weight"][5], w2["scales"][5], w2["biases"][5], group_size=64, bits=3, mode="affine").astype(mx.float32)
        base = f"{lp}.{layer}.mlp.switch_mlp.down_proj"
        old = mx.dequantize(lm(f"{base}.weight")[5], lm(f"{base}.scales")[5], group_size=16, bits=4, mode="nvfp4").astype(mx.float32)
        report(f"layer {layer} expert 5 w2 <- down_proj", f"cos min {float(cosine_rows(old, new).min().item()):.4f}")


def bf16_equal(label, a, b):
    a = a.astype(mx.bfloat16).astype(mx.float32)
    b = b.astype(mx.bfloat16).astype(mx.float32)
    report(label, f"max |diff| {float(mx.abs(a - b).max().item()):.3g}", f"shape {tuple(a.shape)} vs {tuple(b.shape)}")


def check_small():
    lp = "language_model.model.layers"
    for layer in (0, 6, 5):
        p, c = f"model.layers.{layer}", f"{lp}.{layer}"
        pairs = [
            (f"{p}.attn.q_scale", f"{c}.self_attn.q_scale"),
            (f"{p}.attn.r_scale", f"{c}.self_attn.rel_scale"),
            (f"{p}.attn.rel_proj", f"{c}.self_attn.rel_proj"),
            (f"{p}.attn_conv", f"{c}.attn_sconv.conv.weight"),
            (f"{p}.mlp_conv", f"{c}.mlp_sconv.conv.weight"),
            (f"{p}.mlp_norm.weight", f"{c}.post_attention_layernorm.weight"),
            (f"{p}.mlp.router_weight", f"{c}.mlp.gate_weight"),
            (f"{p}.mlp.router_bias", f"{c}.mlp.e_score_correction_bias"),
            (f"{p}.mlp_input.query", f"{c}.mlp_input.query"),
            (f"{p}.attn_input.query", f"{c}.attention_input.query"),
        ]
        if layer == 5:
            pairs += [
                (f"{p}.attn.k_static", f"{c}.self_attn.k_sconv.static_weight"),
                (f"{p}.attn.v_static", f"{c}.self_attn.v_sconv.static_weight"),
                (f"{p}.q_input_norm.weight", f"{c}.q_input_layernorm.weight"),
                (f"{p}.k_input_norm.weight", f"{c}.k_input_layernorm.weight"),
                (f"{p}.v_input_norm.weight", f"{c}.v_input_layernorm.weight"),
            ]
        else:
            pairs += [
                (f"{p}.attn_norm.weight", f"{c}.input_layernorm.weight"),
                (f"{p}.attn.k_conv", f"{c}.self_attn.k_sconv.conv.weight"),
                (f"{p}.attn.v_conv", f"{c}.self_attn.v_sconv.conv.weight"),
            ]
        for a, b in pairs:
            if a not in oq_files:  # layer 0 has no input mix
                continue
            bf16_equal(f"{a} == {b.split('.', 3)[-1]}", oq(a).reshape(lm(b).shape), lm(b))
    bf16_equal("embed_norm", oq("model.embed_norm.weight"), lm("language_model.model.embed_norm.weight"))
    bf16_equal("norm", oq("model.norm.weight"), lm("language_model.model.norm.weight"))
    bf16_equal("final_input.query", oq("model.final_input.query").reshape(-1), lm("language_model.model.final_input.query"))


def check_loop():
    """loop_down [site, 2, hidden, 64] are the two halves of down_weight [64, 2 * hidden]
    (transposed); loop_gain_forget [site, 64, 2 * hidden] are gain and forget, transposed."""
    lp = "language_model.model.layers"
    layer = 6
    down, gf = oq(f"model.layers.{layer}.loop_down"), oq(f"model.layers.{layer}.loop_gain_forget")
    hidden = down.shape[2]

    def diff(a, b):
        return float(mx.abs(a.astype(mx.bfloat16).astype(mx.float32) - b.astype(mx.float32)).max().item())

    for i, site in enumerate(["attn", "k", "v", "mlp"]):
        base = f"{lp}.{layer}.controllers.{site}"
        d = mx.concatenate([down[i, 0].T, down[i, 1].T], axis=1)
        report(f"controllers.{site}.down_weight", f"max |diff| {diff(d, lm(base + '.down_weight')):.3g}")
        report(f"controllers.{site}.gain_weight", f"max |diff| {diff(gf[i][:, :hidden].T, lm(base + '.gain_weight')):.3g}")
        report(f"controllers.{site}.forget_weight", f"max |diff| {diff(gf[i][:, hidden:].T, lm(base + '.forget_weight')):.3g}")
    mq = lm("language_model.model.message_queries")
    worst = max(float(mx.abs(oq(f"model.layers.{l}.loop_message.query") - mq[l - 6]).max().item()) for l in range(6, 18))
    report("message_queries[l-6] == loop_message.query", f"max |diff| {worst:.3g} over 12 layers")


if __name__ == "__main__":
    which = sys.argv[3:] or ["small", "loop", "projections", "experts"]
    for name in which:
        print(f"== {name}", flush=True)
        {"small": check_small, "loop": check_loop, "projections": check_projections, "experts": check_experts}[name]()
