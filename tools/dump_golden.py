"""Dump golden tensors from the reference MLX implementation of Inkling 2 Mini.

Run with the Python of LM Studio's MLX engine (it ships the reference `mlx_vlm` port):

    $LMS_PY -I tools/dump_golden.py <model_dir> <out_dir> [n_generate]

The reference is driven ONE TOKEN PER FORWARD from the very first prompt token, because that
is the code path the native engine implements (the reference's batched prefill rounds
differently). For every prompt the script writes

    <out_dir>/<name>.safetensors   tensors, all float32 or int32
    <out_dir>/<name>.json          prompt text, token ids, recorded steps

Tensor keys (s = forward step, v = layer visit 0..47):

    tokens                     int32 [T]        prompt tokens followed by greedy tokens
    top_ids / top_logits       [T, 8]           top-8 of the logits after every step
    s{s}.embed                 [H]              embedding after embed_norm
    s{s}.v{v}.x_in / x_out     [H]              block input / output
    s{s}.v{v}.attn_q|k|v_in    [H]              the three normalised attention inputs
    s{s}.v{v}.attn_out         [H]              attention output (after o_proj)
    s{s}.v{v}.mlp_in / mlp_out [H]              MoE input / combined output
    s{s}.v{v}.route_idx        int32 [8]        selected experts, in router order
    s{s}.v{v}.route_w          [8]              their weights
    s{s}.hidden                [H]              final normalised hidden state
    s{s}.logits                [V]              full soft-capped logits
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.models.inkling2 import language as L
from mlx_vlm.prompt_utils import apply_chat_template

PROMPTS = {
    "fridge": "Explain in detail how a refrigerator works.",
    "merge": "Write a Python function that merges two sorted lists, with comments.",
    "riddle": "A farmer has 17 sheep and all but 9 run away. How many are left? Answer briefly.",
}


def f32(a):
    return a.astype(mx.float32).reshape(-1)


class Recorder:
    """Captures per-visit tensors while `active`; visits are counted per forward."""

    def __init__(self):
        self.active = False
        self.visit = 0
        self.prefix = ""
        self.out = {}

    def put(self, name, value, visit=None):
        if self.active:
            v = self.visit if visit is None else visit
            self.out[f"{self.prefix}.v{v}.{name}"] = value

    def install(self):
        rec = self
        layer_call, attn_call, moe_call = (
            L.DecoderLayer.__call__,
            L.Attention.__call__,
            L.SparseMoE.__call__,
        )

        def layer(self, x, blocks, cache=None, messages=None, speculative_verify=False):
            rec.put("x_in", f32(x))
            y = layer_call(self, x, blocks, cache, messages, speculative_verify)
            rec.put("x_out", f32(y))
            rec.visit += 1
            return y

        def attn(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
            rec.put("attn_q_in", f32(x))
            rec.put("attn_k_in", f32(x if key_input is None else key_input))
            rec.put("attn_v_in", f32(x if value_input is None else value_input))
            y = attn_call(self, x, key_input, value_input, cache, conv_mask)
            rec.put("attn_out", f32(y))
            return y

        def moe(self, x, speculative_verify=False):
            if rec.active:
                idx, w = L._route(
                    x, self.gate_weight, self.e_score_correction_bias, self.top_k, self.route_scale
                )
                rec.put("route_idx", idx.reshape(-1).astype(mx.int32))
                rec.put("route_w", f32(w))
                rec.put("mlp_in", f32(x))
            y = moe_call(self, x, speculative_verify)
            rec.put("mlp_out", f32(y))
            return y

        L.DecoderLayer.__call__, L.Attention.__call__, L.SparseMoE.__call__ = layer, attn, moe


def main():
    model_dir, out_dir = sys.argv[1], Path(sys.argv[2])
    n_generate = int(sys.argv[3]) if len(sys.argv) > 3 else 48
    out_dir.mkdir(parents=True, exist_ok=True)
    model, processor = load(model_dir)
    lm = model.language_model
    tokenizer = getattr(processor, "tokenizer", processor)
    rec = Recorder()
    rec.install()

    for name, text in PROMPTS.items():
        rendered = apply_chat_template(processor, model.config, text, num_images=0)
        prompt = tokenizer.encode(rendered)
        n = len(prompt)
        recorded = sorted({0, 1, 2, n - 1, n, n + 1, n + 8, n + n_generate - 8})
        cache = lm.make_cache()
        tokens, top_ids, top_logits = list(prompt), [], []
        tensors = {}
        for step in range(n + n_generate - 1):
            token = tokens[step]
            rec.active, rec.visit, rec.prefix, rec.out = step in recorded, 0, f"s{step}", {}
            ids = mx.array([[token]])
            if rec.active:
                embed = lm.model.embed(ids)
                out = lm(inputs_embeds=embed, cache=cache, return_hidden=True)
                tensors[f"s{step}.embed"] = f32(embed)
                tensors[f"s{step}.hidden"] = f32(lm.model.norm(out.hidden_states[-1]))
                tensors[f"s{step}.logits"] = f32(out.logits)
                tensors.update({k.replace(f"s{step}.v", f"s{step}.v"): v for k, v in rec.out.items()})
            else:
                out = lm(ids, cache=cache)
            logits = out.logits[0, -1].astype(mx.float32)
            order = mx.argsort(-logits)[:8]
            mx.eval(order, logits, *tensors.values())
            top_ids.append(order.astype(mx.int32))
            top_logits.append(logits[order])
            if step + 1 >= n:
                tokens.append(int(order[0].item()))
        rec.active = False
        tensors["tokens"] = mx.array(tokens, mx.int32)
        tensors["top_ids"] = mx.stack(top_ids)
        tensors["top_logits"] = mx.stack(top_logits)
        mx.save_safetensors(str(out_dir / f"{name}.safetensors"), tensors)
        meta = {
            "prompt": text,
            "rendered": rendered,
            "n_prompt": n,
            "n_generate": n_generate,
            "recorded_steps": recorded,
            "tokens": tokens,
            "generated_text": tokenizer.decode(tokens[n:]),
            "mlx": mx.__version__,
        }
        (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        print(f"{name}: {n} prompt tokens, {len(tokens) - n} generated, {len(tensors)} tensors", flush=True)
        print("   ", meta["generated_text"][:160].replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
