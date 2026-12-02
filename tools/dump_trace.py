"""Dump a fine-grained trace of the reference forward pass (inputs and outputs of every
sub-block of every layer visit) for a few steps. Companion of dump_golden.py; same Python.

    $LMS_PY -I tools/dump_trace.py <model_dir> <golden_dir> [name ...]

Reads <golden_dir>/<name>.json (tokens from dump_golden.py), replays them one token per
forward, and writes <golden_dir>/<name>.trace.safetensors with float32/int32 tensors in their
natural shapes. Keys: `s{step}.v{visit}.{site}{n}.{field}` where n counts calls of that site
inside the visit, in call order:

    resid{n}.partial / .blocks / .out      AttentionResidual (n=0 attention input, n=1 MLP input;
                                           layer 0 has only the MLP one). blocks = [n_blocks, H]
    ctrl{n}.x / .message / .out            MessageController, order attn, k, v, mlp
    proj_{q,k,v,r,gate,o}.x / .out         attention projections (raw outputs)
    sconv{n}.x / .state / .residual / .out ShortConvolution, call order: k, v (sliding layers
                                           only), attention output, MLP output; .idx = conv_idx
    dsconv{n}.x / .dynamic / .state / .out DynamicShortConvolution (global layers), order k, v
    heads.q / .k / .v / .r                 after L2 clip / value RMS norm, before log scaling
    mask.rel / .out                        banded additive mask [1, H, 1, S] and its `rel` input
    sdpa.q / .k / .v / .mask / .out        scaled dot-product attention incl. the sink column/row
    final.partial / .blocks / .out         the last AttentionResidual after visit 47 (visit = 48)

Recorded steps: 0, 1, n_prompt, n_prompt + 8.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.models.inkling2 import language as L


class Trace:
    def __init__(self):
        self.active = False
        self.step = 0
        self.visit = 0
        self.counts = {}
        self.out = {}

    def site(self, name, numbered=True):
        if not numbered:
            return name
        n = self.counts.get((self.visit, name), 0)
        self.counts[(self.visit, name)] = n + 1
        return f"{name}{n}"

    def put(self, site, field, value):
        if value is None:
            return
        if not isinstance(value, mx.array):
            value = mx.array(value)
        dtype = mx.int32 if value.dtype in (mx.int32, mx.uint32, mx.int64, mx.bool_) else mx.float32
        self.out[f"s{self.step}.v{self.visit}.{site}.{field}"] = value.astype(dtype)


T = Trace()


def install():
    layer_call = L.DecoderLayer.__call__

    def layer(self, x, blocks, cache=None, messages=None, speculative_verify=False):
        y = layer_call(self, x, blocks, cache, messages, speculative_verify)
        T.visit += 1
        return y

    L.DecoderLayer.__call__ = layer

    resid_call = L.AttentionResidual.__call__

    def resid(self, blocks, partial):
        out = resid_call(self, blocks, partial)
        if T.active:
            s = "final" if T.visit == 48 else T.site("resid")
            T.put(s, "partial", partial)
            if blocks:
                T.put(s, "blocks", mx.stack([b.astype(mx.float32) for b in blocks], axis=-2))
            T.put(s, "out", out)
        return out

    L.AttentionResidual.__call__ = resid

    ctrl_call = L.MessageController.__call__

    def ctrl(self, x, message):
        out = ctrl_call(self, x, message)
        if T.active:
            s = T.site("ctrl")
            T.put(s, "x", x), T.put(s, "message", message), T.put(s, "out", out)
        return out

    L.MessageController.__call__ = ctrl

    project_call = L.Attention._project

    def project(self, projection, x):
        out = project_call(self, projection, x)
        if T.active:
            for name in ("q", "k", "v", "r", "gate", "o"):
                if projection is getattr(self, f"{name}_proj"):
                    T.put(f"proj_{name}", "x", x), T.put(f"proj_{name}", "out", out)
        return out

    L.Attention._project = project

    sconv_call = L.ShortConvolution.__call__

    def sconv(self, x, cache=None, mask=None, residual=None, output_dtype=None):
        state = cache[self.conv_idx] if cache is not None else None
        out = sconv_call(self, x, cache, mask, residual, output_dtype)
        if T.active:
            s = T.site("sconv")
            T.put(s, "x", x), T.put(s, "residual", residual), T.put(s, "out", out)
            T.put(s, "state", state if state is not None else mx.zeros((1, self.kernel_size - 1, x.shape[-1])))
            T.put(s, "idx", mx.array([self.conv_idx], mx.int32))
        return out

    L.ShortConvolution.__call__ = sconv

    dsconv_call = L.DynamicShortConvolution.__call__

    def dsconv(self, x, dynamic_input, cache=None, mask=None):
        state = cache[self.conv_idx] if cache is not None else None
        out = dsconv_call(self, x, dynamic_input, cache, mask)
        if T.active:
            s = T.site("dsconv")
            T.put(s, "x", x), T.put(s, "dynamic", dynamic_input), T.put(s, "out", out)
            T.put(s, "state", state if state is not None else mx.zeros((1, self.kernel_size - 1, x.shape[-1])))
        return out

    L.DynamicShortConvolution.__call__ = dsconv

    heads_call = L.Attention._prepare_heads

    def heads(self, x, k, v):
        out = heads_call(self, x, k, v)
        if T.active:
            for name, value in zip("qkvr", out):
                T.put("heads", name, value)
        return out

    L.Attention._prepare_heads = heads

    mask_call = L.banded_additive_mask

    def mask(rel, proj, *args, **kwargs):
        out = mask_call(rel, proj, *args, **kwargs)
        if T.active:
            T.put("mask", "rel", rel), T.put("mask", "out", out)
        return out

    L.banded_additive_mask = mask

    sdpa_call = mx.fast.scaled_dot_product_attention

    def sdpa(q, k, v, *, scale, mask=None, **kwargs):
        out = sdpa_call(q, k, v, scale=scale, mask=mask, **kwargs)
        if T.active:
            for name, value in (("q", q), ("k", k), ("v", v), ("mask", mask), ("out", out)):
                T.put("sdpa", name, value)
        return out

    L.mx.fast.scaled_dot_product_attention = sdpa


def main():
    model_dir, golden = sys.argv[1], Path(sys.argv[2])
    names = sys.argv[3:] or ["fridge", "merge", "riddle"]
    model, _ = load(model_dir)
    lm = model.language_model
    install()
    for name in names:
        meta = json.loads((golden / f"{name}.json").read_text())
        tokens, n = meta["tokens"], meta["n_prompt"]
        recorded = {0, 1, n, n + 8}
        cache = lm.make_cache()
        T.out = {}
        for step in range(max(recorded) + 1):
            T.active, T.step, T.visit, T.counts = step in recorded, step, 0, {}
            out = lm(mx.array([[tokens[step]]]), cache=cache)
            mx.eval(out.logits, *T.out.values())
        T.active = False
        mx.save_safetensors(str(golden / f"{name}.trace.safetensors"), T.out)
        sites = sorted({k.split(".", 2)[2].rsplit(".", 1)[0].rstrip("0123456789") for k in T.out})
        print(f"{name}: {len(T.out)} tensors, steps {sorted(recorded)}, sites {sites}", flush=True)


if __name__ == "__main__":
    main()
