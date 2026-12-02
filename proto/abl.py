# Ablation: replace one component by a trivially cheap stub and measure the end-to-end change.
# Outputs are garbage while stubbed; only timing matters.
import sys, time
import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.models.inkling2 import language as L
model, processor = load(sys.argv[1])
lm = model.language_model
tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
p = apply_chat_template(processor, model.config, "Explain in detail how a refrigerator works.", num_images=0)
ids = mx.array(tok.encode(p))[None]
def run(n=60):
    cache = lm.make_cache()
    out = lm(ids, cache=cache); y = mx.argmax(out.logits[:, -1, :], axis=-1)[None]; mx.eval(y)
    for _ in range(10):
        out = lm(y, cache=cache); y = mx.argmax(out.logits[:, -1, :], axis=-1)[None]; mx.eval(y)
    tb = 0; t = time.perf_counter()
    for _ in range(n):
        t0 = time.perf_counter(); out = lm(y, cache=cache); y = mx.argmax(out.logits[:, -1, :], axis=-1)[None]; tb += time.perf_counter() - t0
        mx.eval(y)
    tot = (time.perf_counter() - t) / n * 1000
    return tot, tb / n * 1000
base, bpy = run(); base2, _ = run()
print(f"baseline {base:.2f} ms/token (repeat {base2:.2f}), python build {bpy:.2f}", flush=True)
def ablate(name, cls, attr, stub):
    orig = getattr(cls, attr); setattr(cls, attr, stub)
    try:
        t, py = run()
        print(f"without {name:28s} {t:6.2f} ms  saves {base-t:6.2f} ms (python part {bpy-py:5.2f})", flush=True)
    finally: setattr(cls, attr, orig)
ablate("message controllers", L.MessageController, "__call__", lambda self, x, m: x)
ablate("attention residual mixes", L.AttentionResidual, "__call__",
       lambda self, blocks, partial: mx.broadcast_to(partial.astype(mx.float32)[..., None, :], (*partial.shape[:-1], max(self.query.size // partial.shape[-1], 1), partial.shape[-1])))
def moe_stub(self, x, speculative_verify=False): return x
ablate("MoE (whole)", L.SparseMoE, "__call__", moe_stub)
def attn_stub(self, x, key_input=None, value_input=None, cache=None, conv_mask=None): return x
ablate("attention (whole)", L.Attention, "__call__", attn_stub)
def sconv_stub(self, x, cache=None, mask=None, residual=None, output_dtype=None):
    y = x if residual is None else x.astype(mx.float32) + residual.astype(mx.float32)
    return y.astype(output_dtype) if output_dtype is not None else y.astype(x.dtype)
ablate("short convs (all 4 kinds)", L.ShortConvolution, "__call__", sconv_stub)
ablate("lm head", type(lm), "_logits_from_norm", lambda self, h: h.astype(mx.float32))
