import sys, time, cProfile, pstats, io
import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.prompt_utils import apply_chat_template
model, processor = load(sys.argv[1])
lm = model.language_model
tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
p = apply_chat_template(processor, model.config, "Explain in detail how a refrigerator works.", num_images=0)
ids = mx.array(tok.encode(p))[None]
cache = lm.make_cache()
out = lm(ids, cache=cache); y = mx.argmax(out.logits[:, -1, :], axis=-1)[None]; mx.eval(y)
for _ in range(30):
    out = lm(y, cache=cache); y = mx.argmax(out.logits[:, -1, :], axis=-1)[None]; mx.eval(y)
tb = te = 0; n = 60
for _ in range(n):
    t0 = time.perf_counter()
    out = lm(y, cache=cache); y = mx.argmax(out.logits[:, -1, :], axis=-1)[None]
    t1 = time.perf_counter(); mx.eval(y); t2 = time.perf_counter()
    tb += t1 - t0; te += t2 - t1
print(f"graph build (python): {tb/n*1000:.2f} ms/token   eval: {te/n*1000:.2f} ms/token", flush=True)
pr = cProfile.Profile(); pr.enable()
for _ in range(20):
    out = lm(y, cache=cache); y = mx.argmax(out.logits[:, -1, :], axis=-1)[None]; mx.eval(y)
pr.disable()
s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(22); print(s.getvalue()[:5000])
print("mlx", mx.__version__, mx.metal.device_info())
