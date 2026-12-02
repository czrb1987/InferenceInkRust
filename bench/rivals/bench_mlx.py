"""Prefill / decode speed of mlx-lm (draft PR #2086) on the original thinkingmachines/Inkling-2-Mini weights
(the only checkpoint that PR loads). Usage: bench_mlx.py <model_dir> <prompt_tokens> <gen_tokens> [runs]"""
import sys, time
import mlx.core as mx
from mlx_lm import load, stream_generate

model_dir, n_prompt, n_gen = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
runs = int(sys.argv[4]) if len(sys.argv) > 4 else 2
model, tok = load(model_dir)
base = ("The survey team recorded samples at each station along the river, noting depth, temperature and flow. "
        "Later analysis compared the readings with earlier years and found a slow but steady change. ")
ids = tok.encode(base * (n_prompt // 20 + 8))[:n_prompt]
assert len(ids) == n_prompt, len(ids)
print(f"loaded: active {mx.get_active_memory()/2**30:.1f} GB", flush=True)
for _ in stream_generate(model, tok, ids[:64], max_tokens=8): pass   # warm-up
for r in range(runs):
    last, text = None, ""
    t0 = time.time()
    for resp in stream_generate(model, tok, ids, max_tokens=n_gen):
        last = resp; text += resp.text
    print(f"mlx-lm N={n_prompt} run{r+1}: prompt {last.prompt_tokens} tok @ {last.prompt_tps:.1f} tok/s | "
          f"gen {last.generation_tokens} tok @ {last.generation_tps:.1f} tok/s | peak {last.peak_memory:.1f} GB | wall {time.time()-t0:.1f}s",
          flush=True)
    if r == 0: print("text:", repr(text[:160]), flush=True)
