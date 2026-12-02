"""Probe approximate ("rapid") modes in the reference before building any: fewer experts per
visit, experts dropped by weight, fewer core passes. Teacher-forced on goldens (dev set only).

    $LMS_PY -I tools/rapid_probe.py <model_dir> <golden_dir> name [name ...]

For every variant: top-1 agreement with the golden greedy tokens on decode steps, flips at
golden margin > 0.5, mean experts kept per visit, projected decode speed (D-014 cost model).
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.models.inkling2 import language as L

BASE_MS, EXPERT_MS = 14.4, 6.3  # per token, round-3/4 profile (LOOP.md)
STATE = {"mode": "exact", "arg": 0, "kept": 0.0, "visits": 0}
route = L._route


def patched(x, weight, bias, top_k, route_scale):
    indices, weights = route(x, weight, bias, top_k, route_scale)
    mode, arg = STATE["mode"], STATE["arg"]
    if mode in ("topk", "topk_raw"):
        order = mx.argsort(-weights, axis=-1)
        rank = mx.argsort(order, axis=-1)
        keep = rank < arg
    elif mode == "thr":
        keep = weights >= arg
        best = weights == weights.max(axis=-1, keepdims=True)
        keep = keep | best
    else:
        keep = None
    if keep is not None:
        kept = mx.where(keep, weights, 0.0)
        if mode != "topk_raw":
            kept = kept / (kept.sum(axis=-1, keepdims=True) + 1e-20) * route_scale
        weights = kept
        STATE["kept"] += float(keep.astype(mx.float32).sum(axis=-1).mean().item())
    else:
        STATE["kept"] += top_k
    STATE["visits"] += 1
    return indices, weights


def run(lm, goldens):
    agree = steps = flips = 0
    STATE["kept"], STATE["visits"] = 0.0, 0
    for g in goldens:
        tokens, n, top_ids, top_logits = g
        cache = lm.make_cache()
        for t in range(len(tokens) - 1):
            out = lm(mx.array([[tokens[t]]]), cache=cache)
            if t < n - 1:
                mx.eval(out.logits)
                continue
            top = int(mx.argmax(out.logits[0, -1]).item())
            steps += 1
            if top == tokens[t + 1]:
                agree += 1
            elif top_logits[t][0] - top_logits[t][1] > 0.5:
                flips += 1
    return agree / steps, flips, steps, STATE["kept"] / max(STATE["visits"], 1)


def main():
    model_dir, golden = sys.argv[1], Path(sys.argv[2])
    model, _ = load(model_dir)
    lm = model.language_model
    L._route = patched
    goldens = []
    for name in sys.argv[3:]:
        meta = json.loads((golden / f"{name}.json").read_text())
        tensors = mx.load(str(golden / f"{name}.safetensors"))
        goldens.append((meta["tokens"], meta["n_prompt"], tensors["top_ids"].tolist(), tensors["top_logits"].tolist()))
    variants = [("exact", 0)] + [("topk", k) for k in (7, 6, 5, 4, 3, 2)] + [("topk_raw", k) for k in (6, 4)]
    variants += [("thr", t) for t in (0.25, 0.5, 0.75, 1.0)]
    print("variant        agree   flips>0.5  steps  experts/visit  projected tok/s", flush=True)
    for mode, arg in variants:
        STATE["mode"], STATE["arg"] = mode, arg
        a, f, s, kept = run(lm, goldens)
        ms = BASE_MS - EXPERT_MS * (1 - kept / 8)
        print(f"{mode:9s}{arg:<5} {a:.4f}  {f:5d}     {s:5d}  {kept:6.2f}        {1000 / ms:6.1f}", flush=True)
    # Fewer core passes: 2 instead of 3 (36 visits instead of 48).
    STATE["mode"] = "exact"
    try:
        text = lm.model
        loop = text.loop
        full = list(text.layer_indices)
        core = list(range(loop.core_start, loop.core_end))
        text.layer_indices = full[: loop.core_start] + core * 2 + full[loop.core_start + len(core) * 3 :]
        a, f, s, kept = run(lm, goldens)
        print(f"passes=2       {a:.4f}  {f:5d}     {s:5d}  {kept:6.2f}        {1000 / (BASE_MS * 36 / 48):6.1f}", flush=True)
    except Exception as e:  # the reference may not allow it; that is a result too
        print("passes=2 failed:", repr(e)[:300], flush=True)


if __name__ == "__main__":
    main()
