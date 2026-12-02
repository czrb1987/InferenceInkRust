"""Self-deviation of the reference: batched prefill + single-token decode, compared with the
goldens (one token per forward) on the SPEC §4 metrics. See DECISIONS.md D-007.

    $LMS_PY -I tools/ref_noise.py <model_dir> <golden_dir>
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import mlx.core as mx
import numpy as np
from mlx_vlm import load

from dump_golden import Recorder


def rel_rms(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()) / (np.sqrt((b**2).mean()) + 1e-30))


def main():
    model_dir, golden = sys.argv[1], Path(sys.argv[2])
    model, _ = load(model_dir)
    lm = model.language_model
    rec = Recorder()
    rec.install()
    for name in ("fridge", "merge", "riddle"):
        meta = json.loads((golden / f"{name}.json").read_text())
        gold = {k: np.array(v) for k, v in mx.load(str(golden / f"{name}.safetensors")).items()}
        tokens, n = meta["tokens"], meta["n_prompt"]
        recorded = [s for s in meta["recorded_steps"] if s >= n]
        cache = lm.make_cache()
        rec.active = False
        out = lm(mx.array([tokens[: n - 1]]), cache=cache)
        mx.eval(out.logits)
        all_rms, worst_rms, same, visits, worst_diff, top1, top1_margin, n_margin, logit = [], 0.0, 0, 0, 0, 0, 0, 0, 0.0
        steps = range(n - 1, len(tokens) - 1)
        for step in steps:
            rec.active, rec.visit, rec.prefix, rec.out = step in recorded, 0, f"s{step}", {}
            out = lm(mx.array([[tokens[step]]]), cache=cache)
            logits = np.array(out.logits[0, -1].astype(mx.float32))
            mx.eval(*rec.out.values())
            ids, ref = gold["top_ids"][step], gold["top_logits"][step]
            logit = max(logit, float(np.abs(logits[ids] - ref).max()))
            hit = int(logits.argmax()) == int(ids[0])
            top1 += hit
            if ref[0] - ref[1] > 0.5:
                n_margin += 1
                top1_margin += hit
            if rec.active:
                for v in range(48):
                    p = f"s{step}.v{v}."
                    all_rms.append(rel_rms(np.array(rec.out[p + "x_out"]), gold[p + "x_out"]))
                    worst_rms = max(worst_rms, all_rms[-1])
                    a, b = set(np.array(rec.out[p + "route_idx"]).tolist()), set(gold[p + "route_idx"].tolist())
                    visits += 1
                    same += a == b
                    worst_diff = max(worst_diff, len(a - b))
        print(
            f"{name}: decode steps {len(steps)}, recorded {recorded}\n"
            f"  visit x_out rel RMS (worst)     {worst_rms:.5f}\n"
            f"  visit x_out rel RMS (median)    {np.median(all_rms):.5f}\n"
            f"  routing: visits identical       {same / max(visits, 1):.5f}\n"
            f"  routing: experts differing      {worst_diff}\n"
            f"  token top-1, margin > 0.5       {top1_margin / max(n_margin, 1):.5f}\n"
            f"  token top-1, all                {top1 / len(steps):.5f}\n"
            f"  logits max abs diff, top-8      {logit:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
