"""Token-level self-deviation of the reference on token-only goldens (D-010): batched
prefill, then teacher-forced single-token decode, compared with the golden top-8.

    $LMS_PY -I tools/ref_noise_tokens.py <model_dir> <golden_dir> <prefix>
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import load


def main():
    model_dir, golden, prefix = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    model, _ = load(model_dir)
    lm = model.language_model
    steps = agree = confident_flips = 0
    worst_margin, worst_logit = 0.0, 0.0
    for path in sorted(golden.glob(f"{prefix}*.json")):
        meta = json.loads(path.read_text())
        gold = mx.load(str(path.with_suffix(".safetensors")))
        ids, ref = np.array(gold["top_ids"]), np.array(gold["top_logits"])
        tokens, n = meta["tokens"], meta["n_prompt"]
        cache = lm.make_cache()
        mx.eval(lm(mx.array([tokens[: n - 1]]), cache=cache).logits)
        flips = []
        for step in range(n - 1, len(tokens) - 1):
            logits = np.array(lm(mx.array([[tokens[step]]]), cache=cache).logits[0, -1].astype(mx.float32))
            margin = float(ref[step, 0] - ref[step, 1])
            worst_logit = max(worst_logit, float(np.abs(logits[ids[step]] - ref[step]).max()))
            steps += 1
            if int(logits.argmax()) == int(ids[step, 0]):
                agree += 1
            else:
                flips.append((step, round(margin, 2)))
                confident_flips += margin > 0.5
                worst_margin = max(worst_margin, margin)
        print(f"{path.stem}: flips {flips}", flush=True)
    print(
        f"pooled: {steps} steps, agreement {agree / steps:.5f}, flips at margin > 0.5: {confident_flips}, "
        f"largest margin at a flip {worst_margin:.2f}, worst logit diff {worst_logit:.3f}"
    )


if __name__ == "__main__":
    main()
