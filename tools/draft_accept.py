"""Measure how many tokens the bundled DSpark drafter gets right, teacher-forced on goldens.

    $LMS_PY -I tools/draft_accept.py <model_dir> <drafter_dir> <golden_dir> name [name ...]

The reference target runs one token per forward over the golden tokens and captures the
drafter's taps. At every decode step t the drafter proposes 7 tokens after the target's own
next token; `a[t]` = length of the prefix equal to the golden continuation. From `a` the script
simulates the real round walk (a round at t emits 1 + min(a[t], B-1) tokens) for B = 2..8 and
prints tokens per round, plus the projected speed under the cost model of DECISIONS.md D-013.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.speculative.drafters import load_drafter

EXPERT_MS, SHARED_MS, PER_EXTRA_MS, DRAFT_MS = 6.3, 8.2, 0.3, 3.0  # D-013


def main():
    model_dir, drafter_dir, golden = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    model, _ = load(model_dir)
    lm = model.language_model
    drafter, kind = load_drafter(drafter_dir)
    ids = list(drafter.config.target_layer_ids)
    block = drafter.config.block_size
    print(f"drafter kind {kind}, block {block}, taps {ids}", flush=True)
    greedy = lambda logits: mx.argmax(logits, axis=-1)
    totals = {b: [0, 0] for b in range(2, block + 1)}
    for name in sys.argv[4:]:
        meta = json.loads((golden / f"{name}.json").read_text())
        tokens, n = meta["tokens"], meta["n_prompt"]
        cache, draft_cache = lm.make_cache(), drafter.reset(model)
        pending, accept, target_ok = [], [], 0
        last = len(tokens) - block  # a full golden continuation must exist
        for t in range(last):
            out = lm(mx.array([[tokens[t]]]), cache=cache, capture_layer_ids=ids)
            pending.append(mx.concatenate(out.hidden_states, axis=-1))
            mx.eval(out.logits, pending[-1])
            if t < n - 1:
                continue
            top = int(mx.argmax(out.logits[0, -1]).item())
            target_ok += top == tokens[t + 1]
            hidden, pending = mx.concatenate(pending, axis=1), []
            draft = drafter.draft_block(tokens[t + 1], hidden, draft_cache, block, greedy)
            draft = [int(v) for v in draft.reshape(-1).tolist()]
            want = tokens[t + 2 : t + 1 + block]
            a = 0
            while a < len(want) and draft[a] == want[a]:
                a += 1
            accept.append(a)
        steps = len(accept)
        hist = [accept.count(k) for k in range(block)]
        print(f"{name}: {steps} positions, target top-1 ok {target_ok}, accept histogram {hist}", flush=True)
        for b in totals:
            t = rounds = emitted = 0
            while t < steps:
                got = 1 + min(accept[t], b - 1)
                rounds, emitted, t = rounds + 1, emitted + got, t + got
            totals[b][0] += rounds
            totals[b][1] += emitted
    print("B  tokens/round  ms/round  projected tok/s")
    for b, (rounds, emitted) in totals.items():
        per = emitted / rounds
        cost = DRAFT_MS + SHARED_MS + PER_EXTRA_MS * (b - 1) + EXPERT_MS * b
        print(f"{b}  {per:.3f}  {cost:.1f}  {1000 * per / cost:.1f}")


if __name__ == "__main__":
    main()
