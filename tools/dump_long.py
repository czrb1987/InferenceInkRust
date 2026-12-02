"""Held-out token goldens: longer greedy continuations of prompts the engine was never tuned
on, tokens and top-8 logits only (no per-visit tensors). Reference driven one token per
forward, like dump_golden.py. Used for the decode-step token gates (DECISIONS.md D-009).

    $LMS_PY -I tools/dump_long.py <model_dir> <out_dir> [n_generate] [--test | --ctx | --longctx]
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.prompt_utils import apply_chat_template

PROMPTS = {
    "long_tides": "Why are there two high tides a day? Explain step by step.",
    "long_sql": "Write a SQL query that returns the top 3 customers by total order value, and explain it.",
    "long_story": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "long_math": "What is 17 * 23 + 144 / 12? Show your work.",
    "long_rust": "Explain ownership and borrowing in Rust with a small example.",
    "long_list": "List ten practical tips for learning a new language, one sentence each.",
}

# Second held-out set (D-010): run once per milestone by the orchestrator, not in verify.sh.
TEST_PROMPTS = {
    "test_bread": "Describe how sourdough bread is made, from starter to baked loaf.",
    "test_js": "Write a JavaScript function that debounces another function, with comments.",
    "test_history": "Summarize the causes of the fall of the Western Roman Empire.",
    "test_logic": "Tom is taller than Ann. Ann is taller than Raj. Who is the shortest, and why?",
    "test_email": "Write a polite email asking a colleague to review a document by Friday.",
    "test_physics": "Explain why the sky is blue and sunsets are red.",
}


def main():
    model_dir, out_dir = sys.argv[1], Path(sys.argv[2])
    n_generate = int(sys.argv[3]) if len(sys.argv) > 3 else 160
    prompts = TEST_PROMPTS if "--test" in sys.argv else PROMPTS
    if "--ctx" in sys.argv:
        # Long-context goldens: prompts well past the sliding window of 1024 tokens.
        root = Path(__file__).resolve().parent.parent
        # SPEC.md moved to docs/; the recorded ctx_spec golden was cut from the root copy.
        spec_path = root / "docs" / "SPEC.md" if (root / "docs" / "SPEC.md").exists() else root / "SPEC.md"
        spec, proto = spec_path.read_text(), (root / "proto" / "fused.py").read_text()
        prompts = {
            "ctx_spec": spec[:9000] + "\n\nSummarize the document above in five bullet points.",
            "ctx_code": proto[:7000] + "\n\nExplain what the code above does, step by step.",
        }
    if "--longctx" in sys.argv:
        # Goldens past the split-attention threshold (global visits of >= 4096 rows, D-021),
        # on real text: the regime Claude Code works in. Cut from files of the repository; the
        # prompt text is kept in the JSON, so a later edit of these files does not matter.
        root = Path(__file__).resolve().parent.parent
        loop = (root / "docs" / "LOOP.md").read_text()
        code = (root / "src" / "archive.rs").read_text()
        prompts = {
            "lctx_log8k": loop[:30000] + "\n\nWhat were the three most important lessons of the experiments above? Explain each briefly.",
            "lctx_code8k": code[:30000] + "\n\nExplain how the archive above decides which snapshots to keep.",
            "lctx_log20k": loop[:76000] + "\n\nSummarize the experiment log above: what worked, what failed, and why.",
        }
    # A golden that is already recorded is regenerated from its own prompt text (the files the
    # long prompts were cut from change).
    golden = Path(__file__).resolve().parent.parent / "golden"
    for name in list(prompts):
        recorded = golden / f"{name}.json"
        if recorded.exists():
            prompts[name] = json.loads(recorded.read_text())["prompt"]
    model, processor = load(model_dir)
    lm = model.language_model
    tokenizer = getattr(processor, "tokenizer", processor)
    for name, text in prompts.items():
        rendered = apply_chat_template(processor, model.config, text, num_images=0)
        prompt = tokenizer.encode(rendered)
        n = len(prompt)
        cache = lm.make_cache()
        tokens, top_ids, top_logits = list(prompt), [], []
        for step in range(n + n_generate - 1):
            out = lm(mx.array([[tokens[step]]]), cache=cache)
            logits = out.logits[0, -1].astype(mx.float32)
            order = mx.argsort(-logits)[:8]
            mx.eval(order, logits)
            top_ids.append(order.astype(mx.int32))
            top_logits.append(logits[order])
            if step + 1 >= n:
                tokens.append(int(order[0].item()))
        mx.save_safetensors(
            str(out_dir / f"{name}.safetensors"),
            {"tokens": mx.array(tokens, mx.int32), "top_ids": mx.stack(top_ids), "top_logits": mx.stack(top_logits)},
        )
        meta = {
            "prompt": text,
            "rendered": rendered,
            "n_prompt": n,
            "n_generate": n_generate,
            "recorded_steps": [],
            "tokens": tokens,
            "generated_text": tokenizer.decode(tokens[n:]),
            "mlx": mx.__version__,
        }
        (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        print(f"{name}: {n} prompt tokens, {len(tokens) - n} generated", flush=True)


if __name__ == "__main__":
    main()
