import sys
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.speculative.drafters import load_drafter
model, processor = load(sys.argv[2])
draft, kind = load_drafter(sys.argv[1])
prompts = {"prose": "Explain in detail how a refrigerator works.",
           "code": "Write a Python function that merges two sorted lists, with comments."}
for bs in (None, 2, 3, 4, 6, 8):
    for name, q in prompts.items():
        p = apply_chat_template(processor, model.config, q, num_images=0)
        kw = {} if bs is None else dict(draft_model=draft, draft_kind=kind, draft_block_size=bs)
        r = generate(model, processor, p, max_tokens=300, temperature=0,
                     skip_special_tokens=True, verbose=False, **kw)
        print(f"block={bs} {name} gen_tps={r.generation_tps:.2f} tokens={r.generation_tokens}", flush=True)
