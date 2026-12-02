> **Update, 2026-11-28.** This report was written on 2026-11-26 and is kept as written. Since then (entries 42–51 of
> `LOOP.md`): an Anthropic-compatible `/v1/messages` route with streamed tool calls, a state archive on SSD, a split
> decode kernel for long contexts (D-021), a measured comparison with mlx-lm PR #2086 and llama.cpp 1.1.0 on the same
> Mac (entry 50), and support for a 3-bit checkpoint (entry 51). The tables in the top-level README are the current ones.

# InklingNative — where the engine stands against the targets (2026-11-26)

Targets set by the user: **decode ≥ 100 tok/s, prefill ≥ 1000 tok/s** (Inkling 2 Mini, 4-bit MLX checkpoint, M1 Max).
PLAN.md phase 6: stop when both are met, or record the evidence of a physical floor and report it. This is that report.
Every number below was re-measured by the coordinator on commit `5d29497` unless marked otherwise; the experiments
behind them are entries 1–41 and P1–P10 of `LOOP.md`.

## Result

| | LM Studio (reference engine) | this engine | target | measured ceiling |
|---|---|---|---|---|
| Decode, greedy | 22–23 tok/s | **68.6–69.8 tok/s** | 100 | ≈ 95 |
| Decode, sampled (T 0.7, top-p 0.95) | — | **63.6 tok/s** | 100 | ≈ 95 |
| Prefill, 64 tokens | 158 tok/s | **257 tok/s** | 1000 | — |
| Prefill, 512 tokens | 329 tok/s | **498 tok/s** | 1000 | ≈ 650 |
| Prefill, 2048 tokens | 335 tok/s | **461 tok/s** | 1000 | ≈ 650 |

Same answers as the reference within the reference's own noise (SPEC §4): pooled top-1 agreement 0.98279 token by token
(1104 steps), 0.98688 batched (1296 steps, including two 3000-token contexts), 0 flips at margin > 0.5; held-out set
0.98542 / 0.98438, 0 confident flips. The reference's two own code paths agree with each other at 0.981.

**Neither target is reachable with this model on this hardware.** The engine is at 3.0× the reference in decode and
1.4–1.6× in prefill.

## Why decode stops near 70 and cannot pass ≈ 95

One token = 48 layer visits. Per token the model must read 1.84 GB of expert weights (8 of 128 experts per visit,
4-bit), 0.72 GB of projection weights and 0.26 GB of unembedding. The GPU streams 350–365 GB/s (probe, entry 21).

| part | now | floor | evidence for the floor |
|---|---|---|---|
| experts | 6.3 ms | 5.3 ms | bytes ÷ measured streaming rate |
| attention projections | 3.2 ms | 2.1 ms | same |
| unembedding | 0.96 ms | 0.74 ms | same |
| glue (557 small dispatches) | 3.1 ms | 1.4 ms | 2.3–2.8 µs per serial dispatch (probe) |
| gaps in the chain | 0.9 ms | (in the line above) | |
| **total** | **14.4 ms (≈ 70 tok/s)** | **≈ 10.5 ms (≈ 95 tok/s)** | |

What was tried against each line and failed (so the gap to the floor is not for lack of trying):
experts — table vs arithmetic decode, transcoded scales, row layouts, unroll factors, shuffle top-8 (entry 26): the kernel is
bound by instruction issue, not memory; projections — the same finding (a kernel reading no memory at all still takes 39 of
45 µs, entry 21); glue — fusing by grid barrier is unsafe in Metal (stale data, a hang, entry 30), fusing into one
threadgroup is slower (55.7 vs 68.4 tok/s, entry 32), the remaining per-dispatch fusions are noise (entries 29, 31).

Ways around the byte count, each measured before building:

- **Speculative decoding with the bundled drafter** (D-013, entry 27): first proposal right at 64.8 % of positions;
  expert work does not amortise over a block (consecutive tokens share 2.5–3.7 of 8 experts), projected ≤ 67.5 tok/s.
- **Computing less** (D-014, entry 35; reference Python, 960 teacher-forced steps): top-7 experts keeps 95.1 % of tokens
  for +6 %; top-4 keeps 85.3 %; top-2 — the only setting projecting past 100 — keeps 70.6 %; two core passes instead of
  three keep 69.0 %. Nothing passes the pre-set bar (≥ 95 % agreement and ≥ 15 % gain).
- Neural Engine: 11× slower for the expert step (measured in phase 0).

## Why prefill stops near 500 and cannot pass ≈ 650

A token costs ≈ 4.3 G multiply-adds. The GPU's matrix unit reaches 5.06 T MAC/s with operands in registers and 4.16 T with
the threadgroup loads a real GEMM needs (probe, P10). The kernels run at 2.7–2.9 T: dequantising 4-bit weights (≈ 1.8 of
8.5 ms per expert visit), staging and the activation epilogue run on the same ALUs as the multiplications and add to them
instead of overlapping. At the 4.16 T ceiling with zero overhead the model would prefill at ≈ 970 tok/s; with the
dequantisation the 4-bit format requires, ≈ 650. Decoding the weights once into 16-bit would need 44 GB of memory.
Tried and reverted: guarded variable tiles (359 tok/s), table-free FP4 decode, unpadded up/gate stride, cheaper
activations (P8–P10); attention key-split has a measured ceiling of 2–3 % (entry 40).

## What exists besides speed

- `inkling generate | serve | bench | parity`; OpenAI-style `/v1` routes and the InklingAI app protocol (`/api/*`).
- Prompt-prefix reuse across requests (`mark` / `rewind_to_mark`): second-round time to first token on a 2260-token
  conversation 5.5 s → 0.46 s, same tokens as a reset run (agent-measured, entry 36).
- Final-wave review (correctness, edge cases, polish) and its fixes: poisoned-state guard after GPU errors, framing-token
  neutralisation on every route, validations, dead code removed (entry 37).
- **InklingAI.app** — a separate macOS chat app built on this engine (not part of this repository):
  250 unit tests; its 9 real-engine end-to-end tests pass; the app starts and stops the bundled engine itself.
  Not verified: the look of the chat window (no screen capture from the terminal).

## If more speed is wanted

The remaining levers are outside this engine: a checkpoint with fewer bytes per token (a smaller or more sparsely routed
model; 2–3-bit experts), or hardware with more memory bandwidth (decode scales with GB/s: an M4 Max at ≈ 546 GB/s would
put the same code near 100 tok/s — an estimate from the byte count, not a measurement). Inside the engine, what is left
is bounded: GPU-chained sampling (up to +8 % on sampled decode only).
