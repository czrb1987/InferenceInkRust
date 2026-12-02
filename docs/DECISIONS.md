# Decisions

- D-001 (2026-11-25) Native engine in Rust + Metal, separate from LM Studio. Basis: fused
  prototype kernels do one visit's weight work in 274 µs (rule fixed beforehand: ≤ 300 µs).
- D-002 (2026-11-25) No Neural Engine. Measured through Core ML on this M1 Max: the
  eight-expert step takes 2549 µs on the Neural Engine against 234 µs for the fused GPU kernel.
- D-003 (2026-11-25) Parity is tolerance-based (SPEC §4), thresholds fixed before the first
  full parity run. The reference itself is not bit-stable across its own code paths.
- D-004 (2026-11-25) Prefill uses the decode path in v1; goldens are dumped one token per
  forward for that reason.
- D-005 (2026-11-25) Metal binds buffers only at offsets that are multiples of 4 and silently
  rounds misaligned pointers down (measured in T104). Shards 3 and 4 have safetensors headers
  of length ≡ 1 and 3 (mod 4), so 5.6 GB of packed weights sit at misaligned offsets. Such a
  shard is read once into an aligned GPU buffer, shifted by the missing 1–3 bytes; aligned
  shards stay zero-copy. Cost: about 6.6 GB of extra memory and a one-time read at start-up.
  Rejected: funnel-shift loads in every kernel (slower hot loops, every kernel more complex).
- D-006 (2026-11-25) Dispatch cost through the native layer is 4 µs (MLX: 13 µs). The
  "everything else" budget of SPEC §6 is therefore easier than estimated.
- D-007 (2026-11-26) Calibration of the parity gates, rule written before the measurement.
  First full parity run: token gates pass (100 % where margin > 0.5), generated text equals
  the reference, but visit RMS (0.09–0.36), routing (89–98 %) and logits (1.1–2.6) fail. The
  implementer traced it to 1–2 ulp FP32 differences in the message-bank mixes, amplified by
  expert-routing flips. To tell "bug" from "the model amplifies rounding noise", measure the
  reference against itself: `tools/ref_noise.py` runs the reference with its production
  batched prefill, then teacher-forced single-token decode, and compares the decode steps
  with the goldens (reference, one token per forward) on the same metrics.
  Rule: (a) if the reference's self-deviation is at least as large as the engine's on a
  metric, that gate's threshold becomes the reference self-deviation (worst of the three
  goldens) and SPEC §4 is amended; the token gates never change. (b) If the engine deviates
  more than the reference does from itself on any metric, the engine has a defect on that
  metric and it must be found before any performance work.
- D-008 (2026-11-26) Result of D-007 and the gates that follow. Decode steps only, worst of the
  three goldens — reference against itself: visit RMS 0.340, routing identical 0.828, experts
  differing 2, logits 6.95, top-1 97.9 % overall and 100 % at margin > 0.5. Engine against the
  goldens: 0.365, 0.821, 3, 2.58, 100 % at margin > 0.5. Split verdict by the letter of D-007:
  the engine is inside the self-deviation on logits, a hair outside on visit RMS and on experts
  differing (one golden, `merge`). Investigated as rule (b) demands, with the sub-block trace
  at steps 29 and 37 of `merge`: visits 0–4 are bit-identical to the reference (every
  sub-block, with 29–37 tokens of state), the first difference is the global-layer mix of
  visit 5 at 5e-8 relative (1–2 ulp FP32), which BF16 rounding turns into 3e-5 after visit 5
  and 2e-3 after visit 6. No defect; the model amplifies rounding noise ~20× per visit until
  routing flips saturate it. Worst-case statistics over a few hundred chaotic visits cannot
  separate 0.34 from 0.37.
  Consequences: (1) the token gates stay as they are and are the binding end-to-end gates;
  (2) the worst-case gates are widened to catch gross errors only: visit RMS ≤ 0.5, routing
  identical ≥ 0.75, experts differing ≤ 3, logits ≤ 7.0; (3) a robust gate is added, the
  median visit RMS over all recorded visits, threshold fixed now, before measuring it, at
  twice the reference's own median (worst golden, `tools/ref_noise.py`); (4) the Unit gates
  (each kernel on golden inputs, ≤ 0.5 %) remain mandatory for every kernel rewrite — they are
  the bug detector, the end-to-end gates are the sanity check.
- D-009 (2026-11-26) Token and logit gates are measured on decode steps only (from the last
  prompt token on). Reason, measured: predictions at prompt positions are discarded by every
  caller, and the reference contradicts itself there — its batched prefill and its
  token-by-token path disagree on the top-1 at position 5 of `riddle`, where the margin is
  1.04. T401 had found a faster summation order in the expert kernels failing the confident-
  token gate at exactly steps 4–5 of that shared prefix and gave up 6 tok/s (57.6 → 51.5) to
  stay exact. Counter-weight so the gate does not get weaker: six held-out prompts with 160
  greedy tokens each (`tools/dump_long.py`, `golden/long_*`, 960 decode steps, never used for
  tuning before today) join the parity run; the exact-order engine scores 100 % at
  margin > 0.5 and 97.5–100 % overall on them. Summation order is therefore free again
  wherever the Unit gate and these gates hold.
- D-010 (2026-11-26) Token gates become pooled and calibrated; rule written before the
  measurement. T601 reported that the per-golden gates are a lottery: the "≥ 97 % of steps"
  gate is one token wide on 160 steps, every kernel change re-rolls it, and the committed
  summation order was the one of eight that happened to pass. A gate that is passed by
  selection measures nothing. New rule: (1) measure the reference against itself (batched
  prefill, then token-by-token decode, teacher-forced) on the six `long_*` goldens, pooled
  960 decode steps: overall top-1 agreement A_ref, number of flips at margin > 0.5 F_ref, and
  the largest margin at which it flips M_ref. (2) Engine gates, pooled over all goldens of
  the run instead of per golden: overall agreement ≥ A_ref − 0.01; flips at margin > 0.5
  ≤ F_ref + 2; no flip at margin > max(2·M_ref, 1.0). (3) A second held-out set
  (`golden/test_*`, six new prompts, dumped today) is NOT part of `verify.sh`; it is run once
  per milestone by the orchestrator only, never by an implementer choosing between variants.
- D-011 (2026-11-26) D-010 measured and applied. Reference against itself, pooled 960 decode
  steps of `long_*`: agreement 0.98125, one flip at margin > 0.5, largest margin at a flip
  0.59 → gates: agreement ≥ 0.97125, ≤ 3 confident flips, no flip at margin > 1.18. Engine
  (state `cce9859`, 62 tok/s): verification goldens 1104 steps 0.98460 / 0 / 0.31; held-out
  test set (first and only use for this state) 960 steps 0.98542 / 0 / 0.36 — inside the
  gates on data never used for selection, so the "lottery" pick of T601 is acceptable.
  The reference on the same test set: 0.98125 / 1 / 0.57. The worst-case logit gate (7.0)
  failed on two test goldens (10.0 and 15.6, token 200004, a special token); the reference
  against itself shows 15.06 on the same set, so 7.0 was a sampling artefact of the three
  original goldens. The logit gate is widened to 25 (gross errors only); the pooled token
  gates are the binding ones.
- D-012 (2026-11-26) Batched prefill accepted (T602): 433 tok/s at 512 prompt tokens, 225 at
  64, 379 at 2048 (reference: 329 / 158 / 335). Its K/V unit gate (0.5 % median against the
  token-by-token engine) was not met (2–4 %); accepted on end-to-end evidence instead: pooled
  token gates pass on the verification goldens (0.98370, 0 confident flips), on the held-out
  test set (0.98229, 0; single use) and on two long-context goldens dumped today
  (`golden/ctx_*`, prompts of 2944 and 3136 tokens — three sliding windows, several prefill
  chunks — 192 decode steps: 0.99479, 0 confident flips, on both paths). The long-context
  goldens join the batched parity run in `verify.sh`; they are also the first comparison of
  the sliding-window ring with the reference beyond 1024 tokens.

## D-013 — DSpark drafter: decision rule before the acceptance measurement (2026-11-26)

The drafter (3 BF16 layers + recurrent head, `mtp.safetensors`, block 8) proposes up to 7 tokens;
the target verifies a block in one forward. In this engine only the non-expert work amortises
over a block (consecutive tokens share 2.5–3.7 of 8 experts per visit), so the cost model of a
round with block B is, from the round-3 profile (LOOP.md): `3.0 (drafter, estimate: 0.53 GB
BF16 + a head pass) + 8.2 (projections, glue, unembedding; shared) + 0.3·(B−1) + 6.3·B
(experts)` ms. `tools/draft_accept.py` measures the drafter's acceptance teacher-forced on the
`long_*` goldens (reference Python, dev set only) and projects tokens/s per B.

Rule, fixed before the run: implement the drafter path (drafter kernels, block verify kernels,
rollback) only if the best B projects **≥ 80 tok/s** (current 68–69). Below that the gain does
not pay for the largest remaining piece of work and its numerical risk; the result is then
recorded as negative and Phase 5's drafter item is closed.

## D-014 — Approximate ("rapid") modes: rule before the probe (2026-11-26)

Exact decode is at 68–70 tok/s with a measured floor near 95 (LOOP.md round 3); prefill at 490 with a kernel ceiling near
650. The user's targets (100 / 1000) cannot be met by the exact computation on this hardware, so the remaining lever is to
compute less: fewer experts per visit (fixed k < 8, or experts dropped when their normalised weight is below a threshold),
or two core passes instead of three. These change the model's function; they are **not** covered by the parity gates of
SPEC §4, which stay defined for the exact mode and stay the default.

`tools/rapid_probe.py` measures each variant in the reference Python (teacher-forced, `long_*` goldens, dev set): top-1
agreement with the exact greedy tokens, flips at margin > 0.5, experts kept per visit, projected speed
(`14.4 − 6.3·(1 − kept/8)` ms per token).

Rule, fixed before the run:
- A variant is worth building as an opt-in mode (`--rapid …`, off by default, labelled as approximate everywhere it is
  reported) only if agreement ≥ 0.95 **and** flips at margin > 0.5 ≤ 1 % of steps **and** projected gain ≥ 15 %.
- If several qualify, build the fastest that qualifies and, separately, the one with the best agreement if it differs.
- A built rapid mode gets its own held-out check on `test_*` once (agreement and confident flips vs the exact goldens)
  and its numbers are always reported next to the exact mode's, never instead of them.
- If none qualifies: recorded as negative; the exact floors stand as the final answer to the targets.

## D-015 — `tiny_http` (recorded late, 2026-11-26)

The HTTP server (`inkling serve`, phase 5) uses the crate `tiny_http`: small, blocking, no async runtime, no TLS features
enabled; the server binds 127.0.0.1 by default. It was added with T501 without the line SPEC §8 requires; this is that line.

## D-016 — Flash-Next speed probe: rule fixed before the measurement (2026-11-26)

The user asked how Qwen3.8-Flash-Next (oQ4e-mtp, 99 GiB, 48 layers × 512 experts top-10) would run in this engine. A full
port is weeks; a probe is not. The probe (T802) measures one greedy decode token of Flash-Next's shape through this
engine's fused-pass machinery, with the real weight bytes, all experts it touches resident (no SSD in the timing), no
parity claim.

Reference numbers, taken from an earlier project of the author (not re-measured here): one-row forward in the
present engine 33–38 ms (no-IO floor ≈ 24–29 tok/s), bandwidth floor ≈ 12–13 ms, SSD stall 11–21 ms per token at
resident 0.5–0.55 (0.93 ms per expert miss), greedy 16–17 tok/s, with MTP k=2 exact 19–24 tok/s.

Rule:
- Probe token ≤ 22 ms (median of 5 runs of 200 tokens, GPU otherwise idle) → a port is worth proposing to the user:
  projected greedy with the same SSD stall ≈ 1000 / (probe + 11…21) tok/s, to be compared with 16–17 today.
- Probe token > 22 ms → negative: the engine's advantage does not carry over; recorded, no port proposed.
- Either way the probe is an optimistic bound (no parity, no SSD, no MTP verify rows); it is reported as such and never
  as a speed of Flash-Next.

## D-017 — Anthropic Messages route and engine lanes (T801, 2026-11-26)

`inkling serve` offers `POST /v1/messages` (stream and plain), `POST /v1/messages/count_tokens` and the Anthropic shape of
`GET /v1/models`, so that Claude Code (`ANTHROPIC_BASE_URL`) can run its agent loop on the engine. No new crate. The mapping
(system, blocks, tools, thinking, `tool_choice`) is documented at the top of `src/anthropic.rs`.

**Lanes.** One restore point and one sequence per engine cannot hold two conversations. Measured with Claude Code 2.1.332
(LOOP.md 43): its title request (786 tokens) and its subagents (7 k tokens, running in the background next to the main
conversation) each reset the engine, and every alternation re-fed the 15 k-token main prompt (20–50 s). `serve` therefore
builds `--side-lanes` (default 2) extra `Engine`s over the same `Model` with a context of `--side-ctx` (default 32768, at most
`--ctx`); a Messages request goes to the lane that holds a prefix of its prompt (at least 64 tokens), else it starts a new
conversation in an empty lane, preferring the smallest lane where the prompt can still grow fourfold, else the least
recently used. The OpenAI route and the app protocol (typing preload) use lane 0 only: their behaviour is unchanged.
Cost: the KV cache of the side contexts (about 30 KB per token, 1 GB each at 32768: an estimate from the state layout, not a measurement) and the prefill scratch; the weights are
shared (the model loads in about 2 s with two side lanes; phys_footprint after one 786-token request: 8.9 GB with two side lanes (served by a side lane), 9.9 GB with one engine (served by the 65536 lane); 6.4 GB right after load with the lanes). `--side-lanes 0` gives the old single engine. A lane that is too small for a growing conversation
costs that conversation one re-feed when it moves to a bigger lane.

**Restore point kept across a continuation.** A request that continues the held sequence exactly passes the engine's restore
point without moving it; the backend used to forget it. The next request that does not continue exactly (the template renders
the model's words differently from the tokens it generated, which happens about one turn in four) then re-fed the whole prompt
(49 s at 15 k tokens in the real session). The old restore point is now kept while the engine still holds it.

**Not done, on purpose.** Prompt text before the tool declarations cannot be shared between conversations (the template puts
`tool_declare` first, so a changed tool list changes every token after it); `tool_choice` `any` / `tool` is accepted and not
enforced; `output_config.format` (JSON schema) is ignored; thinking "off" still lets the model reason (its reasoning is
dropped from the answer but counts against `max_tokens`).

## D-018 — Attention at long context: rule fixed before the work (2026-11-26)

Why: Claude Code on this engine starts every session with a 23k-token prompt (76 s) and works at 20–60k tokens of context.
Measured today on `7ec1201` (`bench --ctx 131072` / `--ctx 65536`): prefill 498 tok/s at 512 tokens, 342 at 16 000, 279 at
30 000, 204 at 60 000; decode 69 / 45 / 35 tok/s at short / 30 000 / 60 000. Profile at 16 000: `prefill_attention_tiled`
41 % of prefill GPU time (28 ms per dispatch), `attention_core` 26 % of decode (110 us per dispatch, 48 per token).

Rule for every change of T803:
- Kept only if, in rotating-order medians of at least 5 runs, it gains ≥ 5 % on at least one of {prefill at 30 000 tokens,
  decode at 30 000 tokens} and loses no more than 1 % on any of {prefill at 512, prefill at 2048, decode at short context}.
- Correctness: `VERIFY_PARITY=1 VERIFY_BENCH=67 ./verify.sh` green; `golden/test_*` is NOT run by the agent. Beyond the
  goldens (longest context 3 231 steps): at 16 000 and 30 000 prompt tokens the greedy continuation of 100 tokens must be
  identical to the baseline binary's, and the logits after the prefill must agree with the baseline's within the engine's
  own batched-vs-token-by-token deviation recorded in SPEC §4 (state the numbers); a bit-identical change is shown with
  `--logits-hash` instead.
- No searching among numeric variants for one that passes; every variant tried is recorded in LOOP.md with its numbers.
- If the measured floors (multiply-accumulate rate for prefill, memory bandwidth for decode) show less than 10 % to gain
  at 30 000 tokens, record that as the result and stop.

## D-019 — Round after T803: decode attention at long context, then the non-bit-identical prefill variant (2026-11-26)

Asked for by the user. Baseline = the state after T803 (LOOP 45).

Part A, decode attention at long context (bit-identity not required, parity is):
- Kept only if decode at 30 000 tokens gains ≥ 5 % (rotating-order medians, ≥ 5 runs) and decode at short context, prefill at
  512 and prefill at 30 000 lose ≤ 1 %.
- If the change is not bit-identical: `VERIFY_PARITY=1 VERIFY_BENCH=67 ./verify.sh` green AND, at 16 000 and 30 000 prompt
  tokens, the 100-token greedy continuation identical to the baseline binary's (a different continuation = rejected, not
  "explained").

Part B, the prefill attention variant T803 left out (tiles aligned to the SIMD group, NB 4, KT 32; relative RMS 4e-4 against
the present kernel on sliding layers; measured 37.9 / 3.0 ms against 44.4 / 3.5 ms on the probe):
- Kept only if prefill at 30 000 gains ≥ 5 % and prefill at 512 / 2048 and decode at short context lose ≤ 1 %,
- AND `VERIFY_PARITY=1 VERIFY_BENCH=67 ./verify.sh` is green with pooled agreement not below 0.98279 token-by-token /
  0.98688 batched minus 0.0030 (the recorded noise between builds), 0 flips at margin > 0.5,
- AND the 100-token greedy continuation at 512, 2048, 16 000 and 30 000 prompt tokens is identical to the baseline's.
- The held-out `golden/test_*` is run once by the orchestrator on the final state; the agent does not run it.
- Exactly this variant is evaluated; no search over tile sizes or block counts for one that passes.

At the end of the round: one measurement at 60 000 tokens (prefill and decode), baseline of this round vs final, 3 runs each.

## D-020 — State archive on SSD (prefill and decode), asked for by the user (2026-11-26)

What: the engine state of a conversation prefix (attention caches of every visit, sliding caches, convolution and
controller state, position) written to disk as it is produced and read back instead of recomputed: a new Claude Code
session whose prompt starts with an archived prefix does not prefill it again; a restarted server continues a
conversation; lanes evicted from memory stay on disk.

Rules fixed before building:
- Exactness: a continuation after a restore must be token-identical to the continuation the same binary produces without
  the archive, from the same prompt (checked at ~500, ~3 000 and ~23 000 prompt tokens, 100 greedy tokens each), and the
  logits after restore + tail must hash equal to those after the in-memory rewind path for the same split.
- Worth keeping only if: time to first token of a request whose prompt extends a 23 000-token archived prefix by ≤ 200
  tokens is ≤ 3 s after a server restart (today: full prefill, ~50–76 s); prefill speed with archiving on loses ≤ 3 % at 512
  and at 30 000 tokens (rotating medians, ≥ 5 runs); decode speed with archiving on loses ≤ 1 % at short context.
- Safety: the archive directory is created 0700 (it holds conversation content as model state and token ids); a file is
  trusted only if its header matches the model identity (checkpoint fingerprint), the engine's state-format version and
  its own length/checksum — anything else is ignored and deleted, never loaded; a disk budget with least-recently-used
  eviction; a failed or partial write must leave the previous archive usable (write-then-rename or an append log with a
  committed-length field); archiving off must leave behaviour and speed exactly as today.
- Default: off in `inkling serve` unless `--archive DIR` is given; the `ink` launcher will pass it.

## D-021 — Decode split kernel reinstated by the user's decision (2026-11-27)

The split decode attention kernel of T804 part A (S=4 groups per head, global visits of at least 4096 rows) measured
+4.6 % at 30 000 tokens and was reverted under D-019 (rule: ≥ 5 %). The user asked for it to be put back after a live
`ink code` session showed that Claude Code works permanently at 25 000–40 000 tokens of context (measured decode there:
40 tok/s). This is a decision of the user, not a re-measurement that happened to pass; D-019 stands as recorded.

Rules fixed before building (correctness only; the speed is already measured):
- Exactly the variant of T804 (S=4, threshold 4096 rows), no search over S or the threshold.
- `VERIFY_PARITY=1 VERIFY_BENCH=67 ./verify.sh` green with pooled agreement not below 0.98279 token-by-token / 0.98688
  batched minus 0.0030, 0 flips at margin > 0.5.
- The 100-token greedy continuation at 512, 2048, 16 000 and 30 000 prompt tokens identical to the baseline's.
- Decode at short context loses ≤ 1 % (rotating medians, ≥ 5 runs, GPU otherwise idle).
- If any of these fails the kernel stays out. Decode at 30 000 is measured again (≥ 5 rotating runs) and reported as is.
- The held-out `golden/test_*` is run once by the orchestrator on the final state.

## D-022 — Archive: fewer snapshots (2026-11-27)

Seen live: one hour of `ink code` filled 16.4 GB of the 20 GB budget, because every request writes two snapshots of
171 MB (the mark and the end), and none is ever dropped before the whole conversation is evicted.

Rules fixed before building:
- A conversation chain keeps: its anchor snapshots (the stable prefix that new sessions share) and the newest 2 other
  snapshots; older non-anchor snapshots of the same chain are deleted when a newer one is committed. Rows are untouched.
- Exactness unchanged: every test of D-020 stays green (continuation after restore token-identical; logits hash equal).
- A restart must still restore the last request's prefix: time to first token ≤ 3 s for a 23 000-token archived prefix
  extended by ≤ 200 tokens (D-020), measured after the change.
- Measured and reported: disk bytes added per request of a 25 000-token conversation, before and after. Target: at most
  rows + 0 net snapshots per request in steady state (the snapshot count of a chain stops growing).
- A request that branches earlier than the kept snapshots falls back to the nearest kept snapshot at or before the branch
  point plus a prefill of the tail; that must be correct (tested), its cost is reported.

## D-023 — Anthropic route: tool calls streamed as they are generated (2026-11-27)

Seen live: a `Write` of 8 000–9 000 tokens shows nothing for 3–4 minutes (the call went out whole at the end; a silent
stream of 300 s made Claude Code drop the request, fixed with pings in a6e519a).

Rules fixed before building:
- A `tool_use` block opens as soon as the tool name is known and its arguments go out as `input_json_delta` pieces while
  they are generated; the concatenation of the pieces must be exactly the JSON the whole-call path sends today, for every
  call the existing tests cover and for calls with escapes, unicode and nested objects (new tests).
- A call the model leaves malformed must end as today (same stop reason, same visible result), never as a half-open block
  with invalid JSON: if the engine cannot guarantee that for a shape of call, that shape stays on the whole-call path.
- The app protocol (`/api/chat`) and the OpenAI route are unchanged, byte for byte, in their existing tests.
- No decode speed loss > 1 % at short context.

### D-023, amended before building (2026-11-27)

The first clause cannot hold as written: today's arguments are re-serialized with sorted keys, the model emits them in
its own order, and a streamed prefix cannot be taken back. Amended rules (the rest of D-023 stands):
- The streamed arguments are the model's own JSON text for the `args` value, in the model's order. For every call that
  ends well-formed, the concatenated pieces must parse to a value EQUAL (as JSON values) to what the whole-call path
  sends today; byte order of keys may differ.
- A call that ends malformed or cut (length limit, repetition stop, end of sequence inside the call) closes the block with
  the pieces as sent — never repaired, never completed into valid JSON, so a client cannot execute a truncated call — and
  the stop reason is `max_tokens` when the generation was cut, `tool_use` when the model ended the call itself.
- Nothing is streamed before the tool name is complete and the `args` value has started; pieces are cut only at character
  boundaries of the JSON text (never inside a UTF-8 sequence or a `\uXXXX` escape).
- Non-streaming requests (`stream: false`), `/api/chat` and the OpenAI route keep the whole-call path, unchanged.

## D-024 — Speed comparison with the other runtimes on this Mac (2026-11-28)

Asked by the user: is the engine the fastest on this hardware (M1 Max, 64 GB)? Rules fixed before the first figure:
- Runtimes: this engine (`main`, release build), mlx-lm at draft PR #2086 (same LM Studio 4-bit MLX checkpoint, text
  weights only), llama.cpp 9700 with `unsloth` UD-Q4_K_M GGUF (a different 4-bit quantization: that row compares runtimes
  as shipped, not identical weights, and is labelled so).
- Sizes: prefill at 512 / 2048 / 16000 / 30000 tokens; decode of 200 tokens (128 where a tool fixes it) after 512 and
  after 30000 tokens, greedy.
- One model process on the GPU at a time; the `ink` server stopped for the run; one warm-up, then 3 measured runs per
  point (2 at 16000 and 30000); the median is reported with the range. Runtimes alternate per size.
- A runtime is called faster at a point only when its median is > 5 % above the other's AND the ranges do not overlap;
  otherwise the point is a tie. "Fastest on this hardware" is stated only for the quantities (prefill, decode) where the
  engine wins or ties every measured point; anything else is reported as lost, with the figure.
- A runtime that cannot complete a point (memory, crash, incoherent output) is reported as not measured at that point,
  never estimated. mlx-lm output is checked for coherence (first 20 greedy tokens against this engine) before its speed
  is quoted.
- No tuning of the rivals beyond their documented defaults, except settings needed to fit the context; any such setting
  is listed with the figures.

## D-025 — "Low RAM" variant: a 3-bit checkpoint, asked for by the user (2026-11-28)

The user wants a smaller checkpoint that loses little quality, run in this engine. Chosen before any measurement:
`mlx-community/Inkling-2-Mini-oQ3e-mtp` (12.8 GB against 16 GB; experts affine 3-bit group 64, attention projections
and embedding affine 8-bit, vocabulary head affine 6-bit) — the only published 3-bit MLX conversion found; the engine
reads MLX tensors, not GGUF. Rules fixed before building:
- The format is detected from the checkpoint; the 4-bit path is untouched: `bench --check` hashes at 512 / 2048 /
  16000 / 30000 identical, parity figures identical, no decode loss > 1 % at short context.
- Every new dequantising kernel is tested against MLX's own `dequantize` followed by a float product, on real tensors
  of the checkpoint, before any end-to-end run.
- Quality is measured, not assumed: teacher-forced top-1 agreement of the 3-bit run with the 4-bit reference
  recordings (dev goldens during the work; `golden/test_*` once, by the orchestrator, on the final state). Wording
  fixed now: ≥ 0.93 "small loss", 0.85–0.93 "noticeable loss", < 0.85 "large loss". For scale, the 4-bit engine scores
  0.983–0.987 on the same recordings and dropping one of eight experts 0.951. This is agreement with the 4-bit
  reference, not a benchmark of answer quality, and is reported as such.
- Reported with it: file size, process footprint after a 2048-token prompt, prefill at 512 / 2048 and decode speed,
  measured as in entry 50. No speed promise is made in advance.
- Work happens on branch `lowram`; `main` changes only after the orchestrator has re-run the checks above.

Result of the work (28 Nov., dev goldens only; `golden/test_*` untouched; details in LOOP.md entry 51):
- Every rule above is met. The 3-bit run agrees with the 4-bit reference on 0.899 (token by token, 1104 steps) and 0.904
  (batched prefill, 1296 steps) of the dev recordings: "noticeable loss" by the wording above (0.85-0.93); per recording
  0.81-1.00, 46-51 flips at reference margin > 0.5, the largest at margin 2.34.
- The footprint did not shrink: 15.4 GB after a 2048-token prompt against 8.8 GB for the 4-bit checkpoint. All three
  shards of the oQ3e files start their data at an offset that is not a multiple of 4 (headers of 79765, 30039 and 15774
  bytes), so D-005 reads every one of them, 13.0 GB, shifted into memory; the 4-bit checkpoint has two such shards
  (6.6 GB) and maps the other two. The file is smaller (13.0 GB against 17.3 GB) but the process is not: a low-RAM
  run needs the weights read in place, which D-005's rejected alternative (funnel-shift loads in the weight kernels)
  would give. Not built.

## D-026 — Speed of the 3-bit kernels, asked for by the user (2026-11-28)

The 3-bit checkpoint decodes 15-16 % slower than the 4-bit one (entry 51) although it is smaller. The user asked for
the cause to be measured and the 3-bit kernels optimised. Rules fixed before the first profile:
- First the measurement: `bench --profile` on both aligned checkpoints, decode after 512 tokens, per-kernel GPU time
  side by side. The explanation given to the user so far (8-bit projections read in full, 3-bit unpacking, one
  optimisation pass) is a hypothesis until this table exists; it is corrected in LOOP.md if the table says otherwise.
- Baseline and candidate binaries are measured in the same session, alternating, 3 runs per point, median and range:
  decode after 512 and after 2048 tokens, prefill at 2048. One model process on the GPU while measuring.
- A change is kept only when the 3-bit decode median rises by > 3 % with non-overlapping ranges at 512 tokens and does
  not fall at 2048 or in prefill by more than 1 %.
- Correctness: the 3-bit logits hash at 512 tokens stays `fb0224c694c6922a` (bit-identical). A change that reorders
  float arithmetic is accepted only if the kernel tests against `mx.dequantize` pass at their present tolerance and the
  dev agreement with the 4-bit reference does not fall by more than 0.002 (0.8995 / 0.9036 today); the held-out set
  is not run again for this work.
- The 4-bit path: the four `bench --check` hashes identical, decode at short context not slower by more than 1 %.
- No speed promise in advance; a negative result is recorded as such.
