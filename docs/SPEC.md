# InferenceInkRust — specification

> The original specification, written before the build (the project was then called InklingNative). Kept as
> written apart from this note and the module list; the top-level README describes what was built.

A native Rust + Metal inference engine for **Inkling 2 Mini** (Thinking Machines Lab, 26.4 B
parameters, looped MoE) on Apple Silicon.

## 1. Goal and non-goals

| | |
|---|---|
| Goal | Generate text from the existing 4-bit MLX checkpoint at **≥ 45 tokens/s** on an M1 Max (stretch: 60), with the same answers as the reference engine. |
| Baseline | LM Studio's MLX engine (`mlx_vlm` 0.8.0, mlx 0.32.4): **22 tokens/s**, 45 ms/token (7 ms Python graph building, 38 ms GPU). |
| Why it can work | Measured with prototype kernels (`proto/`): all weight-reading work of one layer visit costs 274 µs fused (13.1 ms/token). The rest of today's 38 ms is fixed cost of many tiny GPU dispatches (an empty kernel costs ≈ 13 µs). |
| Non-goals (v1) | Images, audio, batching, training, distributed/sharded execution, other checkpoints or quantisations, Neural Engine (measured 11× slower for the expert step). |

## 2. Inputs

- Checkpoint directory (never copied, never modified), given by `--model` or `INKLING_MODEL_DIR`.
  Default used by scripts: `~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-MLX-4bit`.
  Files: `config.json`, `model-0000{1..4}-of-00004.safetensors`, `tokenizer.json`,
  `chat_template.jinja`, `tokenizer_config.json`.
- The **normative definition of the model is the reference Python**, read-only, at
  `$REF = ~/.lmstudio/extensions/backends/vendor/_amphibian/app-mlx-generate-mac14-arm64@45/lib/python3.11/site-packages/mlx_vlm`:
  `models/inkling2/{language,kernels,grouped_experts,config,inkling2}.py`,
  `models/inkling/language.py` (mask kernel, conv state), `models/cache.py` (`AttentionSinkKVCache`),
  `models/masked_quantized.py` (`_HEADER`: NVFP4/MXFP8 decode), `models/switch_layers.py`,
  `quantization/nvfp4.py`. When this document and the reference disagree, the reference wins
  and this document gets fixed.
- Golden tensors in `golden/` produced by `tools/dump_golden.py` (reference driven one token per
  forward). They are the oracle for every gate.

## 3. Model summary (text path only)

Hidden 2304, vocab 201 024 (logits cut to 200 058), 24 distinct layers. Layers 6..17 (the
"core") run three times, so one token makes **48 layer visits**; every visit has its own
attention cache and convolution states. `layer_indices` = 0..5, (6..17)×3, 18..23.

Per visit (`DecoderLayer.__call__`):

1. **Input mix** — `AttentionResidual`: softmax-weighted mix over the saved block states plus the
   current partial (FP32, RMS-normalised keys). 1 query for sliding layers, 3 (q, k, v) for
   global layers. Layer 0 has none.
2. **Message controllers** (core layers, passes 2 and 3 only): low-rank gates (rank 64) that
   blend "messages" from the previous pass into the attention q/k/v inputs and the MLP input.
   Messages come from a bank = RMS-normalised stack of the previous pass's block states.
3. **Attention** — 24 heads × 128, 8 KV heads; projections q, k, v, r (relative, 16 per head),
   gate, sink are 4-bit **affine** quantised (group 64, per-group scale and bias in BF16);
   short convolutions (kernel 4) on k and v — static for sliding layers, input-dependent
   (`weight_proj`) for the 4 global layers 5, 11, 17, 23; L2-clip of q/k/r, RMS-norm of v;
   log-scaling `tau` for global layers; additive relative-position mask from `r · rel_proj`;
   a per-head sink logit with zero key/value; sliding window 1024 for the 20 local layers;
   output gated by `sigmoid(gate_proj(x))`, then `o_proj`.
4. **Short convolution** on the attention output plus the layer residual (FP32), block-boundary
   bookkeeping every 6 layers.
5. **MLP input mix** (`AttentionResidual`), controller for the MLP (core, passes 2–3), RMS norm.
6. **Sparse MoE** — router: `sigmoid(x · gate_weightᵀ)`, top-8 of 128 by `score + bias`, weights
   normalised to sum 8. Experts: `up`, `gate` 2304→1152 and `down` 1152→2304. **20 layers use
   NVFP4** (4-bit E2M1 codes, one E4M3 scale per 16 values, one FP32 scale per expert); **4
   layers use MXFP8** (8-bit E4M3 codes, one E8M0 scale per 32 values). Activation: soft-capped
   SwiGLU (caps 4 and 25). Outputs rounded to BF16 per expert, combined in FP32.
7. **Short convolution** on the MoE output plus residual.

After the last visit: final `AttentionResidual`, RMS norm, unembedding (4-bit affine, 201 024 ×
2304), soft-cap `30·tanh(logits/30)`.

Embedding: 4-bit affine quantised rows, then `embed_norm`.

## 4. Numerical contract

The reference computes in BF16 with explicit FP32 islands. The engine reproduces the
**rounding points** of the reference (where a value is rounded to BF16, where a sum is FP32),
not its exact summation order. Therefore the gates are tolerance-based:

| Gate | Definition | Threshold |
|---|---|---|
| Unit | A kernel fed golden inputs reproduces the golden output. Mandatory for every kernel rewrite; this is the bug detector. | relative RMS error ≤ 0.5 % |
| Token | Teacher-forced top-1 equals the reference top-1 on decode steps, **pooled over all goldens of the run** (D-009, D-010). | agreement ≥ 97.125 %; ≤ 3 flips at reference margin > 0.5; no flip at margin > 1.18 |
| Visit median | Engine teacher-forced on golden tokens; median over all recorded visits of the `x_out` error. | relative RMS ≤ 0.077 (2 × the reference's own) |
| Visit worst | Same, worst visit. Gross-error check. | relative RMS ≤ 0.5 |
| Routing | Selected experts per visit equal the golden set. Gross-error check. | ≥ 75 % of visits identical; a differing visit differs in ≤ 3 experts |
| Logits | max abs difference on the reference top-8, decode steps. Gross-error check (D-011). | ≤ 25 |

The model amplifies rounding noise: a 1-ulp FP32 difference grows about 20× per visit until
expert-routing flips saturate it. The reference's two code paths (batched prefill and
token-by-token) differ from each other by: worst visit 0.34, median 0.0385, routing identical
83 %, logits up to 15.06, top-1 98.1 % with one flip at margin 0.59. The gates above are
calibrated against that (DECISIONS.md D-007 … D-011). The batched prefill path additionally
rounds dequantised projection weights and attention probabilities to half precision; it is
accepted on end-to-end evidence (D-012) and gated by `parity --batched-prefill`.

Changing a threshold needs a written reason in
`DECISIONS.md` and a commit of its own.

## 5. Architecture of the engine

```
src/
  config.rs      config.json -> TextConfig, per-tensor quantisation table
  weights.rs     mmap of the 4 shards, tensor index (name -> shard, offset, shape, dtype)
  tokenizer.rs   tokenizer.json (BPE, special tokens)
  chat.rs        chat_template.jinja rendering
  golden.rs      reader for golden/*.safetensors, error metrics
  gpu/           Metal device, no-copy buffers over the mmaps, shader library, dispatch
  model/         the forward pass: one module per sub-block, state (KV, conv), visit schedule
                 (engine.rs: decode, chained decode, mark/rewind; engine/prefill.rs: batched prefill)
  sample.rs      greedy, temperature, top-p
  generate.rs    generation loop: channels (thinking / text / tool calls), stop strings, prompt reuse
  server.rs      HTTP server: OpenAI-style /v1 routes; the engine lanes (one engine each, chosen by the prefix they hold)
  anthropic.rs   the Anthropic Messages API (/v1/messages, count_tokens) for Claude Code
  app_api.rs     the app protocol for native front ends (/api/chat, /api/info, /api/typing, …)
  main.rs        CLI: where | parity | generate | serve | bench
shaders/*.metal  one file per kernel family; compiled at start-up
```

Design rules:

1. **Weights are never copied.** Each shard is mmapped once and wrapped in one no-copy
   `MTLBuffer`; kernels get (buffer, byte offset). Small FP32/BF16 tensors may be copied.
2. **One command buffer per decoded token, no CPU read-back inside a token.** Expert selection
   stays on the GPU: the router kernel writes indices that the expert kernels read. Only logits
   (or the arg-max) come back. Two exceptions: greedy decode is chained (`step_chained`: the
   next token's buffer is committed before the previous one is read, so one speculative step is
   in flight), and batched prefill uses one command buffer per layer visit.
3. **Few, large kernels.** A decoded token is 557 dispatches (≈ 11.6 per visit); a dispatch
   costs 2.3–4 µs in a chain (the ≈ 13 µs first assumed was MLX's). The original budget of ≤ 8
   per visit was not reachable without grid-wide dependencies Metal does not offer (LOOP.md 29–32).
4. **Prefill.** Prompts of 10 tokens or more go through the batched GEMM path in chunks of up
   to 1024 tokens; shorter heads go token by token through the decode path. Equivalence is gated
   by `parity --batched-prefill` (D-012).
5. **State.** Per visit: K and V buffers (BF16, `[8, S, 128]`): a linear buffer of 2 × window
   rows with compaction for sliding visits, a buffer sized for the context limit (`--ctx`) for
   the 8 global visits; four convolution states of 3 rows each. One restore point
   (`mark` / `rewind_to_mark`) lets a server reuse a prompt prefix. A server that has to keep several conversations
   (Claude Code's main one, its title request, a subagent) runs several engines over the same weights (lanes, D-017).
6. No `unsafe` outside `gpu/` and `weights.rs`; every `unsafe` block states its invariant.

## 6. Performance budget (per token, M1 Max)

| Part | Budget | Basis |
|---|---|---|
| Expert + projection weight work, 48 visits | 13.1 ms | measured (`proto/t_visit.py`) |
| Unembedding | 1.1 ms | measured |
| Everything else on GPU (≤ 6 small dispatches × 48) | ≤ 4.5 ms | estimate |
| CPU (encode, sample, detokenise) | ≤ 1.0 ms | estimate |
| **Total** | **≤ 19.7 ms → ≥ 50 tok/s** | |

Gates: phase 3 (correct, unfused) ≥ 25 tok/s; phase 4 ≥ 45 tok/s. 60 tok/s is a stretch goal
and needs the "everything else" line under 1.5 ms.

Achieved (LOOP.md, verified by the coordinator): decode ≈ 69–70 tok/s (14.4 ms per token:
experts 6.3, projections 3.2, unembedding 1.0, glue 3.1 + gaps); batched prefill ≈ 258 / 491 /
450 tok/s at 64 / 512 / 2048 prompt tokens. Measured floors: decode ≈ 10.5 ms per token
(≈ 95 tok/s) with every kernel at its streaming floor; prefill kernels at 2.7–2.9 T MAC/s
against 4.16 T for the matrix unit with real operand loads.

## 7. Deliverables by phase

- **P1 Foundation** — loader, tokenizer + chat template, golden reader, Metal runtime.
- **P2 Kernels at step 0** — every sub-block verified against `s0.*` goldens.
- **P3 Stateful decode** — caches, full teacher-forced parity, `generate`.
- **P4 Performance** — fusing, single command buffer, bench gate.
- **P5 Extras** — sampling options, OpenAI-compatible server, the InklingAI app protocol.
  DSpark drafter: measured, not built (D-013). Approximate modes: measured, not built (D-014).

## 8. Dependencies (crates.io)

`memmap2`, `serde`, `serde_json`, `anyhow`, `clap`, `objc2`, `objc2-foundation`, `objc2-metal`,
`tokenizers` (no network features), `minijinja`, `tiny_http` (the HTTP server, D-015). Anything
else needs a line in `DECISIONS.md`.

## 9. Provenance

Kernel arithmetic is re-implemented from the reference port (MIT / Apache-2.0; see `NOTICE` for the
copyright holders). No source files are copied. Keep `NOTICE` up to date when arithmetic is taken from new code.
