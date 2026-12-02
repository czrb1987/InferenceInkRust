# InferenceInkRust — plan (written as InklingNative, before the build)

Read `SPEC.md` first. The task files of the build are not part of the published repository.
One model-loading GPU process at a time when measuring speed; correctness tests may overlap.

## Phase 0 — done

- Prototype fused kernels and measurements (`proto/`).
- Golden tensors for three prompts (`tools/dump_golden.py`, `golden/`).
- Spec, plan, `verify.sh`.

## Phase 1 — foundation

| id | lane | risk | deps | files | acceptance |
|---|---|---|---|---|---|
| T101 | sonnet | med | – | `src/config.rs`, `src/weights.rs`, `tests/weights.rs` | `cargo test --release --test weights` |
| T102 | sonnet | med | – | `src/tokenizer.rs`, `src/chat.rs`, `tests/tokens.rs`, `Cargo.toml` (deps of this task only) | `cargo test --release --test tokens` |
| T103 | sonnet | low | T101 | `src/golden.rs`, `tests/golden.rs` | `cargo test --release --test golden` |
| T104 | sonnet | high | T101 | `src/gpu/*`, `shaders/common.metal`, `tests/gpu.rs` | `cargo test --release --test gpu` |

- T101: parse `config.json`; mmap the four shards; index every tensor (name, shard, byte range,
  shape, dtype); typed accessors for small tensors; quantisation table per projection
  (affine 4-bit g64 / nvfp4 / mxfp8). Test: tensor count, a list of known shapes, and FNV
  checksums of chosen tensors equal to values produced by a small Python script from the
  same files.
- T102: load `tokenizer.json`; render `chat_template.jinja` for a single user message with
  the defaults LM Studio used; encode/decode. Test: for the three golden prompts the rendered
  string equals `golden/*.json:rendered` and the ids equal the first `n_prompt` tokens;
  decoding the generated ids equals `generated_text`.
- T103: read golden safetensors; `rel_rms(a, b)`, `max_abs`; iterate recorded steps and visits.
- T104: Metal device and queue; no-copy buffer over a page-aligned mmap; runtime shader
  compilation from `shaders/`; a typed `dispatch(kernel, buffers, grid, threadgroup)`;
  GPU timing helper. Test: a checksum kernel over a weight tensor equals the CPU checksum; an
  empty-kernel chain reports its per-dispatch cost.

## Phase 2 — kernels at step 0 (each verified on `s0.*`, all 48 visits)

| id | lane | risk | deps | block |
|---|---|---|---|---|
| T201 | sonnet | high | T104 | affine 4-bit matvec (projections, unembedding) + embedding row decode + RMS norm |
| T202 | sonnet | high | T104 | router + NVFP4 experts (port `proto/fused.py`) + MXFP8 experts |
| T203 | sonnet | high | T201 | attention at step 0: head preparation, static and dynamic short conv, mask, sink, output gate, `o_proj` |
| T204 | sonnet | med | T201 | `AttentionResidual` mixes, block bookkeeping, layer short convolutions |
| T205 | sonnet | high | T204 | loop: message bank, controllers, pass schedule |
| T206 | sonnet | med | T201–T205 | whole step-0 forward: `x_out` of all 48 visits and logits within the Unit/Visit gates |

## Phase 3 — stateful decode

| id | lane | risk | deps | block |
|---|---|---|---|---|
| T301 | sonnet | high | T206 | KV caches (sliding ring 1024, growable global), convolution states, `tau` scaling |
| T302 | sonnet | med | T301 | `inkling parity`: teacher-forced run over the goldens, report per gate of SPEC §4 |
| T303 | sonnet | low | T302 | `inkling generate` (greedy, temperature, top-p), `inkling bench` |

Gate: all SPEC §4 gates pass on the three goldens; bench ≥ 25 tok/s.

## Phase 4 — performance

Measure first (`inkling bench --profile` per kernel), then fuse in the order of measured cost.
Expected order: single command buffer per token → fold norms/mixes into neighbours → fused
projection kernel → attention kernel. Gate: bench ≥ 45 tok/s with all parity gates still green.

## Phase 5 — extras

Stop strings and reasoning markers, an OpenAI-compatible HTTP server, the InklingAI app protocol.
DSpark drafter (`mtp.safetensors`, block 8): measured and not built (D-013).

## Quality gates

- Every task: `./verify.sh` green before merge; the orchestrator re-runs the acceptance command
  and reads the diff.
- End of P2 and P3: `opus-review` on the diff with the parity report.
- End of P4: final-wave (tormentor, perfectionist, edge-lord).

## Phase 6 — continuous improvement loop (user directive, 2026-11-25)

Work fully autonomously. Once phases 1–5 are implemented, whatever speed they reach, run an
open-ended improvement loop: analyse the architecture with an open mind, collect new ideas
for speed, implement, test (parity gates must stay green), measure, repeat. Targets set by
the user: **decode ≥ 100 tokens/s, prefill ≥ 1000 tokens/s**. Every iteration gets one entry
in `LOOP.md`: idea, prediction, measurement, kept or reverted. Stop only when both targets
are met; if measurements show a hard physical floor above a target, record the evidence and
report it instead of looping blindly.
