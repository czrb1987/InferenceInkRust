# InferenceInkRust

A native inference engine for **Inkling 2 Mini** on Apple Silicon, written in Rust with hand-written Metal compute
kernels. One model, one machine class, no Python at run time.

On an M1 Max it decodes about **2.8× faster** than stock llama.cpp and mlx-lm, and about **1.5× faster than the
fastest other figures published for this chip** (a llama.cpp fork, oMLX), while giving the same answers as the
reference within the reference's own noise.

![The built-in chat page answering a question, with the model's reasoning shown as it streams](docs/demo.gif)

*Real time, not sped up: the release binary on an M1 Max, the chat page the engine serves at `http://127.0.0.1:8080/`.
Recorded with `tools/record_demo.mjs`, which keeps each frame's real timestamp.*

**Video:** [this engine and llama.cpp side by side on the same M1 Max, same prompt, real time (52 s)](https://youtu.be/WogSOVRmaC4).

> Independent project. Not affiliated with or endorsed by Thinking Machines Lab (the makers of Inkling 2 Mini),
> Apple, or the authors of mlx-vlm / mlx-lm / llama.cpp / oMLX / MTPLX. No model weights are included.

## Measured speed

M1 Max, 64 GB, AC power, 1 Dec. 2026, current `main`. One model process on the GPU at a time, warm, greedy, median
of 2–3 runs. Script and raw output: [`bench/rivals/rerun.sh`](bench/rivals/rerun.sh),
[`bench/rivals/rerun-2026-12-01.log`](bench/rivals/rerun-2026-12-01.log).

| tokens/s | this engine | llama.cpp (ggml 1.1.1) | mlx-lm PR #2086 ¹ |
|---|---:|---:|---:|
| prefill, 512 tokens | **532** | 247 | 355 |
| prefill, 2 048 tokens | **548** | 229 | 418 |
| prefill, 16 000 tokens | **500** | 188 | 401 |
| prefill, 30 000 tokens | **463** | — | 376 |
| decode, short context | **69** | 24.3 | 21 |
| decode, after 16 000 tokens | **58** | — | — |
| decode, after 30 000 tokens | **53** | — | 19 |

¹ measured on 28 Nov. 2026 ([`bench/rivals/`](bench/rivals), [`docs/LOOP.md`](docs/LOOP.md) entry 50), not
re-run.

Read these numbers with their limits:

- **The weights are not identical.** Each runtime runs its own 4-bit format: this engine the LM Studio MLX 4-bit
  conversion, mlx-lm the original `thinkingmachines/Inkling-2-Mini` checkpoint (the only one that PR loads),
  llama.cpp the `unsloth` UD-Q4_K_M GGUF. The table compares runtimes as shipped.
- llama.cpp is shown at its defaults (`-fa 0`); with flash attention on (`-fa 1`) it measured the same or slower
  here (242 / 213 / 163 prefill, 24.3 decode). Its decode was measured from an empty context only.
- **One machine.** Nothing here is measured on M2–M5 chips; figures for newer chips are welcome as issues.
- The rules of the first comparison (28 Nov.) were written down before the first figure was taken
  ([`docs/DECISIONS.md`](docs/DECISIONS.md), D-024); where it departed from them is recorded in
  [`docs/LOOP.md`](docs/LOOP.md) entry 50.

### Figures published by others

Not measured here: different weights, prompts and methods, so read them as orders of magnitude.

| runtime, as published | chip | decode tok/s | prefill tok/s | source |
|---|---|---:|---:|---|
| **this engine** (table above) | M1 Max 64 GB | **69** | **532** (512 tok.) | |
| llama.cpp fork by GlebRadchenko, NVFP4-Q8_0 GGUF | M1 Max 64 GB | 45.0 | 330 (512 tok.) | [its README](https://github.com/GlebRadchenko/llama.cpp) |
| oMLX v0.8.4, MLX 4-bit (community entry) | M1 Max 64 GB | 42.9 | 421 (at 4K) | [llmcheck.net](https://llmcheck.net/benchmarks) |
| stock llama.cpp b12845 (in the fork's table) | M1 Max 64 GB | 23.9 | 242 (512 tok.) | [same README](https://github.com/GlebRadchenko/llama.cpp) |
| MTPLX 2.13, with MTP speculative decoding | M5 Max 128 GB | 128.8 | 2 466 | [its README](https://github.com/youssofal/mtplx) |

MTPLX runs on newer, faster chips and uses the model's multi-token-prediction head; there is no M1 Max figure for
it, so the two cannot be compared from published numbers. On this engine the bundled drafter was measured before
building it and did not pay on an M1 Max ([`docs/LOOP.md`](docs/LOOP.md) entry 27); that verdict is specific to
this chip.

## Correctness

The engine is checked against the MLX reference port (mlx-vlm) by teacher-forced parity on recorded "golden" runs:

- top-1 agreement 0.983 token by token (1 104 steps) and 0.987 with the batched prefill (1 296 steps, including
  two 3 000-token contexts); no disagreement at a logit margin above 0.5;
- a held-out set that no change was tuned on (it was run once per milestone, never to choose between
  variants): 0.985 / 0.984, no confident disagreement;
- for scale: the reference's own two code paths agree with each other at 0.981.

**Long contexts.** Three recordings on real text of 10 201, 10 651 and 25 422 prompt tokens (`golden/lctx_*`,
64 decode steps each) cover the range Claude Code works in. For global visits of 4 096 rows and more, decoding
uses by default a split attention kernel (D-021), which sums in another order than the reference:

| decode attention at 4 096+ rows | top-1 agreement, 192 steps | flips at margin > 0.5 | decode after 30 000 tokens |
|---|---:|---:|---:|
| split (default) | 0.964 — below the 0.971 gate | 0 | +5.9 % |
| unsplit (`--no-split-attention`) | 0.979 | 0 | — |

192 steps are few (the difference is about one standard error, 7 against 4 disagreements, none confident), so
this is a warning, not a verdict: the split kernel stays the default by the user's decision (D-021), and
`--no-split-attention` gives the reference's order of sums at 2–6 % of the long-context decode speed.

## What is in it

- `inkling generate | serve | bench | parity`
- HTTP server:
  - OpenAI-style `/v1/models`, `/v1/chat/completions` (streaming, function tools: `tool_calls` with their
    arguments streamed as they are generated, `tool` messages back);
  - Anthropic-style `/v1/messages` with tool calls streamed as they are generated — enough to run Claude Code
    against the local model;
  - a small app protocol (`/api/chat`, `/api/stop`, `/health`, …) with prefill progress and speed figures;
  - a chat page at `/` for the browser (see [Use it](#use-it)).
- Prompt-prefix reuse between requests, and an optional **state archive on SSD** (`--archive <dir>`): a long
  conversation or system prompt that was processed once is restored from disk instead of being recomputed, also
  after a restart.
- Context up to 131 072 tokens (`--ctx`).
- Sampling (temperature, top-p, seed) and greedy decoding. A `seed` is a best effort, as in OpenAI's API: a prompt
  whose beginning is reused from an earlier request goes through another numeric path than one processed whole, so
  the same seed can give another answer (greedy decoding too).

Not in it: images, audio, other models, GGUF files, other GPUs. This is a single-purpose engine.

## Memory, and the 3-bit "low RAM" checkpoint

Two things reduce memory, and the first one costs nothing:

**1. Align the checkpoint once.** A safetensors shard whose data does not start at an offset divisible by 4 cannot
be mapped into Metal and is read into memory instead. Both published MLX conversions have such shards.
`tools/realign_safetensors.py <src_dir> <dst_dir>` writes a copy with padded headers; no tensor byte changes and
the output is bit-identical.

| peak process footprint, 2 048-token prompt | as downloaded | aligned copy |
|---|---:|---:|
| 4-bit (LM Studio), 16.1 GB on disk | 8.8 GB | **2.3 GB** |
| 3-bit (oQ3e), 12.8 GB on disk | 15.5 GB | **2.4 GB** |

The mapped weights come on top as file cache that the system may evict; for full speed they must stay resident
(16.1 GB or 12.8 GB).

**2. The 3-bit checkpoint** `mlx-community/Inkling-2-Mini-oQ3e-mtp` (experts 3-bit, projections 8-bit, head 6-bit)
is detected automatically: point `--model` at it. It saves 3.3 GB of weights and it is not free:

| | 4-bit | 3-bit |
|---|---:|---:|
| agreement with the 4-bit reference, held-out set | 0.985 | **0.914** |
| prefill, 2 048 tokens | 547 tok/s | 534 tok/s |
| decode, short context | 67 tok/s | 61 tok/s |

About one token in eleven differs from what the 4-bit reference would have chosen — a noticeable loss by the rule
fixed before measuring (D-025), although sampled answers were correct. What is left of the speed gap is the wider
projections of this conversion (8-bit instead of 4-bit, a 6-bit head); the expert kernels cost the same as the
4-bit ones since entry 52 of the log. The server routes were not tested with this checkpoint.

## Requirements

- An Apple Silicon Mac. Developed and measured only on an M1 Max with 64 GB. See the memory section above.
- macOS 14 (Sonoma) or newer: the shaders use Metal Shading Language 3.1.
- To build it yourself: Rust and the Xcode command line tools. Or take the prebuilt binary (next section).
- A checkpoint: the **LM Studio MLX 4-bit conversion of Inkling 2 Mini**
  (`lmstudio-community/Inkling-2-Mini-MLX-4bit`), or the 3-bit `mlx-community/Inkling-2-Mini-oQ3e-mtp`. Other
  conversions use other tensor names and layouts and will not load.

## Build and run

**Prebuilt:** download `inkling-<version>-macos-arm64.tar.gz` from
[Releases](https://github.com/czrb1987/InferenceInkRust/releases), unpack it and use `./inkling` in place of
`target/release/inkling` below. The binary is not notarized: if macOS refuses to open it, run
`xattr -d com.apple.quarantine ./inkling` once. The archive is built by `tools/release.sh` and carries the
licenses of every library compiled into it (`THIRD-PARTY-LICENSES.txt`).

**From source:**

```sh
cargo build --release

# where the checkpoint is looked for: --model, then INKLING_MODEL_DIR, then LM Studio's models folder
export INKLING_MODEL_DIR=/path/to/Inkling-2-Mini-MLX-4bit
target/release/inkling where

target/release/inkling generate --prompt "Explain how tides work in three sentences."
target/release/inkling bench --prompt-tokens 2048 --tokens 200
target/release/inkling serve --port 8080 --ctx 32768 --archive /path/to/archive-dir
```

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "inkling-2-mini", "stream": true,
  "messages": [{"role": "user", "content": "Hello"}]
}'
```

The server has no authentication and is meant for `127.0.0.1`. Do not expose it to a network as it is. It refuses
requests a web page could send on your behalf: a cross-origin `Origin` (403), and on a loopback socket a `Host` that
is not `localhost`, `127.0.0.1` or `[::1]` (DNS rebinding). At most 16 generations wait in its queue (then 429, or
529 on `/v1/messages`). An `--archive` directory is locked while a server uses it.

## Use it

Start the server once; everything below talks to it. Leave it running in its own terminal window.

```sh
target/release/inkling serve --port 8080 --ctx 32768
```

### In the browser

Open **<http://127.0.0.1:8080/>**. The engine serves a small chat page itself: the answer streams in, the model's
reasoning sits in a "Thinking" fold, **Stop** ends a generation, and the status line shows the speed. The page loads
nothing from the internet and keeps the conversation only in memory: it is gone when the tab closes.

### In a chat app (Strata, Maya, or any app with an "OpenAI-compatible" provider)

In the app's settings, add a custom / OpenAI-compatible provider:

| setting | value |
|---|---|
| Base URL (API host, endpoint) | `http://127.0.0.1:8080/v1` |
| API key | any text, for example `local` (the server checks none, but some apps refuse an empty field) |
| Model | the name `GET /v1/models` returns (the checkpoint's folder name); any name is accepted |
| Streaming | on |

Apps that speak Anthropic's API instead take the base URL `http://127.0.0.1:8080` (without `/v1`). Tool calls work
in both formats.

What does **not** work, and why:

- **An app that runs as a web page on another site, or some Electron apps** (they send an `Origin` such as `null`,
  `app://…` or `https://…`): the server answers 403 on purpose, so that no web page can use your model behind your
  back. Native apps, command-line tools and SDKs send no `Origin` and work. A page served from `localhost` also works.
- **An app on another device** (phone, another computer): the server listens on this Mac only. Exposing it to a
  network is not supported; it has no authentication.
- **Images, audio, files:** text only.

To check what an app sends, start the server with `INKLING_LOG_REQUESTS=1` in front of the command; each request is printed
as `[req] METHOD /path`.

### In Claude Code

Claude Code reads its endpoint from the `env` block of a `settings.json` (environment variables of the shell can be
dropped by wrappers):

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8080",
    "ANTHROPIC_AUTH_TOKEN": "local",
    "ANTHROPIC_API_KEY": "",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "32768"
  }
}
```

Set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the server's `--ctx`; without it Claude Code assumes a much larger window
and compacts too late. Limits of this route: [`docs/LOOP.md`](docs/LOOP.md) entry 43.

### From code

```python
from openai import OpenAI  # pip install openai
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
for chunk in client.chat.completions.create(model="inkling-2-mini", stream=True,
                                            messages=[{"role": "user", "content": "Hello"}]):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## Tests

```sh
./verify.sh                 # format, clippy, tests
VERIFY_PARITY=1 ./verify.sh # adds the teacher-forced parity runs
```

Without the checkpoint (a CI machine), `INKLING_SKIP_CHECKPOINT=1 ./verify.sh` runs the 117 tests that do not need it
and reports the 93 others as skipped; without that variable a missing checkpoint fails them. Most tests need the
checkpoint, and the parity tests need the golden tensors, which are not in the repository
(they are large, 0.5 GB). They are regenerated with the Python of LM Studio's MLX engine (`LMS_PY`, the reference
`mlx_vlm` port, mlx 0.32.4):

```sh
$LMS_PY -I tools/dump_golden.py "$INKLING_MODEL_DIR" golden          # fridge, merge, riddle
$LMS_PY -I tools/dump_long.py   "$INKLING_MODEL_DIR" golden          # long_*
$LMS_PY -I tools/dump_long.py   "$INKLING_MODEL_DIR" golden 160 --test
$LMS_PY -I tools/dump_long.py   "$INKLING_MODEL_DIR" golden 96 --ctx
$LMS_PY -I tools/dump_long.py   "$INKLING_MODEL_DIR" golden 64 --longctx
$LMS_PY -I tools/dump_trace.py  "$INKLING_MODEL_DIR" golden
```

Regenerated on 29 Nov. 2026, all 17 recorded goldens came out with the recorded tokens, bit for bit (a recorded
golden is regenerated from the prompt text in its JSON). `golden/test_*` is the held-out set: do not tune against it.

## How it got here

The project was run as a logged series of experiments, with the acceptance rule of each one written down before
measuring. The documents are part of the repository on purpose, negative results included:

- [`docs/LOOP.md`](docs/LOOP.md) — the 52 experiment entries, what was tried, what failed and why;
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — the decision rules, fixed in advance;
- [`docs/REPORT.md`](docs/REPORT.md) — why decode stops near 70 tok/s and prefill near 500–550 on this chip
  (byte counts against measured memory bandwidth and matrix throughput);
- [`docs/SPEC.md`](docs/SPEC.md), [`docs/PLAN.md`](docs/PLAN.md) — the original specification and plan.

Most of the techniques are known ones (kernel fusion, chained GPU decoding, batched prefill, memory-mapped
quantized weights); what is specific here is their combination for this model's looped, mixture-of-experts layout
and the measurements behind each choice.

## Help wanted

Speed figures from other Apple Silicon chips (M2–M5) are welcome: open an issue with the output of `inkling bench --prompt-tokens 2048`.

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option; see also [`NOTICE`](NOTICE). The model itself has its own license and use policy;
see its model card.

Unless you state otherwise, any contribution you submit for inclusion is dual-licensed in the same way,
without additional terms.
