#!/bin/sh
# Deterministic gate: format -> lint (all targets) -> tests (builds) -> optional parity runs and speed gate. Exit non-zero on the first failure.
# VERIFY_PARITY=1 adds the teacher-forced parity runs (token by token, then with the batched prefill); VERIFY_BENCH=<tok/s> adds the speed gate.
set -eu
cd "$(dirname "$0")"
: "${INKLING_MODEL_DIR:=$HOME/.lmstudio/models/lmstudio-community/Inkling-2-Mini-MLX-4bit}"
export INKLING_MODEL_DIR
[ -f "$INKLING_MODEL_DIR/config.json" ] || { echo "verify: no checkpoint at $INKLING_MODEL_DIR" >&2; exit 2; }
ls golden/*.safetensors >/dev/null 2>&1 || { echo "verify: golden tensors missing; run tools/dump_golden.py" >&2; exit 2; }
cargo fmt --all -- --check
cargo clippy --release --all-targets -- -D warnings
cargo test --release
if [ "${VERIFY_PARITY:-0}" = 1 ]; then
    cargo run --release --quiet -- parity golden/fridge.safetensors golden/merge.safetensors golden/riddle.safetensors golden/long_*.safetensors
    cargo run --release --quiet -- parity --batched-prefill golden/fridge.safetensors golden/merge.safetensors golden/riddle.safetensors golden/long_*.safetensors golden/ctx_*.safetensors
    # Real prompts of 10-25k tokens (tools/dump_long.py --longctx): gated with the unsplit decode
    # attention (the reference's order of sums); the default split kernel (D-021) is reported only.
    if ls golden/lctx_*.safetensors >/dev/null 2>&1; then
        cargo run --release --quiet -- parity --ctx 32768 --no-split-attention --batched-prefill golden/lctx_*.safetensors
        cargo run --release --quiet -- parity --ctx 32768 --batched-prefill golden/lctx_*.safetensors | tail -2 || true
    fi
fi
if [ -n "${VERIFY_BENCH:-}" ]; then
    cargo run --release --quiet -- bench --min-tokens-per-second "$VERIFY_BENCH"
fi
echo "verify: OK"
