#!/bin/zsh
# Re-measurement of 1 Dec. 2026 on the current main: this engine (same protocol as cmp.sh, plus decode from the
# 24-token chat prompt) and stock llama.cpp, this time also with flash attention on (-fa 1), the setting its own
# benchmark tables use. One process on the GPU at a time, AC power.
INK=${INKLING_BIN:-target/release/inkling}
GG=${GGUF:?set GGUF to the path of Inkling-2-Mini-UD-Q4_K_M.gguf}
pmset -g batt | head -1
echo "== ours short prompt (decode, short context)"
for i in 1 2 3; do $INK bench --tokens 200 2>&1 | grep -E "prefill|decode"; done
for N in 512 2048 16000 30000; do
  R=3; [ $N -ge 16000 ] && R=2
  for i in $(seq 1 $R); do
    echo "== ours N=$N run $i"; $INK bench --prompt-tokens $N --tokens 200 --ctx 32768 2>&1 | grep -E "prefill|decode"
  done
done
for FA in 0 1; do
  echo "== llama.cpp -fa $FA prefill 512/2048/16000 and decode 200 (r=3, 16000: r=2)"
  llama-bench -m $GG -fa $FA -p 512,2048 -n 0 -r 3 -o md 2>/dev/null | grep -E '^\|'
  llama-bench -m $GG -fa $FA -p 16000 -n 0 -r 2 -o md 2>/dev/null | grep -E '^\| [^-m]'
  llama-bench -m $GG -fa $FA -p 0 -n 200 -r 3 -o md 2>/dev/null | grep -E '^\| [^-m]'
done
pmset -g batt | head -1
echo DONE
