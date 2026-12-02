#!/bin/zsh
# D-024: our engine and llama.cpp, alternating per size, one process at a time
INK=${INKLING_BIN:-target/release/inkling}
GG=${GGUF:?set GGUF to the path of Inkling-2-Mini-UD-Q4_K_M.gguf}
for N in 512 2048 16000 30000; do
  R=3; [ $N -ge 16000 ] && R=2
  for i in $(seq 1 $R); do
    echo "== ours N=$N run $i"; $INK bench --prompt-tokens $N --tokens 200 --ctx 32768 2>&1 | grep -E "prefill|decode"
  done
  echo "== llama N=$N prefill (r=$R)"
  llama-bench -m $GG -p $N -n 0 -r $R -o jsonl 2>/dev/null | grep -o '"n_prompt[^}]*' | grep -oE '"(n_prompt|n_gen|avg_ts|stddev_ts|samples_ts)": [^,]*(\[[^]]*\])?' | tr '\n' ' '; echo
done
echo "== llama decode at empty context (n=200, r=3)"
llama-bench -m $GG -p 0 -n 200 -r 3 -o jsonl 2>/dev/null | grep -oE '"(n_prompt|n_gen|avg_ts|stddev_ts|samples_ts)": [^,]*(\[[^]]*\])?' | tr '\n' ' '; echo
echo DONE
