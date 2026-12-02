#!/bin/zsh
GG=${GGUF:?set GGUF to the path of Inkling-2-Mini-UD-Q4_K_M.gguf}
for N in 512 2048 16000 30000; do
  R=3; [ $N -ge 16000 ] && R=2
  echo "== llama N=$N"
  llama-bench -m $GG -p $N -n 0 -r $R -o jsonl 2>/dev/null | grep -oE '"(n_prompt|avg_ts|stddev_ts|samples_ts)": ?(\[[^]]*\]|[^,]*)' | tr '\n' ' '; echo
done
echo "== llama tg200 empty ctx"
llama-bench -m $GG -p 0 -n 200 -r 3 -o jsonl 2>/dev/null | grep -oE '"(n_gen|avg_ts|stddev_ts|samples_ts)": ?(\[[^]]*\]|[^,]*)' | tr '\n' ' '; echo
echo DONE
