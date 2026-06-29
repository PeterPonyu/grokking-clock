#!/bin/bash
# Direction 009 STAGE 2 — dl4080 worker shards, SIX-way repartition (runs ON dl4080).
# Final-tail split (2026-06-12 ~06:45, 36 cells left): local 5090 = shards 0-2/6,
# this launches shards 3-5/6. Requires results/grok_numerics synced to the full
# union BEFORE launch (skip logic dedupes; partition is disjoint by construction).
# Fresh log names (v6) so stale "STAGE 2 DONE" sentinels from the 5-way run
# cannot satisfy the watcher early.
cd ~/Desktop/dl-research/experiments/grok_numerics || exit 1
for s in 3 4 5; do
  tmux new-session -d -s exp009v6s$s \
    "OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 ~/miniconda3/bin/python run_numerics.py --full --num-shards 6 --shard-id $s 2>&1 | tee /tmp/exp009v6_shard$s.log"
done
sleep 6
tmux list-sessions
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
