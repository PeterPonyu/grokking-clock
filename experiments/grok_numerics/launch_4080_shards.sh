#!/bin/bash
# Direction 009 STAGE 2 — dl4080 worker shards (runs ON dl4080).
# Five-shard partition: local 5090 runs shards 0-2, this launches shards 3-4.
# Disjoint by construction — no cell is computed twice across machines.
# Resume-safe: run_numerics.py skips any jsonl ending in a _summary line, so
# results/grok_numerics must be synced from the main machine BEFORE first launch.
# Done sentinel per shard: "[grok_numerics] STAGE 2 DONE" in /tmp/exp009_shard{3,4}.log
cd ~/Desktop/dl-research/experiments/grok_numerics || exit 1
for s in 3 4; do
  tmux new-session -d -s exp009s$s \
    "OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 ~/miniconda3/bin/python run_numerics.py --full --num-shards 5 --shard-id $s 2>&1 | tee /tmp/exp009_shard$s.log"
done
sleep 6
tmux list-sessions
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
