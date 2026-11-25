#!/bin/bash
# Part 0.3: Cube timing and memory. 2 epochs, one 100-rollout eval at epoch 1 + final 100-rollout eval.
# +dataset.prefetch=false: frames are read from disk during precompute instead of holding ~49 GB in RAM (twice).
source ~/lazar_zadatak/env.sh
LOG=~/lazar_zadatak/logs/cube_timing.log
MEM=~/lazar_zadatak/logs/cube_timing_mem.csv
PAT="^python -u train_policy.py --config-name train_cube_1gpu"   # anchored so it does not match this watchdog itself
echo "=== start $(date)" | tee "$LOG"
bash ~/lazar_zadatak/tools/mem_watch.sh "$PAT" "$MEM" 12 &
WATCH=$!
/usr/bin/time -v python -u train_policy.py --config-name train_cube_1gpu \
    epochs=2 eval_on_env_freq=2 +dataset.prefetch=false \
    2>&1 | python3 -u ~/lazar_zadatak/tools/ts.py | tee -a "$LOG"
echo "=== exit code ${PIPESTATUS[0]}  $(date)" | tee -a "$LOG"
kill $WATCH
