#!/bin/bash
# Part 0.2: Push-T smoke test (shortened). Log: ~/lazar_zadatak/logs/pusht_smoke.log
source ~/lazar_zadatak/env.sh
LOG=~/lazar_zadatak/logs/pusht_smoke.log
GPULOG=~/lazar_zadatak/logs/pusht_smoke_gpu.log
echo "=== start $(date)" | tee "$LOG"
nvidia-smi --query-compute-apps=timestamp,pid,used_memory --format=csv -l 5 > "$GPULOG" 2>&1 &
SMI=$!
/usr/bin/time -v python -u train_policy.py --config-name train_pusht_1gpu \
    epochs=3 eval_freq=1 eval_on_env_freq=1 num_env_evals=10 num_final_evals=10 +dataset.subset_fraction=0.25 \
    2>&1 | tee -a "$LOG"
echo "=== exit code ${PIPESTATUS[0]}  $(date)" | tee -a "$LOG"
kill $SMI
