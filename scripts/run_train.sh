#!/bin/bash
# Part 3: one training run with the forced config (configs/train_cube_1gpu_forced.yaml).
# Usage (inside tmux on the DGX):
#   bash ~/lazar_zadatak/run_train.sh <name> <seed> [extra hydra overrides...]
#   bash ~/lazar_zadatak/run_train.sh R1_dinov2_s1 1
#   bash ~/lazar_zadatak/run_train.sh R2_levjepa_modeA_s1 1 encoder=levjepa_modeA
# Output folder: patch_policy/outputs/<name> (hydra.run.dir; train_policy.py saves to its working dir).
# Re-running the same name resumes from outputs/<name>/snapshot.pt; a finished run is skipped.
# Logs: logs/<name>.log (time-stamped), logs/<name>_mem.csv (host RSS + GPU memory every 5 s;
# the watchdog stops the run if MemAvailable drops below 12 GB, to protect the shared machine).
set -u
NAME=$1; SEED=$2; shift 2
source ~/lazar_zadatak/env.sh
OUT=~/lazar_zadatak/patch_policy/outputs/$NAME
LOG=~/lazar_zadatak/logs/$NAME.log
MEM=~/lazar_zadatak/logs/${NAME}_mem.csv
if [ -e "$OUT/model_final.pt" ]; then
    echo "$NAME already finished ($OUT/model_final.pt exists)"; exit 0
fi
PAT="^python -u train_policy.py .*hydra.run.dir=$OUT"   # anchored so it does not match the watchdog itself
echo "=== start $NAME seed $SEED  $(date)  git $(git rev-parse --short HEAD)  overrides: $*" | tee -a "$LOG"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv | tee -a "$LOG"
bash ~/lazar_zadatak/tools/mem_watch.sh "$PAT" "$MEM" 12 &
WATCH=$!
/usr/bin/time -v python -u train_policy.py --config-name train_cube_1gpu_forced \
    seed=$SEED hydra.run.dir=$OUT "$@" \
    2>&1 | python3 -u ~/lazar_zadatak/tools/ts.py | tee -a "$LOG"
echo "=== exit code ${PIPESTATUS[0]}  $(date)" | tee -a "$LOG"
kill $WATCH
