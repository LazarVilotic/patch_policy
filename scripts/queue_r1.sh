#!/bin/bash
# R1 seeds 2 and 3, started automatically once R1 seed 1 has finished cleanly
# (model_final.pt written and its process gone). If seed 1 crashes, this waits and starts nothing.
S1=~/lazar_zadatak/patch_policy/outputs/R1_dinov2_s1
echo "queue_r1: waiting for R1 seed 1 ($(date))"
until [ -e "$S1/model_final.pt" ] && ! pgrep -f "^python -u train_policy.py .*hydra.run.dir=$S1" >/dev/null; do
    sleep 60
done
sleep 60
bash ~/lazar_zadatak/run_train.sh R1_dinov2_s2 2
bash ~/lazar_zadatak/run_train.sh R1_dinov2_s3 3
echo "queue_r1: done ($(date))"
