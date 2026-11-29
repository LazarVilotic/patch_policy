#!/bin/bash
# Unbiased evaluation (scripts/tools/eval_unbiased.py, 100 episodes, seeds 100000+k) of every run, each
# as soon as its training has finished cleanly. Skips runs that already have a 100-episode result.
L=~/lazar_zadatak; OUT=$L/patch_policy/outputs
source $L/env.sh >/dev/null 2>&1
cd $L/pp_dev
done100() { python3 -c "import json,sys; sys.exit(0 if json.load(open(\"$1\"))[\"episodes\"] >= 100 else 1)" 2>/dev/null; }
for R in R1_dinov2_s1 R1_dinov2_s2 R1_dinov2_s3 R2_levjepa_modeA_s1 R3_levjepa_modeB_s1 R2_levjepa_modeA_s2 \
         R3_levjepa_modeB_s2 R4_levjepa_modeB_w1_s1 R2_levjepa_modeA_s3 R3_levjepa_modeB_s3; do
    D=$OUT/$R
    done100 $D/eval_unbiased.json && { echo "queue_eval: $R already evaluated"; continue; }
    echo "queue_eval: waiting for $R ($(date))"
    until [ -e "$D/model_final.pt" ] && ! pgrep -f "^python -u train_policy.py .*hydra.run.dir=$D" >/dev/null; do sleep 120; done
    echo "queue_eval: evaluating $R ($(date))"
    python -u scripts/tools/eval_unbiased.py $D --episodes 100 2>&1 | grep -v -i -E "warn|egl|gym has been|numpy 2" | tee $L/logs/eval_unbiased_$R.log | grep -E "entered .* over|Error"
done
echo "queue_eval: all done ($(date))"
