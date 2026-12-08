#!/bin/bash
# Q13: re-run the unbiased evaluation of one seed per configuration, saving 12 failure videos each
# (outputs/<run>/failure_videos/, results in outputs/<run>/eval_unbiased_failures.json).
# The scores of this re-run are the "re-evaluations" of the report (evaluation noise, Appendix E).
L=~/lazar_zadatak; source $L/env.sh >/dev/null 2>&1; cd $L/patch_policy || exit 1
for r in R1_dinov2_s1 B3b_dinolayers_mean_s1 B3c_dinolayers_p05_s1 A_dinov2_actscale1_s1 R2_levjepa_modeA_s1 R4_levjepa_modeB_w1_s1 R3_levjepa_modeB_s1; do
    echo "queue_failures: $r ($(date))"
    python -u scripts/tools/eval_unbiased.py outputs/$r --episodes 100 --failure_videos 12 2>&1 \
        | grep -v -i -E "warn|egl|gym has been|numpy 2" | grep -E "entered .* over|Error|Traceback"
done
echo "queue_failures: all done ($(date))"
