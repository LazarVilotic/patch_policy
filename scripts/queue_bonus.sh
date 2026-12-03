#!/bin/bash
# Bonus (FuseReg layer-subset fusion, DINOv2 ViT-S/14, layers 6/8/10/12), after all Part 3 runs:
#   B3 (b) deterministic mean of the 4 layers (fusion_p = 0) and (c) random subsets (fusion_p = 0.5),
#      2 seeds each; (a) last layer only = R1 seeds 1 and 2;
#   unbiased evaluation of each (all 4 layers fused, as deployed);
#   B4 rollouts of (b) and (c) with fusions they were not deployed with: each single layer and two
#      partial subsets;
#   optionally, before all of these, the act_scale = 1 ablation (DINOv2, seed 1).
# Stops at the first problem (failed pull, wrong commit, a run without model_final.pt).
set -u
L=~/lazar_zadatak; R=$L/patch_policy; OUT=$R/outputs
NEED=__BONUS_COMMIT__          # the pushed commit with the bonus code
RUN_ABLATION=1                 # 0 = skip the act_scale ablation
log() { echo "queue_bonus: $* ($(date))"; }

log "waiting for the Part 3 queue (queue_main: all done)"
until grep -q "queue_main: all done" $L/logs/queue_main.log; do sleep 120; done
sleep 60
cd $R || exit 1
git pull --ff-only origin levjepa-integration || { log "PULL FAILED, stopping"; exit 1; }
git merge-base --is-ancestor $NEED HEAD || { log "HEAD $(git rev-parse --short=7 HEAD) does not contain $NEED, stopping"; exit 1; }
log "pulled $(git log --oneline -1)"
source $L/env.sh >/dev/null 2>&1
python -u scripts/tools/bench_dino_layers.py 2>&1 | grep -E "^dino" | tee $L/logs/bench_dino_layers.log

evaluate() {  # run [fusion subset]
    local extra=""; [ $# -gt 1 ] && extra="--fusion_subset $2"
    python -u scripts/tools/eval_unbiased.py $OUT/$1 --episodes 100 $extra 2>&1 \
        | grep -v -i -E "warn|egl|gym has been|numpy 2" | tee -a $L/logs/eval_unbiased_$1.log | grep -E "entered .* over|Error"
}
run() {  # name seed overrides...
    bash $L/run_train.sh "$@"
    [ -e "$OUT/$1/model_final.pt" ] || { log "$1 ended without model_final.pt, stopping"; exit 1; }
    log "$1 finished"; evaluate $1
}
if [ "$RUN_ABLATION" = 1 ]; then  # first, so its result is in hand for the report early
    run A_dinov2_actscale1_s1 1 model.act_scale=1
fi
LAYERS="encoder=dino_layers_patch"
run B3b_dinolayers_mean_s1 1 $LAYERS model.fusion_p=0.0
run B3c_dinolayers_p05_s1  1 $LAYERS model.fusion_p=0.5
run B3b_dinolayers_mean_s2 2 $LAYERS model.fusion_p=0.0
run B3c_dinolayers_p05_s2  2 $LAYERS model.fusion_p=0.5
for r in B3b_dinolayers_mean_s1 B3c_dinolayers_p05_s1 B3b_dinolayers_mean_s2 B3c_dinolayers_p05_s2; do
    for s in 0 1 2 3 2,3 0,1; do  # layers 6, 8, 10, 12 alone; last two; first two
        log "B4: $r with fusion subset $s"; evaluate $r $s
    done
done
log "all done"
