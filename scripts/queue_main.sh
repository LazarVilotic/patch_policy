#!/bin/bash
# After R1 seed 3: pull the pushed code (must contain b6f04b1, the token standardisation), measure the LeVJEPA encoder cost on the idle GPU,
# then R2 / R3 / R4 in the compute-plan order. Stops at the first problem (failed pull, wrong commit,
# a run that ends without model_final.pt) so that nothing runs on wrong code or after a crash.
set -u
L=~/lazar_zadatak; R=$L/patch_policy; NEED=b6f04b1
log() { echo "queue_main: $* ($(date))"; }
log "waiting for R1 seed 3"
S3=$R/outputs/R1_dinov2_s3
until [ -e "$S3/model_final.pt" ] && ! pgrep -f "^python -u train_policy.py .*hydra.run.dir=$S3" >/dev/null; do sleep 60; done
sleep 60

cd $R || exit 1
mkdir -p $L/tmp_untracked
for f in configs/encoder/levjepa_modeA.yaml models/encoder/levjepa.py tests/conftest.py tests/test_fp16_features.py \
         tests/test_levjepa_encoder.py tests/test_levjepa_temporal.py tests/test_precompute_parity.py; do
    if [ -e "$f" ] && ! git ls-files --error-unmatch "$f" >/dev/null 2>&1; then mv "$f" $L/tmp_untracked/; fi
done
git pull --ff-only origin levjepa-integration || { log "PULL FAILED, stopping"; exit 1; }
git merge-base --is-ancestor $NEED HEAD || { log "HEAD $(git rev-parse --short=7 HEAD) does not contain $NEED, stopping"; exit 1; }
log "pulled $(git log --oneline -1)"; git status --short

source $L/env.sh
python -u scripts/tools/bench_levjepa_encoder.py 2>&1 | grep -v -i warn | tee $L/logs/bench_levjepa_encoder.log

run() {  # name seed overrides...
    bash $L/run_train.sh "$@"
    [ -e "$R/outputs/$1/model_final.pt" ] || { log "$1 ended without model_final.pt, stopping"; exit 1; }
    log "$1 finished"
}
run R2_levjepa_modeA_s1 1 encoder=levjepa_modeA
run R3_levjepa_modeB_s1 1 encoder=levjepa_modeB
run R2_levjepa_modeA_s2 2 encoder=levjepa_modeA
run R3_levjepa_modeB_s2 2 encoder=levjepa_modeB
run R4_levjepa_modeB_w1_s1 1 encoder=levjepa_modeB window_size=1 goal_window_size=1 eval_window_size=1
run R2_levjepa_modeA_s3 3 encoder=levjepa_modeA
run R3_levjepa_modeB_s3 3 encoder=levjepa_modeB
log "all done"
