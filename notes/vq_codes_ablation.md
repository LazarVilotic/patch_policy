# VQ codebook use: act_scale = 500 (default) vs act_scale = 1 (ablation)

Both runs: DINOv2 ViT-S/14 patch tokens, seed 1, 40 epochs, train_cube_1gpu_forced. Codebook 2 residual
groups x 16 codes. Counts over all 146,556 training action chunks, encoded with the fitted VQ-VAE of
model_final.pt. Rollout success is the unbiased evaluation (model_final.pt, reset seeds 100000-100099).

| | R1_dinov2_s1 (act_scale 500) | A_dinov2_actscale1_s1 (act_scale 1) |
|---|---|---|
| codes used, group 0 / group 1 | 1/16 / 1/16 | 16/16 / 16/16 |
| perplexity, group 0 / group 1 | 1.00 / 1.00 | 14.18 / 12.33 |
| most frequent code, group 0 / group 1 | 100% / 100% | 14.2% / 19.3% |
| code combinations used (perplexity) | 1/256 (1.00) | 255/256 (134.7) |
| reconstruction MAE from codes only / MAE of the mean chunk | 1.01 | 0.37 |
| unbiased rollout success (entered, 100 episodes) | 1.10 +- 0.09 | 1.01 +- 0.09 |
| both cubes placed | 0.47 | 0.37 |

Reading: with act_scale = 500 the VQ-VAE collapses to a single code and the head is a deterministic
regressor (the offset head does all the work); with act_scale = 1 the codebook is healthy and the codes
alone recover most of the action chunk. Rollout success does not improve (difference 0.09, about one
standard error, one seed): on this task and budget the collapse is not what limits the policy, which
supports keeping act_scale = 500 for every run (encoder comparison unaffected).

Commands (DGX, CPU only):

    source ~/lazar_zadatak/env.sh
    python scripts/tools/check_vq_codes.py outputs/R1_dinov2_s1 --checkpoint model_final.pt
    python scripts/tools/check_vq_codes.py outputs/A_dinov2_actscale1_s1 --checkpoint model_final.pt
