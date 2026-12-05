# Results (Cube, 40 epochs, train_cube_1gpu_forced)

entered = mean number of cubes at their target (max 2). Unbiased: model_final.pt on 100 fixed seeded initial states, the same for every run. Logged: max over the in-training evaluations (train_policy.py:655). Mean ± SD over seeds.

| Configuration | seeds done | **unbiased entered** | both cubes | logged (max) | final in-training eval | GPU-h / run | peak GPU GiB | peak host GiB | features GB | precompute min | epoch min | eval min | encoder ms/step (10 envs) | policy ms/step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 DINOv2 patch | 3/3 | **1.23 ± 0.11** | 0.54 ± 0.06 | 1.52 ± 0.04 | 1.28 ± 0.13 | 10.3 ± 0.2 | 12.7 ± 0.1 | 60.3 ± 0.1 | 35.6 ± 0.0 | 7 ± 0 | 13.9 ± 0.3 | 4.0 ± 0.0 | 53 ± 2 | 84 ± 4 |
| R2 LeVJEPA Mode A | 3/3 | **1.11 ± 0.06** | 0.49 ± 0.04 | 1.22 ± 0.13 | 1.16 ± 0.06 | 9.1 ± 0.3 | 11.0 ± 0.0 | 61.3 ± 0.1 | 36.3 ± 0.0 | 28 ± 10 | 10.7 ± 0.0 | 6.5 ± 0.0 | 79 ± 0 | 65 ± 0 |
| R3 LeVJEPA Mode B | 3/3 | **0.95 ± 0.15** | 0.36 ± 0.06 | 0.99 ± 0.12 | 0.85 ± 0.09 | 13.4 ± 0.1 | 11.3 ± 0.0 | 61.4 ± 0.1 | 36.3 ± 0.0 | 85 ± 4 | 10.6 ± 0.0 | 26.3 ± 0.0 | 488 ± 0 | 59 ± 5 |
| R4 LeVJEPA Mode B, window 1 | 1/1 | **1.00** | 0.43 | 1.09 | 1.09 | 10.2 | 6.6 | 61.5 | 36.3 | 111 | 5.5 | 25.2 | 488 | 25 |
| Ablation: DINOv2 patch, act_scale 1 | 1/1 | **1.01** | 0.37 | 1.19 | 0.90 | 10.6 | 12.7 | 36.3 | 35.6 | 14 | 13.9 | 3.8 | 21 | 40 |
| Bonus (b) DINOv2 4 layers, mean (p = 0) | 2/2 | **1.47 ± 0.03** | 0.69 ± 0.01 | 1.59 ± 0.01 | 1.39 ± 0.09 | 10.4 ± 0.0 | 13.0 ± 0.1 | 69.8 ± 0.7 | 71.2 ± 0.0 | 11 ± 0 | 14.1 ± 0.0 | 4.0 ± 0.0 | 21 ± 0 | 41 ± 0 |
| Bonus (c) DINOv2 4 layers, random subsets (p = 0.5) | 2/2 | **1.47 ± 0.16** | 0.68 ± 0.08 | 1.72 ± 0.00 | 1.61 ± 0.05 | 10.4 ± 0.0 | 13.0 ± 0.1 | 69.8 ± 0.0 | 71.2 ± 0.0 | 10 ± 0 | 14.2 ± 0.0 | 4.0 ± 0.0 | 21 ± 0 | 41 ± 0 |
| R2 LeVJEPA Mode A, fp32 encoder (discarded) | 1/1 | **1.13** | 0.46 | 1.23 | 1.16 | 9.6 | 11.3 | 61.3 | 36.3 | 25 | 10.8 | 9.7 | 330 | 67 |
| R3 LeVJEPA Mode B, fp32 encoder (stopped) | 0/1 | **-** | - | - | - | - | - | - | - | - | - | - | - | - |

## Per run

| Run | unbiased ± SE | logged (max) | final eval | curve (entered at epochs 5, 10, ..., 40) | GPU-h | videos |
|---|---|---|---|---|---|---|
| R1_dinov2_s1 | 1.10 ± 0.09 | 1.49 | 1.18 | 0.78 1.01 1.09 1.13 1.27 1.49 1.15 1.47 | 10.2 | unbiased_failure_ep0.mp4, unbiased_success_ep1.mp4 |
| R1_dinov2_s2 | 1.29 ± 0.09 | 1.51 | 1.43 | 0.75 1.27 1.06 1.39 1.45 1.51 1.21 1.25 | 10.2 | unbiased_failure_ep2.mp4, unbiased_success_ep0.mp4 |
| R1_dinov2_s3 | 1.30 ± 0.09 | 1.56 | 1.24 | 0.44 0.90 1.34 1.22 1.37 1.56 1.45 1.22 | 10.6 | unbiased_failure_ep0.mp4, unbiased_success_ep1.mp4 |
| R2_levjepa_modeA_s1 | 1.05 ± 0.09 | 1.36 | 1.19 | 0.77 0.81 1.17 1.11 1.20 1.36 1.20 1.11 | 8.8 | unbiased_failure_ep2.mp4, unbiased_success_ep0.mp4 |
| R2_levjepa_modeA_s2 | 1.16 ± 0.09 | 1.10 | 1.09 | 0.34 0.79 1.02 1.03 1.08 1.10 1.09 1.00 | 9.3 | unbiased_failure_ep0.mp4, unbiased_success_ep1.mp4 |
| R2_levjepa_modeA_s3 | 1.12 ± 0.09 | 1.21 | 1.21 | 0.27 0.88 0.93 0.96 0.99 1.06 1.19 1.12 | 9.2 | unbiased_failure_ep2.mp4, unbiased_success_ep0.mp4 |
| R3_levjepa_modeB_s1 | 0.86 ± 0.09 | 0.93 | 0.81 | 0.43 0.65 0.82 0.93 0.87 0.80 0.84 0.77 | 13.3 | unbiased_failure_ep0.mp4, unbiased_success_ep7.mp4 |
| R3_levjepa_modeB_s2 | 1.13 ± 0.08 | 1.13 | 0.95 | 0.37 0.86 0.58 0.74 1.04 0.89 1.06 1.13 | 13.5 | unbiased_failure_ep0.mp4, unbiased_success_ep1.mp4 |
| R3_levjepa_modeB_s3 | 0.87 ± 0.09 | 0.91 | 0.78 | 0.44 0.45 0.73 0.85 0.82 0.91 0.65 0.73 | 13.4 | unbiased_failure_ep0.mp4, unbiased_success_ep1.mp4 |
| R4_levjepa_modeB_w1_s1 | 1.00 ± 0.09 | 1.09 | 1.09 | 0.33 0.56 0.63 1.00 0.86 0.85 0.95 1.01 | 10.2 | unbiased_failure_ep1.mp4, unbiased_success_ep0.mp4 |
| A_dinov2_actscale1_s1 | 1.01 ± 0.09 | 1.19 | 0.90 | 0.13 0.29 0.73 0.95 1.03 1.05 0.83 1.19 | 10.6 | unbiased_failure_ep0.mp4, unbiased_success_ep1.mp4 |
| B3b_dinolayers_mean_s1 | 1.45 ± 0.09 | 1.58 | 1.32 | 1.26 1.40 1.52 1.55 1.45 1.52 1.46 1.58 | 10.4 | unbiased_failure_ep0.mp4, unbiased_fusion_0-1_failure_ep0.mp4, unbiased_fusion_0-1_success_ep86.mp4, unbiased_fusion_0_failure_ep0.mp4, unbiased_fusion_1_failure_ep0.mp4, unbiased_fusion_2-3_failure_ep0.mp4, unbiased_fusion_2_failure_ep0.mp4, unbiased_fusion_3_failure_ep0.mp4, unbiased_success_ep1.mp4 |
| B3b_dinolayers_mean_s2 | 1.49 ± 0.08 | 1.60 | 1.45 | 0.89 1.15 1.50 1.50 1.51 1.55 1.60 1.55 | 10.4 | unbiased_failure_ep2.mp4, unbiased_fusion_0-1_failure_ep0.mp4, unbiased_fusion_0-1_success_ep17.mp4, unbiased_fusion_0_failure_ep0.mp4, unbiased_fusion_1_failure_ep0.mp4, unbiased_fusion_1_success_ep17.mp4, unbiased_fusion_2-3_failure_ep0.mp4, unbiased_fusion_2_failure_ep0.mp4, unbiased_fusion_3_failure_ep0.mp4, unbiased_success_ep0.mp4 |
| B3c_dinolayers_p05_s1 | 1.58 ± 0.07 | 1.72 | 1.58 | 0.84 1.39 1.48 1.69 1.71 1.48 1.72 1.62 | 10.4 | unbiased_failure_ep2.mp4, unbiased_fusion_0-1_failure_ep3.mp4, unbiased_fusion_0-1_success_ep0.mp4, unbiased_fusion_0_failure_ep0.mp4, unbiased_fusion_0_success_ep1.mp4, unbiased_fusion_1_failure_ep0.mp4, unbiased_fusion_1_success_ep1.mp4, unbiased_fusion_2-3_failure_ep0.mp4, unbiased_fusion_2-3_success_ep1.mp4, unbiased_fusion_2_failure_ep0.mp4, unbiased_fusion_2_success_ep1.mp4, unbiased_fusion_3_failure_ep0.mp4, unbiased_fusion_3_success_ep1.mp4, unbiased_success_ep0.mp4 |
| B3c_dinolayers_p05_s2 | 1.35 ± 0.09 | 1.72 | 1.65 | 1.00 1.34 1.41 1.72 1.63 1.47 1.53 1.51 | 10.5 | unbiased_failure_ep2.mp4, unbiased_fusion_0-1_failure_ep3.mp4, unbiased_fusion_0-1_success_ep0.mp4, unbiased_fusion_0_failure_ep3.mp4, unbiased_fusion_0_success_ep0.mp4, unbiased_fusion_1_failure_ep3.mp4, unbiased_fusion_1_success_ep0.mp4, unbiased_fusion_2-3_failure_ep0.mp4, unbiased_fusion_2-3_success_ep1.mp4, unbiased_fusion_2_failure_ep0.mp4, unbiased_fusion_2_success_ep1.mp4, unbiased_fusion_3_failure_ep0.mp4, unbiased_fusion_3_success_ep2.mp4, unbiased_success_ep0.mp4 |
| discarded_R2_levjepa_modeA_s1_fp32 | 1.13 ± 0.09 | 1.23 | 1.16 | 0.45 1.16 1.12 0.91 1.01 0.89 1.15 1.23 | 9.6 | unbiased_failure_ep0.mp4, unbiased_success_ep1.mp4 |
| discarded_R3_levjepa_modeB_s1_fp32 (not finished) | - | - | - | - | - | - |

Encoder ms/step for LeVJEPA is the clean benchmark on an idle GPU (logs/bench_levjepa_encoder.log); for DINOv2 and the policy it is measured during the unbiased evaluation, possibly next to a training job.

## Bonus: layer-subset fusion (DINOv2 ViT-S/14, layers 6, 8, 10, 12)

B3: unbiased entered, rollout with every layer the policy was trained on (all 4 fused for (b), (c)).

| Variant | seed 1 | seed 2 | mean ± SD | both cubes | features GB | GPU-h / run |
|---|---|---|---|---|---|---|
| (a) last layer only (= R1) | 1.10 ± 0.09 | 1.29 ± 0.09 | **1.20 ± 0.13** | 0.52 ± 0.07 | 35.6 ± 0.0 | 10.2 ± 0.0 |
| (b) mean of 4 layers, p = 0 | 1.45 ± 0.09 | 1.49 ± 0.08 | **1.47 ± 0.03** | 0.69 ± 0.01 | 71.2 ± 0.0 | 10.4 ± 0.0 |
| (c) random layer subsets, p = 0.5 | 1.58 ± 0.07 | 1.35 ± 0.09 | **1.47 ± 0.16** | 0.68 ± 0.08 | 71.2 ± 0.0 | 10.4 ± 0.0 |

B4: unbiased entered when the trunk fuses only the given layers at rollout (± SE about 0.09).

| Run | all 4 (deployed) | layers 6+8 | layer 6 | layer 8 | layers 10+12 | layer 10 | layer 12 |
|---|---|---|---|---|---|---|---|
| B3b_dinolayers_mean_s1 | 1.45 | 0.45 | 0.08 | 0.21 | 0.04 | 0.06 | 0.04 |
| B3b_dinolayers_mean_s2 | 1.49 | 0.36 | 0.08 | 0.28 | 0.04 | 0.06 | 0.04 |
| B3c_dinolayers_p05_s1 | 1.58 | 1.55 | 1.46 | 1.49 | 1.47 | 1.53 | 1.17 |
| B3c_dinolayers_p05_s2 | 1.35 | 1.40 | 1.34 | 1.34 | 1.31 | 1.26 | 1.22 |

B5 (scripts/tools/bench_dino_layers.py, idle GPU, run after all jobs):

- dino_patch: tokens per frame (256, 384) torch.float32; encoder 19.7 ms per control step (10 envs), precompute 2.18 ms/frame; stored features 35.6 GB (90,530 padded frames)
- dino_layers_patch: tokens per frame (1024, 384) torch.float16; encoder 19.9 ms per control step (10 envs), precompute 2.23 ms/frame; stored features 71.2 GB (90,530 padded frames)
