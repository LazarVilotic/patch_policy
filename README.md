# Patch Policy: Efficient Embodied Control via Dense Visual Representations

[[Project Website]](https://patch-policy.github.io/) [[Paper]](https://arxiv.org/abs/2607.18236v1) [[Dataset]](https://huggingface.co/datasets/gaoyuezhou/patch-policy-datasets)

[Gaoyue Zhou*](https://gaoyuezhou.github.io/), [Zichen Jeff Cui*](https://jeffcui.com/), [Ada Langford](https://www.linkedin.com/in/ada-langford-231883332/), [Bowen Tan](https://bowen-tan.com/), [Yann LeCun](http://yann.lecun.com/) and [Lerrel Pinto](https://www.lerrelpinto.com/), New York University, Meta AI, AMI Labs

https://github.com/user-attachments/assets/3de8fc0d-9411-41f3-84c3-9e79b899e144

![Method overview](assets/method.png)

This repo contains code for training and reproducing sim environment experiments across four simulation environments: Push-T, Block Pushing, LIBERO Goal, and Cube.

## This fork: LeVJEPA-1.5-Large in Patch Policy, evaluated on Cube

Branch `levjepa-integration` integrates [LeVJEPA-1.5-Large](https://huggingface.co/galilai-group/LeVJEPA-1.5-Large) into Patch Policy (VQ-BeT head) in two modes and evaluates it on OGBench `cube-double-v1`:

- Mode A: image mode, every frame encoded as a one-frame clip.
- Mode B: temporal mode, a causal 8-frame clip at stride 3 per control step, with identical tokens in training and rollout.

| Deliverable | Where |
|---|---|
| Report (5 pages + appendices A-E) | [`REPORT.pdf`](REPORT.pdf); LaTeX source in `report/` |
| Every run, one row each | [`results.csv`](results.csv) (copy of `results/results.csv`) |
| Tables, learning curves, run metadata | `results/summary.md`, `results/runs.json`, `results/*.png` |
| Failure videos (Q13) and contact sheets | `results/failure_videos/`, `results/failure_sheets/` |
| Success videos (one per run and seed, from the headline unbiased evaluation) | `results/success_videos/<run>/unbiased_success_ep<k>.mp4` (`ep<k>` = reset seed 100000+k) |
| Diagnostics D1-D3 (json + figures) | `results/diagnostics_bf16/`, `results/diagnostics_fp32/` |
| Checkpoint and dataset hashes, HF commits | `notes/checkpoint_hashes.txt`, `notes/dataset_hashes.txt`, `notes/hf_commits.txt` |
| Logs of every run, evaluation, test and benchmark | `logs/` (the three queue logs, which repeat the run logs, as `.log.gz`) |

**Headline result.** Unbiased evaluation: `model_final.pt` on 100 fixed initial states, 3 seeds, entered cubes out of 2.

| Run | Encoder | Entered (mean ± SD) |
|---|---|---|
| R1 | DINOv2 ViT-S/14 | 1.23 ± 0.11 |
| R2 | LeVJEPA Mode A | 1.11 ± 0.06 |
| R3 | LeVJEPA Mode B | 0.95 ± 0.15 |

In this setup, temporal context from the encoder does not help. Details are in `REPORT.pdf`.

**What changed in the code:**

| Area | Files |
|---|---|
| Encoder wrapper | `models/encoder/levjepa.py`; configs `configs/encoder/levjepa_mode{A,B}.yaml` |
| Bonus encoder | `models/encoder/dino_layers.py`, config `dino_layers_patch.yaml` |
| Forced training config | `configs/train_cube_1gpu_forced.yaml` |
| Policy changes | SDPA attention in `models/vq_behavior_transformer/gpt.py`; layer fusion in `bet.py` |
| Mode B hooks | `utils/inference.py`, `train_policy.py` |
| fp16 features and in-place padding | `datasets/core.py` |
| Tests | `tests/` |
| Tools | `scripts/`, `scripts/tools/` |

### What is not in this repository

- **LeVJEPA code and weights.** They are CC BY-NC 4.0 and are not vendored:
  - code: `https://github.com/MLO-lab/LeVJEPA` at commit `a748e0f`;
  - checkpoint: `galilai-group/LeVJEPA-1.5-Large` at HF commit `7479a97b`;
  - `model.safetensors` sha256 `97865db825d8ca2b0d39e66cd12d2d41477e9304ab959116cbcddc1c0206f820`.
- **Datasets**: `gaoyuezhou/patch-policy-datasets` at HF commit `1bf160e2`.
- **`outputs/`**: model checkpoints and cached features.

### FuseReg (bonus)

The layer-subset regulariser is implemented from the paper, arXiv 2609.31620 v1, Sec. 3.2: `sample_fusion_mask` and `_fuse_layers` in `bet.py`, tested in `tests/test_layer_fusion.py`.

The official repository was read only for comparison and is not used as code: `Hongyang-Du/FuseReg`, main at `b8fb39c` (8 Dec 2026), file `src/stage1/combine.py`. It differs from the paper in three ways: it repairs empty draws uniformly, adds a final-layer surrogate loss, and defaults to p = 0.3.

### Setup (NVIDIA GB10, aarch64, CUDA 13; shared machine, everything under `~/lazar_zadatak`)

```bash
conda create -p ~/lazar_zadatak/.env python=3.12 -y
git clone -b levjepa-integration https://github.com/LazarVilotic/patch_policy.git ~/lazar_zadatak/patch_policy
cd ~/lazar_zadatak/patch_policy
bash scripts/setup_env.sh        # torch cu130 + packages; frozen list: logs/env_freeze.txt
bash scripts/download_data.sh    # Push-T + Cube datasets, LeVJEPA checkpoint, sha256 and HF commits
git clone https://github.com/MLO-lab/LeVJEPA.git ~/lazar_zadatak/LeVJEPA && git -C ~/lazar_zadatak/LeVJEPA checkout a748e0f
cp scripts/env.sh scripts/run_train.sh ~/lazar_zadatak/
mkdir -p ~/lazar_zadatak/tools ~/lazar_zadatak/logs && cp scripts/tools/mem_watch.sh scripts/tools/ts.py ~/lazar_zadatak/tools/
# set dataset_root (and save_path) in configs/env_vars/env_vars.yaml, as in the upstream instructions below
source ~/lazar_zadatak/env.sh    # activates the env, sets MUJOCO_GL, LEVJEPA_*; cd's into the repo
```

The LeVJEPA token statistics used by the wrapper are computed on training-split frames only:

```bash
for m in A B; do
  python scripts/tools/levjepa_token_stats.py --mode $m --device cuda --encoder_dtype bfloat16 \
      --out $LEVJEPA_STATS/levjepa_mode${m}_bf16_stats.pt
done
```

### Commands for every number in the report

All commands run from `~/lazar_zadatak/patch_policy` after `source ~/lazar_zadatak/env.sh`.

- Training writes `outputs/<run>/` and `~/lazar_zadatak/logs/<run>.log`.
- `collect_results.py` writes `~/lazar_zadatak/results/`; the `results/` folder here is a copy of it.

**Part 0: smoke test, timing, compute plan**

| Number | Command | Log |
|---|---|---|
| Push-T smoke test | `bash scripts/run_pusht_smoke.sh` | `logs/pusht_smoke.log` |
| Cube cost per epoch and evaluation, peak memory (≈101 GPU-h per unchanged run) | `bash scripts/run_cube_timing.sh` | `logs/cube_timing.log`, `logs/cube_timing_mem.csv` |
| SDPA equivalence and speed; bf16 trunk speed-up (2.14×) | `python scripts/tools/bench_sdpa.py`; `python scripts/tools/bench_precision.py` | `logs/bench_sdpa.log`, `logs/bench_precision.log` |

**Part 1**

| Number | Command |
|---|---|
| Q8: evaluation seeding has no effect | `python scripts/tools/check_eval_seeds.py` |

**Part 2: tests and diagnostics**

| Number | Command | Log |
|---|---|---|
| All 45 tests (T1-T5, Mode B rules, token stats, fp16, SDPA, fusion) | `LEVJEPA_TEST_DEVICE=cuda python -m pytest tests/ -q -p no:cacheprovider` | `logs/tests_bonus.log` |
| T1 values | `LEVJEPA_TEST_DEVICE=cuda python -m pytest tests/test_levjepa_encoder.py -q -s` | `logs/T1_levjepa_encoder.log` |
| T2, T3, T5 values | `LEVJEPA_TEST_DEVICE=cuda python -m pytest tests/test_levjepa_temporal.py tests/test_precompute_parity.py -k "not eviction" -v -s` | `logs/T2_T3_T5.log` |
| T3' (eviction) | `LEVJEPA_TEST_DEVICE=cuda python -m pytest tests/test_levjepa_temporal.py -k eviction -s` | `logs/T3_eviction.log` |
| T4 (bf16 train/rollout parity) and T5 | `LEVJEPA_TEST_DEVICE=cuda python -m pytest tests/test_levjepa_modeB.py tests/test_precompute_parity.py -k "T4 or T5" -s` | `logs/T4_T5_bf16.log` |
| LeVJEPA encoder cost (Mode A 79 ms / Mode B 488 ms per step; fp32 reference) | `python scripts/tools/bench_levjepa_encoder.py`; `python scripts/tools/bench_levjepa_encoder.py --encoder_dtype float32` | `logs/bench_levjepa_encoder.log`, `logs/bench_levjepa_encoder_fp32.log` |
| D1-D3, Figures B.1 and B.2 | `python scripts/tools/diagnostics.py --device cuda --encoder_dtype bfloat16 --out ~/lazar_zadatak/diagnostics_bf16` | `logs/diagnostics_bf16.log`, `results/diagnostics_bf16/` (fp32 check: `results/diagnostics_fp32/`) |

**Part 3: training runs (R1-R4)**

All runs use `configs/train_cube_1gpu_forced.yaml`, 40 epochs. The queues ran them in order:

- `scripts/queue_r1.sh`: R1 seeds 2 and 3 after seed 1;
- `scripts/queue_main.sh`: R2, R3, R4.

Single runs:

```bash
bash ~/lazar_zadatak/run_train.sh R1_dinov2_s1 1                      # seeds 2, 3: R1_dinov2_s2 2, R1_dinov2_s3 3
bash ~/lazar_zadatak/run_train.sh R2_levjepa_modeA_s1 1 encoder=levjepa_modeA
bash ~/lazar_zadatak/run_train.sh R3_levjepa_modeB_s1 1 encoder=levjepa_modeB
bash ~/lazar_zadatak/run_train.sh R4_levjepa_modeB_w1_s1 1 encoder=levjepa_modeB window_size=1 goal_window_size=1 eval_window_size=1
bash ~/lazar_zadatak/run_train.sh A_dinov2_actscale1_s1 1 model.act_scale=1   # act_scale ablation ("what did not work")
```

**Evaluation and result tables**

| Number | Command |
|---|---|
| Unbiased evaluation (100 fixed initial states, reset seeds 100000-100099), per run | `python scripts/tools/eval_unbiased.py outputs/<run> --episodes 100`, or `bash scripts/queue_eval.sh` for all R1-R4 |
| Results table, `results.csv`, learning curves, GPU-h, memory, feature size | `python scripts/tools/collect_results.py --out ~/lazar_zadatak/results --include_discarded` |
| Q9 tests, pooled seed SD, MDE, logged-max bias; B3 tests; Q13 outcome counters and Fisher test; re-evaluation noise | `python scripts/tools/analysis_stats.py --outputs outputs --runs_json ~/lazar_zadatak/results/runs.json` |
| VQ codebook use: collapse at `act_scale` 500 vs the ablation | `python scripts/tools/check_vq_codes.py outputs/R1_dinov2_s1 --checkpoint model_final.pt`, then the same for `outputs/A_dinov2_actscale1_s1` (`notes/vq_codes_ablation.md`) |

The two discarded fp32 runs (`discarded_R2_levjepa_modeA_s1_fp32`, `discarded_R3_levjepa_modeB_s1_fp32`) ran at commit `43ba0ef`, before the encoder moved to bf16. Their folders were renamed afterwards.

**Part 4: analysis**

| Number | Command | Log |
|---|---|---|
| Q12: parameters and batch-1 / batch-10 latency | `python scripts/tools/q12_params_latency.py R1_dinov2_s1 R2_levjepa_modeA_s1 R3_levjepa_modeB_s1 B3b_dinolayers_mean_s1` | `logs/q12_params_latency.log` |
| Q13: 12 failure videos per configuration (seed 1) and the re-evaluations | `bash scripts/queue_failures.sh`, i.e. `eval_unbiased.py outputs/<run> --episodes 100 --failure_videos 12` | `logs/queue_failures.log` |
| Q13 contact sheets | `python scripts/tools/failure_contact_sheets.py --out ~/lazar_zadatak/results/failure_sheets outputs/R1_dinov2_s1 outputs/R2_levjepa_modeA_s1 outputs/R3_levjepa_modeB_s1 outputs/R4_levjepa_modeB_w1_s1` | |

The Q13 failure categories were labelled by watching the videos. The shuttling counts used for the Fisher test are written in `analysis_stats.py`.

**Bonus: layer fusion, DINOv2 blocks 6, 8, 10, 12**

`bash scripts/queue_bonus.sh` ran the ablation, the four runs below, their unbiased evaluation and the B4 rollouts. Single steps:

```bash
python scripts/tools/bench_dino_layers.py                                   # B5 -> logs/bench_dino_layers.log
bash ~/lazar_zadatak/run_train.sh B3b_dinolayers_mean_s1 1 encoder=dino_layers_patch model.fusion_p=0.0   # (b); seed 2: _s2 2
bash ~/lazar_zadatak/run_train.sh B3c_dinolayers_p05_s1  1 encoder=dino_layers_patch model.fusion_p=0.5   # (c); seed 2: _s2 2
python scripts/tools/eval_unbiased.py outputs/B3b_dinolayers_mean_s1 --episodes 100                      # B3, all 4 layers
python scripts/tools/eval_unbiased.py outputs/B3b_dinolayers_mean_s1 --episodes 100 --fusion_subset 0    # B4
```

For B4, `--fusion_subset` takes indices into (6, 8, 10, 12). The queue ran `0`, `1`, `2`, `3`, `2,3` and `0,1`, which are layers 6, 8, 10, 12, 10+12 and 6+8. Variant (a) is R1 seeds 1 and 2.

**Report**

```bash
cd report && xelatex main.tex && xelatex main.tex && cp main.pdf ../REPORT.pdf
```

`report/appendix_*.tex` are generated from the author's notes with pandoc. They are committed, so the PDF builds from this folder alone.

---

*Below: the original Patch Policy README.*

## Getting Started

1. [Setup](#setup)
2. [Datasets](#datasets)
3. [Training a policy](#training-a-policy)
4. [Choosing the visual encoder](#choosing-the-visual-encoder)

## Setup

Create the conda environment (this installs everything, including the CUDA build of PyTorch):

```
conda env create -f conda_env.yml
conda activate patch-policy
```

Tested on Ubuntu 22.04 with CUDA 12.8. To log training runs, log in to Weights & Biases with `wandb login` (or set `export WANDB_MODE=disabled` to turn logging off). In `./configs/env_vars/env_vars.yaml`, set `wandb_entity` to your wandb username.

### Intel XPU Support

Patch Policy training and LIBERO Goal evaluation are supported on Intel GPUs
through the PyTorch XPU backend. The simulator runs on the CPU, while the
frozen visual encoder and policy run on `xpu:0` through Accelerate.

**Requirements**

- Python 3.12
- PyTorch `2.13.0+xpu`
- A supported Intel GPU with the matching Intel GPU runtime and oneAPI drivers
- The LIBERO assets configured as described below

The repository's `conda_env.yml` installs CUDA PyTorch. Keep that environment
for CUDA and create the separate XPU environment from `conda_env_xpu.yml`:

```bash
conda env create -f conda_env_xpu.yml
conda activate patch-policy-xpu
```

The validated XPU environment uses Python 3.12, PyTorch `2.13.0+xpu`, Accelerate `1.14.0`,
MuJoCo `3.2.7`, and robosuite `1.4.1`.

Verify the backend before starting a run:

```bash
python -c "import torch; print(torch.__version__, torch.xpu.is_available())"
```

Download and unpack the datasets as described in [Datasets](#datasets), then
run the LIBERO Goal configuration with `device=xpu`:

```bash
MUJOCO_GL=egl WANDB_MODE=disabled python -u train_policy.py \
   --config-name train_libero_goal_1gpu \
   device=xpu \
   env_vars.dataset_root=/path/to/patch_policy_datasets \
   env_vars.save_path=/path/to/patch_policy_outputs \
   epochs=10 eval_on_env_freq=5 num_env_evals=10 num_final_evals=50 num_envs=5 \
   +dataset.subset_fraction=1.0
```

The XPU path was validated on the LIBERO Goal task with 10 tasks and one
episode per final evaluation. The run produced loadable `model_final.pt`
checkpoints and finite actions, with 50% final-evaluation success; an
epoch-10 evaluation reached 100%. The validation run used `subset_fraction=1.0` and
5 parallel environments. Simulation remains CPU/EGL, and `WANDB_MODE=disabled`
can be used when W&B logging is not configured.

## Datasets

The datasets for all four simulation environments are hosted on the Hugging Face Hub:
[**gaoyuezhou/patch-policy-datasets**](https://huggingface.co/datasets/gaoyuezhou/patch-policy-datasets).

| Environment    | Folder (after unzip) | Zip size |
| -------------- | -------------------- | -------- |
| Push-T         | `pusht_dataset`      | 61 MB    |
| Cube           | `cube_dataset`       | 2.2 GB   |
| LIBERO Goal    | `libero_dataset`     | 7.7 GB   |
| Block Pushing  | `block_push_dataset` | 5.9 GB   |

### Download

1. Install the Hugging Face Hub CLI:
   ```
   pip install "huggingface_hub==0.36.2"
   ```
2. Download the dataset repo to a local directory (this is the directory all four datasets will live in):
   ```
   huggingface-cli download gaoyuezhou/patch-policy-datasets \
     --repo-type dataset --local-dir patch_policy_datasets
   ```
   To download only a subset, add e.g. `--include "pusht_dataset.zip"`.
3. Unzip each dataset in place:
   ```
   cd patch_policy_datasets
   for f in *.zip; do unzip -q "$f"; done
   ```

### Point the code at the data

The dataloading code reads from a single `dataset_root` directory — no code changes are needed, you only set this path.

- In `./configs/env_vars/env_vars.yaml`, set `dataset_root` to the unzipped directory (e.g. the absolute path to `patch_policy_datasets`), and set `save_path` to where you want training/rollout results saved (e.g. the root directory of this repo).

The expected layout under `dataset_root` is:
```
patch_policy_datasets/
├── pusht_dataset/
├── cube_dataset/
├── libero_dataset/
└── block_push_dataset/
```

> **Note:** The `.pth`/`.npy`/`.pkl` files are loaded with `torch.load` / `numpy`, which unpickle data. Only use datasets you trust.

## Training a policy

Policy training and online evaluation both run through `train_policy.py`, driven by the configs in `configs/`. A run trains the policy on top of a **frozen visual encoder** and periodically rolls it out in the simulator.

```
python train_policy.py --config-name train_pusht        # Push-T
python train_policy.py --config-name train_blockpush    # Block Pushing
python train_policy.py --config-name train_cube         # Cube
MUJOCO_GL=egl python train_policy.py --config-name train_libero_goal   # LIBERO Goal
```

- **Diffusion policy** variants are available for every environment — append `_diffusion` to the config name (e.g. `train_pusht_diffusion`). The default configs use a VQ-BeT policy head.
- Checkpoints are written under `save_path`.

### Single-GPU configs

The config names above assume a node of 8 GPUs. We also provide `_1gpu` variants of
every config, tuned to fit within 32 GB of VRAM:

```
python train_policy.py --config-name train_pusht_1gpu
python train_policy.py --config-name train_blockpush_1gpu
python train_policy.py --config-name train_cube_1gpu
MUJOCO_GL=egl python train_policy.py --config-name train_libero_goal_1gpu
```

These runs use DINOv2 ViT-S (`dino_patch`) and precompute the frozen encoder's
features once at startup. Observation windows are shortened where memory requires
it — LIBERO Goal VQ-BeT drops from 10 to 2, and Cube from 5 to 2 — and batch sizes
are set per environment. `_diffusion` variants are available here too (e.g.
`train_pusht_diffusion_1gpu`).

Launcher configs for submitting to a SLURM cluster are in `configs/cluster/`.

### Choosing the visual encoder

The encoder is frozen and selected via the `encoder` config group (`configs/encoder/`); off-the-shelf encoders need no training. The default is DINOv2 patch features (`dino_patch`). Override it on the command line:

```
python train_policy.py --config-name train_pusht encoder=webssl_patch
python train_policy.py --config-name train_pusht encoder=vjepa2_patch
python train_policy.py --config-name train_pusht encoder=dinov3_patch
python train_policy.py --config-name train_pusht encoder=siglip2_patch
```

Each of these uses dense patch features. Two pooled variants are also provided for comparison: `*_patch_avg_pool` (patch tokens mean-pooled into a single vector) is available for every encoder above as well as `dino`, and `*_cls` (the CLS token instead of patch tokens) is available for `dino`, `dinov3`, and `webssl`. ResNet-18 baselines (`resnet18_imagenet`, `resnet18_random`) and pretrained [DynaMo](https://dynamo-ssl.github.io/) encoders are also supported — see `configs/encoder/` for the full list.

> **Note (DINOv3):** the DINOv3 weights are hosted in a gated Hugging Face repo. To use the `dinov3_*` encoders, request access at [facebook/dinov3-vits16plus-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vits16plus-pretrain-lvd1689m) and log in with `hf auth login` before launching.

## Citation

If you find our work useful, please consider citing:

```bibtex
@misc{zhou2026patchpolicyefficientembodied,
      title={Patch Policy: Efficient Embodied Control via Dense Visual Representations}, 
      author={Gaoyue Zhou and Zichen Jeff Cui and Ada Langford and Bowen Tan and Yann LeCun and Lerrel Pinto},
      year={2026},
      eprint={2607.18236},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2607.18236}, 
}
```
