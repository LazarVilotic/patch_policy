# Activate the lazar_zadatak environment in the CURRENT terminal:
#   source ~/lazar_zadatak/env.sh
# (Deliberately not in ~/.bashrc: this account is shared.)
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/lazar_zadatak/.env
export MUJOCO_GL=egl                          # headless rendering
export HF_HOME=~/lazar_zadatak/.hf_cache      # keep Hugging Face downloads inside the project
export WANDB_MODE=offline                     # log locally, no wandb account needed
export LEVJEPA_REPO=~/lazar_zadatak/LeVJEPA   # LeVJEPA checkout @ a748e0f (configs/encoder/levjepa_*.yaml)
export LEVJEPA_CKPT=~/lazar_zadatak/checkpoints/LeVJEPA-1.5-Large/model.safetensors
export LEVJEPA_STATS=~/lazar_zadatak/checkpoints/levjepa_token_stats  # token_stats (levjepa_token_stats.py)
cd ~/lazar_zadatak/patch_policy
