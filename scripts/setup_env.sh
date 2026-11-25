#!/bin/bash
# Option A environment setup for lazar_zadatak. Runs inside tmux; log: ~/lazar_zadatak/logs/setup_env.log
LOG=~/lazar_zadatak/logs/setup_env.log
mkdir -p ~/lazar_zadatak/logs
exec > >(tee -a "$LOG") 2>&1
echo "=== start $(date)"
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/lazar_zadatak/.env

echo "=== [1/4] torch (cu130, aarch64) $(date)"
pip install --progress-bar off torch torchvision --index-url https://download.pytorch.org/whl/cu130 \
  || { echo "!!! TORCH INSTALL FAILED"; exit 1; }

echo "=== [2/4] GPU check $(date)"
python - <<'PYEOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
print("arch list", torch.cuda.get_arch_list())
a = torch.randn(1024, 1024, device="cuda"); b = torch.randn(1024, 1024, device="cuda")
c = a @ b; torch.cuda.synchronize()
print("matmul max err vs cpu:", (c.cpu() - a.cpu() @ b.cpu()).abs().max().item())
PYEOF

echo "=== [3/4] Patch Policy packages $(date)"
PKGS='numpy<2 einops==0.8.2 omegaconf==2.3.0 hydra-core>=1.3.2 accelerate transformers==4.57.6 timm==1.0.27 huggingface_hub==0.36.2 gymnasium==1.1.1 mujoco==3.2.7 ogbench==1.2.1 dm_control==1.0.27 pymunk==6.8.0 shapely pygame opencv-python scikit-image scikit-learn zarr imageio imageio-ffmpeg diffusers matplotlib prettytable lxml cloudpickle absl-py pillow tqdm wandb pytest psutil safetensors'
if ! pip install --progress-bar off $PKGS; then
  echo "!!! bulk install failed, installing one by one"
  for p in $PKGS; do pip install --progress-bar off "$p" || echo "!!! FAILED: $p"; done
fi
pip install --progress-bar off gym==0.23.1 || pip install --progress-bar off gym==0.26.2 || echo "!!! FAILED: gym"
pip freeze > ~/lazar_zadatak/logs/env_freeze.txt

echo "=== [4/4] import and env checks $(date)"
cd ~/lazar_zadatak/patch_policy
export MUJOCO_GL=egl
python - <<'PYEOF'
import importlib, traceback
for m in ["train_policy", "datasets.cube", "datasets.pusht", "envs.pusht", "envs.cube.cube_env",
          "models.vq_behavior_transformer.bet", "models.encoder.dino", "utils.inference"]:
    try:
        importlib.import_module(m); print("import OK  ", m)
    except Exception as e:
        print("import FAIL", m, "->", type(e).__name__, e)
try:
    import gymnasium as gym, envs.cube.cube_env as ce
    env = ce.CubeWrapper(gym.make("cube-double-v1", reward_task_id=5, max_episode_steps=300, mode="task"), task_id=5)
    obs = env.reset()
    print("Cube env OK, obs", obs.shape, float(obs.min()), float(obs.max()))
except Exception:
    print("Cube env FAIL"); traceback.print_exc()
PYEOF
echo "=== done $(date)"
