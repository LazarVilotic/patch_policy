"""T5 (Part 2): in Mode A, precompute_embeddings=true and =false give the trunk the same inputs.

The two training paths of train_policy.py, built from the real config (train_cube_1gpu_forced with
encoder=levjepa_modeA) on real Cube episodes:
  true   TrajectoryEmbeddingDataset encodes whole episodes once (utils/inference.py:57-61), then
         TrajectorySlicerDataset cuts windows of stored tokens; short windows at an episode start
         repeat the tokens of frame 0 (core.py:175-178);
  false  TrajectorySlicerDataset cuts windows of raw frames (short ones repeat frame 0 itself) and
         the encoder runs on each window (train_policy.py:578-579).
In Mode A every frame is encoded on its own, so the two must agree, including the padded windows
at an episode start. (In Mode B they would not: Part 1, Q3/Q4.)

Needs the checkpoint (LEVJEPA_REPO, LEVJEPA_CKPT) and the Cube dataset of configs/env_vars. The
encoder runs on accelerate's device, as in train_policy.py; run with CUDA_VISIBLE_DEVICES= to keep
it on the CPU.
"""
import os

import pytest
import torch

REPO = os.environ.get("LEVJEPA_REPO")
CKPT = os.path.expanduser(os.environ.get("LEVJEPA_CKPT", ""))
CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
EPISODES = [0, 1]
ATOL = 1e-4


def compose_cfg():
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.2"):
        return compose("train_cube_1gpu_forced", overrides=["encoder=levjepa_modeA"])


@pytest.mark.checkpoint
@pytest.mark.skipif(not (REPO and os.path.isfile(CKPT)), reason="set LEVJEPA_REPO and LEVJEPA_CKPT")
def test_T5_modeA_precompute_matches_on_the_fly():
    import hydra
    from accelerate import Accelerator
    from datasets.core import TrajectoryEmbeddingDataset, TrajectorySlicerDataset, TrajectorySubset

    cfg = compose_cfg()
    if not os.path.isdir(str(cfg.dataset.data_directory)):
        pytest.skip(f"Cube dataset not found at {cfg.dataset.data_directory}")
    device = Accelerator().device
    encoder = hydra.utils.instantiate(cfg.encoder).to(device).eval()
    raw = TrajectorySubset(hydra.utils.instantiate(cfg.dataset), EPISODES)

    # exactly the slicer arguments of train_policy.py:288-298
    slicer_kwargs = dict(
        window=cfg.data.window_size,
        action_window=cfg.data.action_window_size,
        vqbet_get_future_action_chunk=cfg.data.vqbet_get_future_action_chunk,
        future_conditional=(cfg.data.goal_conditional == "future"),
        min_future_sep=cfg.data.action_window_size,
        future_seq_len=cfg.data.future_seq_len,
        use_libero_goal=False,
    )
    pre = TrajectorySlicerDataset(TrajectoryEmbeddingDataset(encoder, raw, device="cpu"), **slicer_kwargs)
    fly = TrajectorySlicerDataset(raw, **slicer_kwargs)
    assert pre.slices == fly.slices

    # every padded start window, then every 10th full window and the last one of each episode
    idx = [i for i, (_, s, e) in enumerate(fly.slices) if e - s < cfg.data.window_size]
    idx += list(range(0, len(fly.slices), 10)) + [len(fly.slices) - 1]
    idx = sorted(set(idx))
    worst = 0.0
    with torch.no_grad():
        for i in idx:
            obs_pre, act_pre, goal_pre = pre[i]
            obs_raw, act_fly, goal_fly = fly[i]
            obs_fly = encoder(obs_raw[None].to(device))[0].cpu()  # N T V C H W -> N T V P E
            assert obs_pre.shape == obs_fly.shape == (cfg.data.window_size, 1, 196, 1024)
            worst = max(worst, (obs_pre - obs_fly).abs().max().item())
            assert torch.equal(act_pre, act_fly) and torch.equal(goal_pre, goal_fly)
    n_padded = sum(1 for i in idx if fly.slices[i][2] - fly.slices[i][1] < cfg.data.window_size)
    print(f"\nT5: {len(idx)} windows from episodes {EPISODES} ({n_padded} padded at an episode start), "
          f"max |obs_true - obs_false| = {worst:.1e}; actions and goals identical")
    assert worst <= ATOL
