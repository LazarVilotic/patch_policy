"""T2 and T3 (Part 2): temporal properties of the LeVJEPA encoder, through the wrapper.

T2  causality: changing frame j leaves the patch tokens of frames 0..j-1 unchanged and changes the
    tokens of frame j and of every later frame. (The clip [cls] sees the whole clip, so it changes
    too: it is not a per-frame token when T > 1.)
T3  prefix consistency: the patch tokens of frames 0..k inside a long clip equal the tokens of the
    clip truncated to its first k+1 frames, for every k. This is what an exact KV-cache / streaming
    encoder (Part 1, Q6: I3) needs: past tokens never change when frames are appended.
T3' sliding window: when the oldest frame leaves the window, do the tokens of the remaining frames
    stay the same? Frame k encoded in the clip [0..k] vs in [1..k] (frame 0 dropped). A KV cache
    would keep the keys/values computed while frame 0 was there (and at positions counted from
    frame 0), so if these differ, a cache with eviction is not exact; it is not tested to pass but
    measured, and must show a difference far above round-off.

Max differences are printed (run with -s) so that they can go into the report.
Tiers as in test_levjepa_encoder.py: tiny random-weight ViT (needs LEVJEPA_REPO) and the released
checkpoint (needs LEVJEPA_CKPT, marked `checkpoint`); CPU unless LEVJEPA_TEST_DEVICE is set.
"""
import os

import pytest
import torch

from models.encoder.levjepa import LeVJEPAEncoder

REPO = os.environ.get("LEVJEPA_REPO")
CKPT = os.path.expanduser(os.environ.get("LEVJEPA_CKPT", ""))
DEVICE = os.environ.get("LEVJEPA_TEST_DEVICE", "cpu")
needs_repo = pytest.mark.skipif(not REPO, reason="set LEVJEPA_REPO to a LeVJEPA checkout")
needs_ckpt = pytest.mark.skipif(not (REPO and os.path.isfile(CKPT)),
                                reason="set LEVJEPA_REPO and LEVJEPA_CKPT (model.safetensors)")

SAME_ATOL = 1e-4   # "unchanged": float32 round-off only
CHANGED_MIN = 1e-3  # "changed": ~1000x the float32 round-off seen in T3 (~1e-6)


def clip(t, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, t, 3, 224, 224, generator=g).to(DEVICE)


@pytest.fixture(scope="module", params=[
    pytest.param("tiny", marks=needs_repo),
    pytest.param("real", marks=[needs_ckpt, pytest.mark.checkpoint]),
])
def encoder(request):
    if request.param == "tiny":
        torch.manual_seed(0)
        return LeVJEPAEncoder(None, REPO, name="vit_tiny").to(DEVICE)
    return LeVJEPAEncoder(CKPT, REPO).to(DEVICE)


def per_frame_max_diff(a, b):
    """(1, T, N, E) x2 -> max |a - b| per frame, as a list."""
    return (a - b).abs().amax(dim=(0, 2, 3)).tolist()


@pytest.mark.parametrize("j", [0, 3, 7])
def test_T2_causality(encoder, j):
    T = 8  # the Mode B clip length (Q6: K = 8)
    x = clip(T)
    y = x.clone()
    y[:, j] = clip(1, seed=1)[:, 0]  # replace frame j with a different image
    with torch.no_grad():
        cls_x, px = encoder.encode_clip(x)
        cls_y, py = encoder.encode_clip(y)
    d = per_frame_max_diff(px, py)
    print(f"\nT2 j={j}: max |diff| per frame {[f'{v:.1e}' for v in d]}, "
          f"cls {(cls_x - cls_y).abs().max().item():.1e}")
    assert all(v <= SAME_ATOL for v in d[:j]), f"an earlier frame changed: {d[:j]}"
    assert all(v >= CHANGED_MIN for v in d[j:]), f"frame j or a later one did not change: {d[j:]}"
    assert (cls_x - cls_y).abs().max() >= CHANGED_MIN  # [cls] attends to the whole clip


def test_T3_prefix_consistency(encoder):
    T = 16  # the pretraining clip length
    x = clip(T, seed=2)
    with torch.no_grad():
        _, full = encoder.encode_clip(x)
        worst = []
        for k in range(T):
            _, prefix = encoder.encode_clip(x[:, : k + 1])
            worst.append(max(per_frame_max_diff(full[:, : k + 1], prefix)))
    scale = full.abs().max().item()
    print(f"\nT3: max |diff| between frames 0..k of the 16-frame clip and the clip truncated to k+1, "
          f"per k: {[f'{v:.1e}' for v in worst]} (largest |token| {scale:.1f})")
    # float32 round-off, relative to the token scale: different clip lengths run different kernels
    # (on the GPU up to ~1e-4 with tokens up to ~26, i.e. ~4e-6 relative; 4e-5 on the CPU)
    assert max(worst) <= 2e-5 * scale, worst


def cube_clip(K=8, s=3):
    """K real Cube frames s apart (a Mode B clip) from episode 0, or None without the dataset."""
    try:
        import numpy as np
        from omegaconf import OmegaConf

        env_vars = OmegaConf.create({"env_vars": OmegaConf.load("configs/env_vars/env_vars.yaml")})
        obs = torch.load(os.path.join(str(env_vars.env_vars.datasets.cube), "obses", "episode_00000.pth"),
                         weights_only=False)
        frames = torch.from_numpy(np.asarray(obs[: s * (K - 1) + 1: s])).permute(0, 3, 1, 2).float() / 255.0
        return frames[None].to(DEVICE)
    except Exception:
        return None


def test_T3_sliding_window_eviction(encoder):
    """Frame k in the clip [0..k] vs in [1..k]: what dropping the oldest frame does to the others."""
    x = cube_clip()
    source = "Cube episode 0, frames 0, 3, ..., 21"
    if x is None:
        x, source = clip(8, seed=4), "random frames"
    with torch.no_grad():
        rel, mx = [], []
        for k in range(1, x.shape[1]):
            _, with0 = encoder.encode_clip(x[:, : k + 1])
            _, without0 = encoder.encode_clip(x[:, 1: k + 1])
            a, b = with0[0, -1], without0[0, -1]  # tokens of frame k, (196, E)
            rel.append(((a - b).norm() / (a - a.mean(0)).norm()).item())
            mx.append((a - b).abs().max().item())
    print(f"\nT3' ({source}): dropping frame 0 changes the tokens of frame k = 1..{x.shape[1] - 1} by "
          f"{[f'{v:.1%}' for v in rel]} of their variation (max |diff| {[f'{v:.2f}' for v in mx]})")
    assert min(mx) > 1e-3  # far above round-off: a KV cache with eviction would not be exact
