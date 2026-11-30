"""T2 and T3 (Part 2): temporal properties of the LeVJEPA encoder, through the wrapper.

T2  causality: changing frame j leaves the patch tokens of frames 0..j-1 unchanged and changes the
    tokens of frame j and of every later frame. (The clip [cls] sees the whole clip, so it changes
    too: it is not a per-frame token when T > 1.)
T3  prefix consistency: the patch tokens of frames 0..k inside a long clip equal the tokens of the
    clip truncated to its first k+1 frames, for every k. This is what an exact KV-cache / streaming
    encoder (Part 1, Q6: I3) needs: past tokens never change when frames are appended.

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
