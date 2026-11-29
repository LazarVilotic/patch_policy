"""LeVJEPA Mode B (Part 2): the clip rule, and T4.

Mode B (models/encoder/levjepa.py): the tokens of frame t are the last-frame tokens of the causal
clip o_{t-s(K-1)}, ..., o_t (K = 8, s = 3), shorter at an episode start. Precompute calls
encode_episode, rollout calls encode_step / reset_history.

Tiny tier (random-weight ViT-Tiny, synthetic frames, seconds): the rule itself, encode_step ==
encode_episode, reset behaviour, misuse fails loudly, Mode A unchanged.

T4 (released checkpoint, real Cube episodes): for a recorded episode, the tokens the training path
stores (TrajectoryEmbeddingDataset -> utils/inference.py -> encode_episode) equal the tokens the
rollout path computes frame by frame (encode_step, as in train_policy.eval_on_env), for t up to
twice the clip span; and again after reset_history() with the episodes swapped between envs.
Without the reset the tokens differ, so the test can see a missing reset.

    CUDA_VISIBLE_DEVICES= python -m pytest tests/test_levjepa_modeB.py -v -s
"""
import os

import pytest
import torch

from models.encoder.levjepa import LeVJEPAEncoder, clip_indices

REPO = os.environ.get("LEVJEPA_REPO")
CKPT = os.path.expanduser(os.environ.get("LEVJEPA_CKPT", ""))
CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
needs_repo = pytest.mark.skipif(not REPO, reason="set LEVJEPA_REPO to a LeVJEPA checkout")
ATOL = 1e-4


def test_clip_rule():
    assert clip_indices(0, 8, 3) == [0]
    assert clip_indices(5, 8, 3) == [2, 5]
    assert clip_indices(21, 8, 3) == [0, 3, 6, 9, 12, 15, 18, 21]
    assert clip_indices(30, 8, 3) == [9, 12, 15, 18, 21, 24, 27, 30]
    assert clip_indices(4, 1, 3) == [4]  # K = 1: Mode A as a special case


def tiny(mode, **kw):
    torch.manual_seed(0)
    return LeVJEPAEncoder(None, REPO, name="vit_tiny", mode=mode, **kw)


def frames(T, n=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(T, n, 3, 224, 224, generator=g)  # (T, V or N, C, H, W)


@needs_repo
def test_encode_episode_follows_the_rule():
    enc = tiny("B", clips_per_batch=5)  # small batches: exercises grouping and chunking
    x = frames(26)
    with torch.no_grad():
        out = enc.encode_episode(x)
        assert out.shape == (26, 1, 196, 192)
        for t in (0, 1, 5, 20, 21, 25):
            _, patches = enc.encode_clip(x[clip_indices(t, 8, 3), 0][None])
            assert torch.allclose(out[t, 0], patches[0, -1], atol=1e-5), t


@needs_repo
def test_encode_step_matches_encode_episode_and_reset():
    enc = tiny("B")
    a, b = frames(26, seed=1), frames(26, seed=2)
    with torch.no_grad():
        ep_a, ep_b = enc.encode_episode(a), enc.encode_episode(b)
        enc.reset_history()
        steps = [enc.encode_step(torch.stack([a[t, 0], b[t, 0]])[:, None]) for t in range(26)]
        for t, s in enumerate(steps):  # envs (a, b) step by step == episodes encoded at once
            assert torch.allclose(s[0], ep_a[t], atol=1e-5) and torch.allclose(s[1], ep_b[t], atol=1e-5)
        no_reset = enc.encode_step(torch.stack([b[0, 0], a[0, 0]])[:, None])
        enc.reset_history()
        with_reset = enc.encode_step(torch.stack([b[0, 0], a[0, 0]])[:, None])
    assert torch.allclose(with_reset[0], ep_b[0], atol=1e-5)
    assert (no_reset[0] - ep_b[0]).abs().max() > 1e-3  # without the reset, old frames leak in


@needs_repo
def test_mode_B_misuse_fails_loudly():
    enc = tiny("B")
    with pytest.raises(RuntimeError, match="encode_episode"):
        enc(frames(2))  # the on-the-fly path (precompute_embeddings=false) calls forward
    with torch.no_grad():
        enc.encode_step(frames(1, n=2)[0][:, None])
        with pytest.raises(RuntimeError, match="reset_history"):
            enc.encode_step(frames(1, n=3)[0][:, None])  # different number of envs, no reset


@needs_repo
def test_mode_A_entry_points_are_forward():
    enc = tiny("A")
    x = frames(4)
    with torch.no_grad():
        assert torch.equal(enc.encode_episode(x), enc(x))
        enc.reset_history()
        assert torch.equal(enc.encode_step(x[:, 0][:, None]), enc(x[:, 0][:, None]))


# ---------------------------------------------------------------- T4, released checkpoint

class FirstFrames:
    """The first n frames of every episode of a trajectory dataset. Mode B tokens of frame t depend
    on frames <= t only, so truncating an episode does not change them (and keeps the test short)."""

    def __init__(self, dataset, n):
        self.dataset, self.n = dataset, n

    def get_seq_length(self, idx):
        return min(self.n, self.dataset.get_seq_length(idx))

    def __getitem__(self, idx):
        return [x[: self.get_seq_length(idx)] for x in self.dataset[idx]]

    def __len__(self):
        return len(self.dataset)


@pytest.mark.checkpoint
@pytest.mark.skipif(not (REPO and os.path.isfile(CKPT)), reason="set LEVJEPA_REPO and LEVJEPA_CKPT")
def test_T4_training_tokens_equal_rollout_tokens():
    import hydra
    from accelerate import Accelerator
    from hydra import compose, initialize_config_dir
    from datasets.core import TrajectoryEmbeddingDataset, TrajectorySubset

    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.2"):
        cfg = compose("train_cube_1gpu_forced", overrides=["encoder=levjepa_modeB"])
    if not os.path.isdir(str(cfg.dataset.data_directory)):
        pytest.skip(f"Cube dataset not found at {cfg.dataset.data_directory}")
    device = Accelerator().device
    # float32 output so that the comparison is not hidden behind float16 rounding
    enc = hydra.utils.instantiate(cfg.encoder, output_dtype="float32").to(device).eval()
    span = enc.history_len  # 22 frames
    T = 2 * span + 1        # t = 0 .. 2 x clip span
    episodes = FirstFrames(TrajectorySubset(hydra.utils.instantiate(cfg.dataset), [0, 1]), T)

    stored = TrajectoryEmbeddingDataset(enc, episodes, device="cpu")  # training path
    tok = [stored[i][0] for i in range(2)]                            # (T, 1, 196, 1024) each
    raw = [episodes[i][0] for i in range(2)]                          # (T, 1, 3, 224, 224) each
    assert all(len(r) == T for r in raw)

    def rollout(order, steps, reset=True):
        if reset:
            enc.reset_history()
        worst = [0.0, 0.0]
        with torch.no_grad():
            for t in range(steps):
                obs = torch.stack([raw[e][t, 0] for e in order])[:, None].to(device)  # N V C H W
                out = enc.encode_step(obs).cpu()
                for n, e in enumerate(order):
                    worst[n] = max(worst[n], (out[n] - tok[e][t]).abs().max().item())
        return worst

    first = rollout([0, 1], T)
    swapped = rollout([1, 0], span + 1)  # the frames where a stale history would matter
    with torch.no_grad():  # continue without reset: the start of the next episodes sees old frames
        enc.reset_history()
        for t in range(span):
            enc.encode_step(torch.stack([raw[0][t, 0], raw[1][t, 0]])[:, None].to(device))
        leak = (enc.encode_step(torch.stack([raw[1][0, 0], raw[0][0, 0]])[:, None].to(device)).cpu()[0]
                - tok[1][0]).abs().max().item()
    print(f"\nT4: max |training - rollout| over t = 0..{T - 1}: envs (ep0, ep1) {first[0]:.1e}, "
          f"{first[1]:.1e}; after reset, swapped (ep1, ep0) over t = 0..{span}: {swapped[0]:.1e}, "
          f"{swapped[1]:.1e}; without reset, frame 0 of the next episode differs by {leak:.1e}")
    assert max(first + swapped) <= ATOL
    assert leak > 1e-3
