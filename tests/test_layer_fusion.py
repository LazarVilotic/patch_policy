"""Bonus: layer-subset fusion (FuseReg Sec. 3.2) in BehaviorTransformer, the K-layer DINOv2 encoder,
and the memory-saving padding in TrajectoryEmbeddingDataset.

Fusion (bet.py _fuse_layers / sample_fusion_mask): eval fuses the mean of all K layers (or of
fusion_eval_subset, for B4); training with p = 0 is the same deterministic mean; with p > 0 the mask
is non-empty, follows Bernoulli(1 - p)^K conditioned on non-empty, and is one subset per sample shared
by every timestep and patch of the window; averaged over masks the fused tokens are the full mean
(Lemma 1).
"""
import itertools
import math
import os

import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from datasets.core import TrajectoryEmbeddingDataset

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
K, P, E = 4, 6, 8  # small stand-ins for 4 layers x 256 patches x 384


def make_model(p):
    pytest.importorskip("accelerate")
    from models.vq_behavior_transformer.bet import BehaviorTransformer

    torch.manual_seed(0)
    return BehaviorTransformer(obs_dim=E, act_dim=2, goal_dim=0, views=1, vqvae_latent_dim=16, vqvae_n_embed=4,
                               vqvae_groups=2, vqvae_fit_steps=None, vqvae_iters=1, n_patches=P, n_layer=1,
                               n_head=2, n_embd=16, obs_window_size=3, act_window_size=2,
                               fusion_layers=K, fusion_p=p)


def obs(N=5, T=3, seed=0):
    return torch.randn(N, T, K * P, E, generator=torch.Generator().manual_seed(seed))


def layers(x):
    return x.reshape(*x.shape[:2], K, P, E)


def test_eval_is_the_mean_of_all_layers_or_of_the_subset():
    m = make_model(0.5)
    m.eval()
    x = obs()
    assert torch.allclose(m._fuse_layers(x), layers(x).mean(2), atol=1e-6)
    m.fusion_eval_subset = [1, 3]
    assert torch.allclose(m._fuse_layers(x), layers(x)[:, :, [1, 3]].mean(2), atol=1e-6)
    m.fusion_eval_subset = [3]  # a single layer: the last one alone
    assert torch.allclose(m._fuse_layers(x), layers(x)[:, :, 3], atol=1e-6)


def test_training_with_p0_is_the_deterministic_mean():
    m = make_model(0.0)
    m.train()
    x = obs()
    assert torch.allclose(m._fuse_layers(x), layers(x).mean(2), atol=1e-6)


def test_mask_law_is_bernoulli_conditioned_on_non_empty():
    m = make_model(0.5)
    torch.manual_seed(1)
    masks = m.sample_fusion_mask(200_000)
    r = masks.sum(1)
    assert (r > 0).all()
    q = 0.5
    norm = 1 - (1 - q) ** K
    for k in range(1, K + 1):  # P(R = k | R > 0)
        expected = math.comb(K, k) * q ** k * (1 - q) ** (K - k) / norm
        assert abs((r == k).float().mean().item() - expected) < 0.01, k
    assert (masks.float().mean(0) - masks.float().mean()).abs().max() < 0.01  # layers treated alike


def test_one_subset_per_sample_shared_across_the_window():
    m = make_model(0.5)
    m.train()
    torch.manual_seed(2)
    x = obs(N=64)
    fused = m._fuse_layers(x)
    subsets = [list(s) for r in range(1, K + 1) for s in itertools.combinations(range(K), r)]
    for n in range(x.shape[0]):  # the same subset explains every timestep and patch of sample n
        assert any(torch.allclose(fused[n], layers(x)[n, :, s].mean(1), atol=1e-5) for s in subsets), n


def test_mean_over_masks_is_the_full_mean_lemma_1():
    m = make_model(0.7)
    m.train()
    x = obs(N=1)
    torch.manual_seed(3)
    avg = torch.stack([m._fuse_layers(x) for _ in range(4000)]).mean(0)
    assert (avg - layers(x).mean(2)).abs().max() < 0.05


def test_padding_matches_pad_sequence():
    """The memory-saving padding gives exactly what pad_sequence gave."""
    g = torch.Generator().manual_seed(0)
    eps = [(torch.randn(t, 1, 3, 2, generator=g), torch.randn(t, 2, generator=g)) for t in (4, 7, 2)]

    class DS:
        def __getitem__(self, i):
            return eps[i]

        def __len__(self):
            return len(eps)

    ds = TrajectoryEmbeddingDataset(torch.nn.Identity(), DS(), device="cpu")
    for i in range(2):
        assert torch.equal(ds.data[i], pad_sequence([e[i] for e in eps], batch_first=True))


@pytest.mark.skipif(not os.path.isdir(os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_b48308a")),
                    reason="needs the cached DINOv2 hub repo")
def test_dino_layers_last_layer_is_the_r1_feature():
    from models.encoder.dino import DinoV2Encoder
    from models.encoder.dino_layers import DinoV2LayersEncoder

    single = DinoV2Encoder("dinov2_vits14", "x_norm_patchtokens").eval()
    multi = DinoV2LayersEncoder(layers=[6, 8, 10, 12], n_layers=4).eval()
    x = torch.rand(2, 1, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a, b = single(x), multi(x)
    assert b.shape == (2, 1, 4 * 256, 384) and b.dtype == torch.float16
    assert torch.allclose(b[..., 3 * 256:, :].float(), a, atol=2e-2)  # last block = R1's tokens (fp16)
    with pytest.raises(ValueError):
        DinoV2LayersEncoder(layers=[6, 8], n_layers=4)
