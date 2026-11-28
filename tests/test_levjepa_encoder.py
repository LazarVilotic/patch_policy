"""T1 (Part 2): the LeVJEPA wrapper (models/encoder/levjepa.py) calls the model correctly.

- shapes for a 16-frame clip at 224 px, and the repo's encoder contract [..., C, H, W] -> [..., P, E];
- ImageNet normalisation is applied exactly once;
- inputs outside [0, 1] are rejected.

Two tiers:
- tiny: a ViT-Tiny with random weights from the same LeVJEPA code, to check the wrapper logic in
  seconds (needs LEVJEPA_REPO);
- checkpoint: the released LeVJEPA-1.5-Large weights (needs LEVJEPA_REPO and LEVJEPA_CKPT; marked
  `checkpoint`). Runs on CPU unless LEVJEPA_TEST_DEVICE is set (e.g. cuda).

    source ~/lazar_zadatak/env.sh && python -m pytest tests/test_levjepa_encoder.py -v
"""
import os

import pytest
import torch

from models.encoder.levjepa import LeVJEPAEncoder

REPO = os.environ.get("LEVJEPA_REPO")
CKPT = os.path.expanduser(os.environ.get("LEVJEPA_CKPT", ""))
DEVICE = os.environ.get("LEVJEPA_TEST_DEVICE", "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)  # written out here, not imported, on purpose
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

needs_repo = pytest.mark.skipif(not REPO, reason="set LEVJEPA_REPO to a LeVJEPA checkout")
needs_ckpt = pytest.mark.skipif(not (REPO and os.path.isfile(CKPT)),
                                reason="set LEVJEPA_REPO and LEVJEPA_CKPT (model.safetensors)")
checkpoint = pytest.mark.checkpoint


def images(*leading, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(*leading, 3, 224, 224, generator=g).to(DEVICE)


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return LeVJEPAEncoder(None, REPO, name="vit_tiny").to(DEVICE)


@pytest.fixture(scope="module")
def real():
    return LeVJEPAEncoder(CKPT, REPO).to(DEVICE)


# ---------------------------------------------------------------- tiny model (wrapper logic)

@needs_repo
def test_clip_shapes_tiny(tiny):
    with torch.no_grad():
        cls, patches = tiny.encode_clip(images(2, 16))
    assert cls.shape == (2, 192) and patches.shape == (2, 16, 196, 192)


@needs_repo
@pytest.mark.parametrize("use_cls,n_tokens", [(False, 196), (True, 197)])
def test_contract_shapes_tiny(use_cls, n_tokens):
    """Leading dims are preserved (e.g. N, T, V as in train_policy.py) and each one is its own image."""
    torch.manual_seed(0)
    enc = LeVJEPAEncoder(None, REPO, name="vit_tiny", use_cls=use_cls).to(DEVICE)
    x = images(2, 3, 1)
    with torch.no_grad():
        out = enc(x)
        single = enc(x[1, 2])  # one image alone gives the same tokens as inside the batch
    assert out.shape == (2, 3, 1, n_tokens, 192)
    assert torch.allclose(out[1, 2], single, atol=1e-5)


@needs_repo
def test_normalisation_applied_exactly_once(tiny):
    """What reaches the LeVJEPA model must be (x - mean) / std of the [0, 1] input: not x, and not
    the normalisation applied twice."""
    seen = {}
    hook = tiny.encoder.register_forward_pre_hook(lambda m, args: seen.update(x=args[0].detach()))
    x = images(1, 2)
    try:
        with torch.no_grad():
            tiny.encode_clip(x)
    finally:
        hook.remove()
    once = (x - MEAN.to(DEVICE)) / STD.to(DEVICE)
    twice = (once - MEAN.to(DEVICE)) / STD.to(DEVICE)
    assert torch.allclose(seen["x"], once, atol=1e-6)
    assert not torch.allclose(seen["x"], twice, atol=1e-2)  # the test can tell once from twice
    assert not torch.allclose(seen["x"], x, atol=1e-2)      # and from not normalising at all


@needs_repo
@pytest.mark.parametrize("bad", [-0.01, 1.01, 255.0])
def test_rejects_inputs_outside_unit_range(tiny, bad):
    x = images(1, 1)
    x[0, 0, 0, 0, 0] = bad
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        tiny.encode_clip(x)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        tiny(x[0])


@needs_repo
def test_accepts_unit_range_bounds(tiny):
    x = images(2)
    x[0].zero_()
    x[1].fill_(1.0)
    with torch.no_grad():
        assert tiny(x).shape == (2, 196, 192)


# ---------------------------------------------------------------- released checkpoint

@checkpoint
@needs_ckpt
def test_model_settings_real(real):
    vit = real.encoder.vit
    assert vit.attn_mode == "block_causal"  # not stored in the weights, so checked explicitly
    assert vit.tubelet_size == 1 and vit.token_drop_rate == 0 and vit.pos_embed is None  # RoPE
    assert not real.training and not vit.training
    real.train()  # a caller switching to train mode must not change the frozen backbone
    assert not vit.training
    real.eval()
    assert (real.output_dim, real.n_patches) == (1024, 196)
    n_params = sum(p.numel() for p in vit.parameters())
    assert 300e6 < n_params < 306e6, n_params  # ViT-L/16, 303M


@checkpoint
@needs_ckpt
def test_clip_shapes_real(real):
    """The pretraining input: one 16-frame clip at 224 px."""
    with torch.no_grad():
        cls, patches = real.encode_clip(images(1, 16))
    assert cls.shape == (1, 1024) and patches.shape == (1, 16, 196, 1024)
    assert torch.isfinite(patches).all() and torch.isfinite(cls).all()
    assert patches.std(dim=2).mean() > 0  # tokens of a frame are not all identical


@checkpoint
@needs_ckpt
def test_wrapper_matches_reference_loader_real(real):
    """Wrapper on [0, 1] input == LeVJEPA's own loader (README usage) on manually ImageNet-normalised
    input: same weights, same attention mode, normalisation exactly once."""
    from legacy.encoder import load_legacy_encoder  # importable once the wrapper has been built

    ref = load_legacy_encoder(CKPT, name="vit_large", num_frames=16).to(DEVICE)
    x = images(1, 2, seed=1)
    with torch.no_grad():
        cls, patches = real.encode_clip(x)
        cls_ref, patches_ref, _ = ref((x - MEAN.to(DEVICE)) / STD.to(DEVICE))
        tokens = real(x[0])  # contract path: the 2 frames as 2 independent images
    assert torch.allclose(cls, cls_ref, atol=1e-4) and torch.allclose(patches, patches_ref, atol=1e-4)
    assert tokens.shape == (2, 196, 1024)
    # frame 0 of a clip sees only itself (block-causal), so it equals the frame encoded alone
    assert torch.allclose(tokens[0], patches[0, 0], atol=1e-4)


@checkpoint
@needs_ckpt
def test_config_mismatch_is_rejected():
    with pytest.raises(ValueError, match="n_patches"):
        LeVJEPAEncoder(CKPT, REPO, n_patches=256)
