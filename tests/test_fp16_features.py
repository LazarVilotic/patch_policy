"""float16 LeVJEPA features (configs/encoder/levjepa_*.yaml: output_dtype float16).

1. The wrapper returns float16 tokens equal to its float32 tokens rounded to float16.
2. The trunk (BehaviorTransformer from train_cube_1gpu_forced, bf16 autocast) gives the same
   predictions and loss for float16 inputs as for the same tokens in float32, because autocast
   rounds both to bfloat16 anyway. Without trunk_bf16 it fails loudly instead of running in a
   different precision.

    CUDA_VISIBLE_DEVICES= python -m pytest tests/test_fp16_features.py -v -s
"""
import os

import pytest
import torch

from models.encoder.levjepa import LeVJEPAEncoder

REPO = os.environ.get("LEVJEPA_REPO")
CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


@pytest.mark.skipif(not REPO, reason="set LEVJEPA_REPO to a LeVJEPA checkout")
def test_wrapper_returns_rounded_float16():
    torch.manual_seed(0)
    enc32 = LeVJEPAEncoder(None, REPO, name="vit_tiny")
    enc16 = LeVJEPAEncoder(None, REPO, name="vit_tiny", output_dtype="float16")
    enc16.load_state_dict(enc32.state_dict())
    x = torch.rand(2, 1, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        t32, t16 = enc32(x), enc16(x)
    assert t32.dtype == torch.float32 and t16.dtype == torch.float16
    assert torch.equal(t16, t32.half())


def build_policy(trunk_bf16):
    hydra = pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.2"):
        cfg = compose("train_cube_1gpu_forced", overrides=[
            "encoder=levjepa_modeA", "model.vqvae_iters=3", f"model.trunk_bf16={trunk_bf16}"])
    from accelerate import Accelerator

    device = Accelerator().device  # bet.py moves the fitted VQ-VAE to accelerate's device
    torch.manual_seed(0)
    model = hydra.utils.instantiate(cfg.model).to(device)
    W, A_w, A = cfg.window_size, cfg.action_window_size, cfg.env.act_dim
    g = torch.Generator().manual_seed(1)
    obs = (torch.randn(64, W, 196, 1024, generator=g) * 3).to(device)  # LeVJEPA-like scale
    act = (torch.rand(64, W + A_w - 1, A, generator=g) * 2 - 1).to(device)
    model.train()
    model(obs, None, act)  # epoch 0: collects action chunks for the VQ-VAE
    model.finish_epoch()   # fits it (3 iterations here)
    model.eval()           # BehaviorTransformer.train() returns None, so no chaining
    return model, obs, act


def test_trunk_same_result_for_float16_inputs():
    model, obs, act = build_policy(trunk_bf16=True)

    def run(x):  # the head samples its codes (torch.multinomial, bet.py:324): same seed each call
        torch.manual_seed(123)
        with torch.no_grad():
            return model(x, None, act)

    pred32, loss32, _ = run(obs)
    pred32b, loss32b, _ = run(obs)
    assert torch.equal(pred32, pred32b) and loss32 == loss32b  # control: the comparison is deterministic
    pred16, loss16, _ = run(obs.half())
    d_pred = (pred16 - pred32).abs().max().item()
    d_loss = abs(loss16.item() - loss32.item()) / abs(loss32.item())
    print(f"\nfp16 vs fp32 features through the bf16 trunk: max |pred diff| {d_pred:.1e} "
          f"(|pred| up to {pred32.abs().max().item():.2f}), relative loss diff {d_loss:.1e}")
    assert d_loss < 1e-3 and d_pred < 1e-2 * pred32.abs().max().item()


def test_fp32_trunk_rejects_float16_inputs():
    model, obs, act = build_policy(trunk_bf16=False)
    with pytest.raises(RuntimeError), torch.no_grad():
        model(obs.half(), None, act)
