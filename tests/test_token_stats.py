"""Token standardisation in the LeVJEPA wrapper (token_stats; motivated by D1).

Every returned token is (raw token - mean) / std with the fixed per-dimension numbers of the stats
file, in all three entry points, so T4/T5 (same tokens in every path) still hold; stats of the other
mode are refused.
"""
import os

import pytest
import torch

from models.encoder.levjepa import LeVJEPAEncoder

REPO = os.environ.get("LEVJEPA_REPO")
pytestmark = pytest.mark.skipif(not REPO, reason="set LEVJEPA_REPO to a LeVJEPA checkout")


def stats_file(tmp_path, mode, E=192):
    g = torch.Generator().manual_seed(3)
    path = tmp_path / f"stats_{mode}.pt"
    torch.save({"mode": mode, "mean": torch.randn(E, generator=g),
                "std": torch.rand(E, generator=g) + 0.1}, path)
    return str(path)


def tiny(mode, stats=None):
    torch.manual_seed(0)
    return LeVJEPAEncoder(None, REPO, name="vit_tiny", mode=mode, token_stats=stats)


def frames(T, n=1, seed=0):
    return torch.rand(T, n, 3, 224, 224, generator=torch.Generator().manual_seed(seed))


def test_mode_A_tokens_are_standardised(tmp_path):
    path = stats_file(tmp_path, "A")
    raw, std = tiny("A"), tiny("A", path)
    s = torch.load(path)
    x = frames(3)
    with torch.no_grad():
        expected = (raw(x) - s["mean"]) / s["std"]
        assert torch.allclose(std(x), expected, atol=1e-5)
        assert torch.allclose(std.encode_episode(x), expected, atol=1e-5)
        std.reset_history()
        assert torch.allclose(std.encode_step(x), expected, atol=1e-5)


def test_mode_B_paths_still_agree_with_stats(tmp_path):
    path = stats_file(tmp_path, "B")
    raw, std = tiny("B"), tiny("B", path)
    s = torch.load(path)
    a, b = frames(24, seed=1), frames(24, seed=2)
    with torch.no_grad():
        ep_a = std.encode_episode(a)
        assert torch.allclose(ep_a, (raw.encode_episode(a) - s["mean"]) / s["std"], atol=1e-4)
        std.reset_history()
        for t in range(24):
            out = std.encode_step(torch.stack([a[t, 0], b[t, 0]])[:, None])
            assert torch.allclose(out[0], ep_a[t], atol=1e-4), t


def test_stats_of_the_other_mode_are_refused(tmp_path):
    with pytest.raises(ValueError, match="mode"):
        tiny("B", stats_file(tmp_path, "A"))
