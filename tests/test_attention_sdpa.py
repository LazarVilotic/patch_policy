"""The fused attention in gpt.py (CausalSelfAttention.forward) must compute the same function as the
original masked_fill + softmax implementation it replaced, including the block-causal mask."""
import math

import torch
import torch.nn.functional as F

from models.vq_behavior_transformer.gpt import GPT, GPTConfig


def reference_attention(attn, x):
    """The original implementation (gpt.py @ 55ccb4f, lines 95-126)."""
    B, T, C = x.size()
    q, k, v = attn.c_attn(x).split(attn.n_embd, dim=2)
    k = k.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)
    q = q.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)
    v = v.view(B, T, attn.n_head, C // attn.n_head).transpose(1, 2)
    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
    att = att.masked_fill(attn.bias[:, :, :T, :T] == 0, float("-inf"))
    att = F.softmax(att, dim=-1)
    att = attn.attn_dropout(att)
    y = att @ v
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return attn.resid_dropout(attn.c_proj(y))


def _attn(n_patches=16, block_size=7):
    torch.manual_seed(0)
    cfg = GPTConfig(block_size=block_size, n_patches=n_patches, n_layer=1, n_head=4,
                    n_embd=64, dropout=0.0, input_dim=32, output_dim=8)
    return GPT(cfg).transformer.h[0].attn.eval()


def test_forward_and_grad_match_reference():
    attn = _attn()
    for timesteps in (1, 2, 5):  # short sequences use a prefix of the mask, as at rollout
        x = torch.randn(3, timesteps * 16, 64, requires_grad=True)
        y_new = attn(x)
        (g_new,) = torch.autograd.grad(y_new.pow(2).sum(), x)
        y_ref = reference_attention(attn, x)
        (g_ref,) = torch.autograd.grad(y_ref.pow(2).sum(), x)
        torch.testing.assert_close(y_new, y_ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(g_new, g_ref, rtol=1e-5, atol=1e-5)


def test_mask_is_block_causal():
    """Changing tokens of a later timestep must not change outputs of earlier timesteps."""
    attn = _attn()
    x = torch.randn(2, 3 * 16, 64)
    x2 = x.clone()
    x2[:, 32:] += 1.0  # perturb timestep 2 only
    y, y2 = attn(x), attn(x2)
    torch.testing.assert_close(y[:, :32], y2[:, :32])
    assert not torch.allclose(y[:, 32:], y2[:, 32:])
