"""Tests replacing the hand-written attention in gpt.py (CausalSelfAttention.forward, lines 95-126)
with torch's fused scaled_dot_product_attention using the SAME block-causal mask.
The repo is not modified: the replacement is patched in at runtime, only inside this script.
1) equivalence: same weights + same input -> compare GPT outputs and gradients (FP32)
2) speed: one full training step (fwd+bwd+opt) for original vs SDPA, FP32 and BF16."""
import os, sys, time, json, math
import torch, hydra
import torch.nn.functional as F
from omegaconf import OmegaConf
from hydra import initialize_config_dir, compose

REPO = os.path.expanduser("~/lazar_zadatak/patch_policy")
sys.path.insert(0, REPO)
OmegaConf.register_new_resolver("eval", eval, replace=True)
from models.vq_behavior_transformer import gpt as gptmod

ORIG_FORWARD = gptmod.CausalSelfAttention.forward

def sdpa_forward(self, x):
    B, T, C = x.size()
    q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
    q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
    k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
    v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
    mask = self.bias[:, :, :T, :T] != 0            # True = may attend (same mask as gpt.py:116)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                       dropout_p=self.attn_dropout.p if self.training else 0.0)
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return self.resid_dropout(self.c_proj(y))

def use(impl):
    gptmod.CausalSelfAttention.forward = ORIG_FORWARD if impl == "orig" else sdpa_forward

def build(P, E):
    with initialize_config_dir(config_dir=f"{REPO}/configs", version_base="1.2"):
        cfg = compose(config_name="train_cube_1gpu",
                      overrides=[f"encoder.n_patches={P}", f"encoder.output_dim={E}"])
    torch.manual_seed(0)
    model = hydra.utils.instantiate(cfg.model).cuda()
    model.vqvae_is_fit = True
    model.train()
    opt = model.configure_optimizers(weight_decay=cfg.optim.weight_decay,
                                     learning_rate=cfg.optim.lr, betas=cfg.optim.betas)
    W, Aw = cfg.window_size, cfg.action_window_size
    g = torch.Generator(device="cuda").manual_seed(1)
    obs = torch.randn(cfg.batch_size, W, P, E, device="cuda", generator=g)
    goal = torch.zeros(cfg.batch_size, W, 1, 1, device="cuda")
    act = torch.randn(cfg.batch_size, W + Aw - 1, cfg.env.act_dim, device="cuda", generator=g)
    return model, opt, obs, goal, act

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
print("dropout in attention:", end=" ")

# ---- 1) equivalence (FP32, DINOv2 shape) ----
model, opt, obs, goal, act = build(256, 384)
print(model._gpt_model.transformer.h[0].attn.attn_dropout.p)
gpt_net = model._gpt_model
res = {}
for impl in ["orig", "sdpa"]:
    use(impl)
    gpt_net.zero_grad()
    out = gpt_net(obs)                       # (B, W, 256): what the heads read
    out.pow(2).mean().backward()
    res[impl] = (out.detach().clone(), gpt_net.transformer.wte.weight.grad.detach().clone(),
                 gpt_net.transformer.h[0].attn.c_attn.weight.grad.detach().clone())
o0, g0, a0 = res["orig"]; o1, g1, a1 = res["sdpa"]
rel = lambda a, b: ((a - b).abs().max() / b.abs().max()).item()
print(json.dumps(dict(check="equivalence_fp32", out_max_abs=(o1 - o0).abs().max().item(),
                      out_rel=rel(o1, o0), grad_wte_rel=rel(g1, g0), grad_attn_rel=rel(a1, a0))), flush=True)
del model, opt, obs, goal, act, gpt_net, res
torch.cuda.empty_cache()

# ---- 2) speed ----
def step(model, opt, obs, goal, act, prec):
    opt.zero_grad()
    if prec == "bf16":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss, _ = model(obs, goal, act)
    else:
        _, loss, _ = model(obs, goal, act)
    loss.backward(); opt.step()
    return loss.item()

for name, (P, E) in {"dinov2 (256x384)": (256, 384), "levjepa (196x1024)": (196, 1024)}.items():
    for impl in ["orig", "sdpa"]:
        for prec in ["fp32", "bf16"]:
            use(impl)
            model, opt, obs, goal, act = build(P, E)
            torch.manual_seed(123)
            first = step(model, opt, obs, goal, act, prec)
            for _ in range(4):
                step(model, opt, obs, goal, act, prec)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(25):
                step(model, opt, obs, goal, act, prec)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / 25
            print(json.dumps(dict(shape=name, attn=impl, prec=prec, s_per_it=round(dt, 3),
                                  first_loss=round(first, 3),
                                  peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))), flush=True)
            del model, opt, obs, goal, act
            torch.cuda.empty_cache()
use("orig")
