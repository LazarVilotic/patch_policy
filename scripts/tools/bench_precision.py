"""Times one VQ-BeT training step (forward + backward + optimizer step) of the train_cube_1gpu
policy on random tokens, in FP32, TF32 and BF16 autocast. No dataset, no encoder: trunk cost only.
Usage: python bench_precision.py  (run from the patch_policy repo root)"""
import os, sys, time, json
import torch, hydra
from omegaconf import OmegaConf
from hydra import initialize_config_dir, compose

REPO = os.path.expanduser("~/lazar_zadatak/patch_policy")
sys.path.insert(0, REPO)
OmegaConf.register_new_resolver("eval", eval, replace=True)

SHAPES = {  # name: (P tokens per frame, E width)
    "dinov2_s14 (R1)": (256, 384),
    "levjepa_l16 patch (R2)": (196, 1024),
}
WARMUP, ITERS = 5, 25

def build(P, E):
    with initialize_config_dir(config_dir=f"{REPO}/configs", version_base="1.2"):
        cfg = compose(config_name="train_cube_1gpu",
                      overrides=[f"encoder.n_patches={P}", f"encoder.output_dim={E}"])
    torch.manual_seed(0)
    model = hydra.utils.instantiate(cfg.model).cuda()
    model.vqvae_is_fit = True          # stage-2 regime: loss is not multiplied by 0
    model.train()
    opt = model.configure_optimizers(weight_decay=cfg.optim.weight_decay,
                                     learning_rate=cfg.optim.lr, betas=cfg.optim.betas)
    W, Aw = cfg.window_size, cfg.action_window_size
    g = torch.Generator(device="cuda").manual_seed(1)
    obs = torch.randn(cfg.batch_size, W, P, E, device="cuda", generator=g)
    goal = torch.zeros(cfg.batch_size, W, 1, 1, device="cuda")
    act = torch.randn(cfg.batch_size, W + Aw - 1, cfg.env.act_dim, device="cuda", generator=g)
    return model, opt, obs, goal, act

def step(model, opt, obs, goal, act, mode):
    opt.zero_grad()
    if mode == "bf16":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss, _ = model(obs, goal, act)
    else:
        _, loss, _ = model(obs, goal, act)
    loss.backward()
    opt.step()
    return loss.item()

print("defaults: matmul.allow_tf32 =", torch.backends.cuda.matmul.allow_tf32,
      " float32_matmul_precision =", torch.get_float32_matmul_precision())
results = []
for name, (P, E) in SHAPES.items():
    for mode in ["fp32", "tf32", "bf16"]:
        torch.backends.cuda.matmul.allow_tf32 = (mode == "tf32")
        torch.backends.cudnn.allow_tf32 = (mode == "tf32")
        model, opt, obs, goal, act = build(P, E)
        torch.manual_seed(123)
        first_loss = step(model, opt, obs, goal, act, mode)
        for _ in range(WARMUP - 1):
            step(model, opt, obs, goal, act, mode)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(ITERS):
            step(model, opt, obs, goal, act, mode)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / ITERS
        r = dict(shape=name, mode=mode, s_per_it=round(dt, 3), first_loss=round(first_loss, 3),
                 peak_gpu_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        print(json.dumps(r), flush=True)
        results.append(r)
        del model, opt, obs, goal, act
        torch.cuda.empty_cache()
torch.backends.cuda.matmul.allow_tf32 = False
