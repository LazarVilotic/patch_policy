"""Q12: parameters (encoder frozen, policy trainable) and latency per control step on the GB10.

Latency = one control step as deployed: encoder on the new frame (Mode B: encode_step with a full
22-frame history) + policy forward on the W = 2 window; median of 50 after 10 warm-up, idle GPU,
batch 1 (one robot) and 10 (the 10 eval envs). For LeVJEPA at batch 1, clips_per_batch is set to 1
(the deployed value 10 pads every call to 10 clips, which a single robot would not need).
    source ~/lazar_zadatak/env.sh && python scripts/tools/q12_params_latency.py R1_dinov2_s1 R2_levjepa_modeA_s1 ...
"""
import os, sys, time, statistics, collections
import torch, hydra
from omegaconf import OmegaConf
sys.path.insert(0, os.getcwd())
OmegaConf.register_new_resolver("eval", eval, replace=True)
dev = torch.device("cuda")

def timed(fn, reps=50, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(ts)

for run in sys.argv[1:]:
    d = os.path.join("outputs", run)
    cfg = OmegaConf.load(os.path.join(d, ".hydra", "config.yaml"))
    enc = hydra.utils.instantiate(cfg.encoder).to(dev).eval()
    model = torch.load(os.path.join(d, "model_final.pt"), map_location=dev, weights_only=False)
    model = getattr(model, "module", model).to(dev)
    model.eval()  # BehaviorTransformer.train() returns None, so no chaining
    n_enc = sum(p.numel() for p in enc.parameters())
    groups = collections.Counter()
    for n, p in model.named_parameters():
        groups[n.split(".")[0]] += p.numel()
    n_pol = sum(groups.values())
    W = int(cfg.eval_window_size)
    print(f"{run}: encoder {n_enc / 1e6:.2f}M (frozen), policy {n_pol / 1e6:.2f}M (trainable), total {(n_enc + n_pol) / 1e6:.2f}M; "
          f"policy groups: " + ", ".join(f"{k} {v / 1e6:.2f}M" for k, v in groups.most_common()))
    with torch.no_grad():
        for N in (1, 10):
            if hasattr(enc, "clips_per_batch"):
                enc.clips_per_batch = 1 if N == 1 else 10
            frame = torch.rand(N, 1, 3, 224, 224, device=dev)
            step = getattr(enc, "encode_step", None)
            if step is not None:
                enc.reset_history()
                for _ in range(25):
                    step(frame)
                f_enc = lambda: step(frame)
            else:
                f_enc = lambda: enc(frame)
            tok = f_enc()
            P, E = tok.shape[-2], tok.shape[-1]
            o = torch.randn(N, W, tok.shape[1] * P, E, device=dev)
            goal = torch.zeros(N, W, 1, device=dev)
            t_e, t_p = timed(f_enc), timed(lambda: model(o, goal, None))
            print(f"  batch {N}: encoder {t_e:.1f} ms, policy {t_p:.1f} ms, step {t_e + t_p:.1f} ms -> {1e3 / (t_e + t_p):.1f} Hz")
    del enc, model; torch.cuda.empty_cache()
