"""Bonus B5: what K encoder layers do to feature storage and encoder time (DINOv2 ViT-S/14).

Encoder time per control step for 10 envs and precompute time per frame, single layer (dino_patch,
R1) vs K layers (dino_layers_patch), plus the stored feature size of a Cube run (each split padded to
its longest episode, as TrajectoryEmbeddingDataset keeps it) in the dtype each config stores.
    source ~/lazar_zadatak/env.sh && python scripts/tools/bench_dino_layers.py
"""
import os
import pickle
import statistics
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
import hydra  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402


def timed(fn, reps, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); torch.cuda.synchronize(); out.append(time.perf_counter() - t0)
    return statistics.median(out)


def main():
    dev = torch.device("cuda")
    env_vars = OmegaConf.create({"env_vars": OmegaConf.load("configs/env_vars/env_vars.yaml")})
    with open(os.path.join(str(env_vars.env_vars.datasets.cube), "seq_lengths.pkl"), "rb") as f:
        lengths = pickle.load(f)
    n_tr = int(0.9 * len(lengths))
    perm = torch.randperm(len(lengths), generator=torch.Generator().manual_seed(1)).tolist()
    frames = sum(len(s) * max(lengths[i] for i in s) for s in (perm[:n_tr], perm[n_tr:]))
    g = torch.Generator().manual_seed(0)
    step = torch.rand(10, 1, 3, 224, 224, generator=g).to(dev)
    episode = torch.rand(165, 1, 3, 224, 224, generator=g).to(dev)
    for name in ("dino_patch", "dino_layers_patch"):
        cfg = OmegaConf.load(f"configs/encoder/{name}.yaml")
        enc = hydra.utils.instantiate(cfg).to(dev).eval()
        with torch.no_grad():
            t_step = timed(lambda: enc(step), 20)
            t_ep = timed(lambda: enc(episode), 5)
            out = enc(step)
        bytes_per = out.element_size()
        size = frames * out.shape[-2] * out.shape[-1] * bytes_per / 1e9
        print(f"{name}: tokens per frame {tuple(out.shape[-2:])} {out.dtype}; encoder {t_step * 1e3:.1f} ms per "
              f"control step (10 envs), precompute {t_ep / 165 * 1e3:.2f} ms/frame; stored features "
              f"{size:.1f} GB ({frames:,} padded frames)")
        del enc
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
