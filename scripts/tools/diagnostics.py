"""Part 2 diagnostics D1-D3 for DINOv2 and LeVJEPA Mode A / Mode B, on Cube frames, before training.

Frames: --episodes Cube episodes (a fixed random choice), --frames_per_episode frames each, so 1,000
frames by default; the last --test_episodes episodes are held out for the probe (D3).

D1  token statistics on those frames: token norms, per-dimension std, centring, effective rank and
    PCA spectrum of the patch tokens (does the trunk need a normalisation in front of wte? Q5).
D2  PCA of the patch tokens (fit on all frames) shown as RGB on 3 frames of a held-out episode.
D3  linear (ridge) probe from tokens to the simulator state (latents.pth: OGBench cube observation,
    layout from ogbench/manipspace/envs/cube_env.py compute_observation), trained on the probe-train
    episodes and scored as R^2 on the held-out ones; inputs: all patch tokens flattened, or their
    mean; raw pixels (28 x 28) as a baseline. joint_vel cannot be read from one frame: it is where
    temporal context (Mode B) can show.

Mode B tokens of frame t are computed from its clip (models/encoder/levjepa.py: clip_indices), the
same rule as encode_episode. Runs on CPU unless --device is given (Mode B is the slow one).
    source ~/lazar_zadatak/env.sh && CUDA_VISIBLE_DEVICES= python scripts/tools/diagnostics.py --out ~/lazar_zadatak/diagnostics
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import hydra  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from models.encoder.levjepa import LeVJEPAEncoder, clip_indices  # noqa: E402

GROUPS = {  # indices into the 37-dim Cube state
    "joint_pos": list(range(0, 6)),
    "joint_vel": list(range(6, 12)),
    "effector_pos": list(range(12, 15)),
    "gripper_opening": [17],
    "cube0_pos": list(range(19, 22)),
    "cube1_pos": list(range(28, 31)),
}
ENCODERS = ("dinov2", "levjepa_A", "levjepa_B")


def load_episode(data, ep):
    obs = torch.load(os.path.join(data, "obses", f"episode_{ep:05d}.pth"), weights_only=False)
    return torch.from_numpy(np.asarray(obs)).permute(0, 3, 1, 2).float() / 255.0  # T C H W in [0, 1]


def build(name, device, encoder_dtype="float32"):
    if name == "dinov2":
        cfg = OmegaConf.load("configs/encoder/dino_patch.yaml")
        return hydra.utils.instantiate(cfg).to(device).eval()
    mode = name[-1]  # raw tokens (no token_stats): D1 is what motivates the standardisation
    return LeVJEPAEncoder(os.environ["LEVJEPA_CKPT"], os.environ["LEVJEPA_REPO"], mode=mode,
                          encoder_dtype=encoder_dtype, clips_per_batch=10).to(device)


@torch.no_grad()
def encode(name, enc, frames, ts, device, batch=16):
    """frames (T, C, H, W) of one episode -> float16 tokens (len(ts), P, E) of the frames ts."""
    if name != "levjepa_B":
        return torch.cat([enc(frames[ts[i:i + batch]].to(device)).half().cpu()
                          for i in range(0, len(ts), batch)])
    out = [None] * len(ts)
    by_len = {}
    for k, t in enumerate(ts):
        by_len.setdefault(len(clip_indices(t, enc.clip_len, enc.clip_stride)), []).append(k)
    for ks in by_len.values():
        for i in range(0, len(ks), batch):
            chunk = ks[i:i + batch]
            clips = torch.stack([frames[clip_indices(ts[k], enc.clip_len, enc.clip_stride)] for k in chunk])
            for k, tok in zip(chunk, enc._encode_batched(clips.to(device)).half().cpu()):  # as in the runs
                out[k] = tok
    return torch.stack(out)


def d1_stats(tokens):
    """tokens (N, P, E) float16 -> D1 statistics of the N*P patch tokens, and the PCA spectrum."""
    E = tokens.shape[-1]
    n, s, cov, norms = 0, torch.zeros(E, dtype=torch.float64), torch.zeros(E, E, dtype=torch.float64), []
    absmax = 0.0
    for x in torch.split(tokens.reshape(-1, E), 20000):
        x = x.double()
        n += len(x); s += x.sum(0); cov += x.T @ x
        norms.append(x.norm(dim=1)); absmax = max(absmax, x.abs().max().item())
    mean = s / n
    cov = cov / n - torch.outer(mean, mean)
    std = cov.diagonal().clamp_min(0).sqrt()
    eig = torch.linalg.eigvalsh(cov).flip(0).clamp_min(0)
    p = eig / eig.sum()
    cum = p.cumsum(0)
    norms = torch.cat(norms)
    return {
        "token_norm_mean": norms.mean().item(), "token_norm_std": norms.std().item(),
        "token_norm_max": norms.max().item(), "abs_max_value": absmax,
        "dim_std_mean": std.mean().item(), "dim_std_min": std.min().item(), "dim_std_max": std.max().item(),
        "dim_std_max_over_median": (std.max() / std.median()).item(),
        "mean_vector_norm_over_token_norm": (mean.norm() / norms.mean()).item(),
        "effective_rank": torch.exp(-(p[p > 0] * p[p > 0].log()).sum()).item(),
        "pcs_for_90pct": int((cum < 0.90).sum()) + 1, "pcs_for_99pct": int((cum < 0.99).sum()) + 1,
        "top1_var_frac": p[0].item(), "top10_var_frac": cum[9].item(), "dim": E,
    }, p.numpy()


def ridge_r2(Xtr, Ytr, gtr, Xte, Yte, folds=5):
    """Ridge with lambda chosen by group k-fold CV on the training episodes (dual form when there are
    more features than samples). Returns R^2 per target dimension on the test set."""
    Xtr, Xte = Xtr.double(), Xte.double()
    mu = Xtr.mean(0)
    Xtr, Xte = Xtr - mu, Xte - mu
    ym, ys = Ytr.mean(0), Ytr.std(0).clamp_min(1e-8)
    Ytr_s = (Ytr - ym) / ys
    K = Xtr @ Xtr.T                      # (n, n)
    scale = K.diagonal().mean().item()
    lams = [scale * 10.0 ** e for e in range(-4, 3)]
    groups = np.unique(gtr)
    fold_of = {g: i % folds for i, g in enumerate(groups)}
    fold = torch.tensor([fold_of[g] for g in gtr])
    best, best_err = None, float("inf")
    for lam in lams:
        err = 0.0
        for f in range(folds):
            tr, va = fold != f, fold == f
            a = torch.linalg.solve(K[tr][:, tr] + lam * torch.eye(int(tr.sum()), dtype=K.dtype), Ytr_s[tr])
            err += ((K[va][:, tr] @ a - Ytr_s[va]) ** 2).sum().item()
        if err < best_err:
            best, best_err = lam, err
    a = torch.linalg.solve(K + best * torch.eye(len(K), dtype=K.dtype), Ytr_s)
    pred = (Xte @ Xtr.T) @ a * ys + ym
    sse = ((pred - Yte) ** 2).sum(0)
    sst = ((Yte - Yte.mean(0)) ** 2).sum(0).clamp_min(1e-12)
    return (1 - sse / sst), best / scale, pred


# State units (ogbench cube_env.compute_observation): positions are (pos - [0.425, 0, 0]) * 10 m, so
# one unit is 10 cm; joint positions in rad, joint velocities in rad/s, gripper opening x 3.
POSITION_GROUPS = {"effector_pos", "cube0_pos", "cube1_pos"}
UNITS = {"joint_pos": "rad", "joint_vel": "rad/s", "gripper_opening": "x3 opening"}


def group_error(pred, Y, base, idx, g):
    """RMSE of a state group on the held-out frames: Euclidean distance in cm for positions, the mean
    per-dimension RMSE otherwise; base = predicting the probe-train mean."""
    if g in POSITION_GROUPS:
        dist = lambda p: ((p[:, idx] - Y[:, idx]) ** 2).sum(1).mean().sqrt().item() * 10.0
        return dist(pred), dist(base.expand_as(Y)), "cm"
    rmse = lambda p: ((p[:, idx] - Y[:, idx]) ** 2).mean(0).sqrt().mean().item()
    return rmse(pred), rmse(base.expand_as(Y)), UNITS[g]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None, help="Cube dataset dir (default: configs/env_vars)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--test_episodes", type=int, default=10)
    ap.add_argument("--frames_per_episode", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--encoders", default=",".join(ENCODERS))
    ap.add_argument("--encoder_dtype", default="float32", choices=["float32", "bfloat16"],
                    help="LeVJEPA ViT precision (the training configs use bfloat16)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    env_vars = OmegaConf.create({"env_vars": OmegaConf.load("configs/env_vars/env_vars.yaml")})
    data = args.data or str(env_vars.env_vars.datasets.cube)  # its interpolations use env_vars.*
    states_all = torch.load(os.path.join(data, "latents.pth"))
    with open(os.path.join(data, "seq_lengths.pkl"), "rb") as f:
        lengths = pickle.load(f)

    rng = np.random.default_rng(args.seed)
    eps = rng.permutation(len(lengths))[: args.episodes].tolist()
    test_eps = set(eps[-args.test_episodes:])
    plan = []  # (episode, sorted frame indices)
    for ep in eps:
        T = lengths[ep]
        plan.append((ep, sorted(rng.choice(T, size=min(args.frames_per_episode, T), replace=False).tolist())))
    d2_ep = eps[-1]
    d2_ts = [0, lengths[d2_ep] // 2, lengths[d2_ep] - 1]
    states = torch.cat([states_all[ep, ts] for ep, ts in plan]).double()
    group = np.array([ep for ep, ts in plan for _ in ts])
    is_test = torch.tensor([ep in test_eps for ep, ts in plan for _ in ts])
    pixels = torch.cat([torch.nn.functional.adaptive_avg_pool2d(load_episode(data, ep)[ts], 28).flatten(1)
                        for ep, ts in plan])
    print(f"{len(states)} frames from {len(eps)} episodes ({args.test_episodes} held out for D3)")

    results = {"frames": len(states), "episodes": eps, "test_episodes": sorted(test_eps), "D1": {}, "D3": {}}
    spectra, d2_tokens, tokens = {}, {}, {}
    for name in args.encoders.split(","):
        t0 = time.time()
        enc = build(name, args.device, args.encoder_dtype)
        toks = [encode(name, enc, load_episode(data, ep), ts, args.device) for ep, ts in plan]
        tokens[name] = torch.cat(toks)
        d2_tokens[name] = encode(name, enc, load_episode(data, d2_ep), d2_ts, args.device)
        del enc
        results["D1"][name], spectra[name] = d1_stats(tokens[name])
        print(f"{name}: tokens {tuple(tokens[name].shape)} in {time.time() - t0:.0f} s; D1 "
              + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in results['D1'][name].items()}))

    # D3: probes on held-out episodes
    Y = states
    tr, te = ~is_test, is_test
    keep = Y[tr].std(0) > 1e-6  # constant state dims (e.g. a joint that never moves) are skipped
    inputs = {"pixels_28x28": pixels}
    for name, tk in tokens.items():
        inputs[f"{name}/patch_tokens"] = tk.float().flatten(1)
        inputs[f"{name}/mean_token"] = tk.float().mean(1)
    # Probe: ridge regression (linear, so it measures what is linearly readable from frozen tokens, not
    # what a probe can learn), lambda chosen by 5-fold cross-validation over probe-train episodes,
    # scored on held-out episodes. Inputs: all patch tokens flattened (keeps where things are, which
    # positions need) and their mean (a pooled, global summary); raw pixels as the floor.
    base = Y[tr].mean(0, keepdim=True)
    for label, X in inputs.items():
        r2, lam, pred = ridge_r2(X[tr], Y[tr], group[tr.numpy()], X[te], Y[te])
        res = {}
        for g, idx in GROUPS.items():
            idx = [i for i in idx if keep[i]]
            if idx:
                err, err0, unit = group_error(pred, Y[te], base, idx, g)
                res[g] = {"r2": float(r2[idx].mean()), "rmse": err, "rmse_predict_mean": err0, "unit": unit}
        res["lambda_over_scale"] = lam
        results["D3"][label] = res
        print(f"D3 {label:28s} " + "  ".join(f"{g} R2 {v['r2']:.2f} ({v['rmse']:.2f} vs {v['rmse_predict_mean']:.2f} {v['unit']})"
                                            for g, v in res.items() if g != "lambda_over_scale"))

    with open(os.path.join(args.out, "diagnostics.json"), "w") as f:
        json.dump(results, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for name, p in spectra.items():
        ax.loglog(np.arange(1, len(p) + 1), p, label=f"{name} (erank {results['D1'][name]['effective_rank']:.0f})")
    ax.set_xlabel("principal component"); ax.set_ylabel("fraction of variance"); ax.legend(fontsize=8)
    ax.set_title("D1: PCA spectrum of patch tokens")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "d1_spectrum.png"), dpi=150)

    names = list(d2_tokens)
    fig, axes = plt.subplots(len(d2_ts), 1 + len(names), figsize=(2.4 * (1 + len(names)), 2.4 * len(d2_ts)))
    frames = load_episode(data, d2_ep)[d2_ts]
    for c, name in enumerate(names):
        E = tokens[name].shape[-1]
        fit = tokens[name].float().reshape(-1, E)
        mu = fit.mean(0)
        _, _, V = torch.pca_lowrank(fit - mu, q=3, center=False)
        proj_fit = (fit - mu) @ V
        lo, hi = proj_fit.quantile(0.01, dim=0), proj_fit.quantile(0.99, dim=0)
        for r in range(len(d2_ts)):
            proj = ((d2_tokens[name][r].float() - mu) @ V - lo) / (hi - lo)
            side = int(round(proj.shape[0] ** 0.5))
            img = proj.clamp(0, 1).reshape(side, side, 3).numpy()
            axes[r, c + 1].imshow(img, interpolation="nearest"); axes[r, c + 1].axis("off")
            if r == 0:
                axes[r, c + 1].set_title(name, fontsize=9)
    for r, t in enumerate(d2_ts):
        axes[r, 0].imshow(frames[r].permute(1, 2, 0).numpy()); axes[r, 0].axis("off")
        axes[r, 0].set_title(f"episode {d2_ep}, t={t}", fontsize=8)
    fig.suptitle("D2: first 3 principal components of patch tokens as RGB", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "d2_pca_rgb.png"), dpi=150)
    print(f"wrote {args.out}/diagnostics.json, d1_spectrum.png, d2_pca_rgb.png")


if __name__ == "__main__":
    main()
