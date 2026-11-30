"""Per-dimension mean and std of LeVJEPA patch tokens (Mode A or B) for the wrapper's token_stats.

D1 showed that ~98% of a LeVJEPA token is a vector shared by all tokens and that the per-dimension
std is ~0.17 (DINOv2: ~1.7). The wrapper standardises every token with fixed numbers from this file.

Frames: --episodes episodes x --frames_per_episode frames, drawn only from episodes that are in the
training split of every seed in --seeds (split as in train_policy.py: split_traj_datasets with
train_fraction from configs/train_cube.yaml), so no evaluation episode of any run contributes.
Mode B tokens of frame t come from its clip, the same rule as encode_episode.

    source ~/lazar_zadatak/env.sh
    CUDA_VISIBLE_DEVICES= python scripts/tools/levjepa_token_stats.py --mode A --out $LEVJEPA_STATS/levjepa_modeA_stats.pt
"""
import argparse
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from omegaconf import OmegaConf  # noqa: E402

from models.encoder.levjepa import LeVJEPAEncoder, clip_indices  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["A", "B"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--frames_per_episode", type=int, default=10)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--encoder_dtype", default="bfloat16", choices=["float32", "bfloat16"],
                    help="must match the encoder_dtype of the config that will use these stats")
    args = ap.parse_args()

    env_vars = OmegaConf.create({"env_vars": OmegaConf.load("configs/env_vars/env_vars.yaml")})
    data = str(env_vars.env_vars.datasets.cube)
    train_fraction = OmegaConf.load("configs/train_cube.yaml").train_fraction
    with open(os.path.join(data, "seq_lengths.pkl"), "rb") as f:
        lengths = pickle.load(f)
    n = len(lengths)
    n_train = int(train_fraction * n)
    train_sets = []
    for s in (int(x) for x in args.seeds.split(",")):  # = datasets.core.random_split_traj
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(s)).tolist()
        train_sets.append(set(perm[:n_train]))
    pool = sorted(set.intersection(*train_sets))
    rng = np.random.default_rng(0)
    eps = rng.choice(pool, size=args.episodes, replace=False).tolist()
    print(f"{len(pool)} episodes are in the training split of seeds {args.seeds}; using {len(eps)}")

    enc = LeVJEPAEncoder(os.environ["LEVJEPA_CKPT"], os.environ["LEVJEPA_REPO"], mode=args.mode,
                         encoder_dtype=args.encoder_dtype).to(args.device)
    E = enc.emb_dim
    total, s1, s2 = 0, torch.zeros(E, dtype=torch.float64), torch.zeros(E, dtype=torch.float64)
    with torch.no_grad():
        for k, ep in enumerate(eps):
            obs = torch.load(os.path.join(data, "obses", f"episode_{ep:05d}.pth"), weights_only=False)
            frames = torch.from_numpy(np.asarray(obs)).permute(0, 3, 1, 2).float() / 255.0
            ts = sorted(rng.choice(lengths[ep], size=min(args.frames_per_episode, lengths[ep]),
                                   replace=False).tolist())
            for i in range(0, len(ts), args.batch):
                chunk = ts[i:i + args.batch]
                if args.mode == "A":
                    clips = frames[chunk][:, None]
                    _, patches = enc.encode_clip(clips.to(args.device))
                    toks = [patches[:, -1]]
                else:  # one clip per frame; clips of different length go in separate batches
                    toks = []
                    for t in chunk:
                        clip = frames[clip_indices(t, enc.clip_len, enc.clip_stride)][None]
                        toks.append(enc.encode_clip(clip.to(args.device))[1][:, -1])
                for tk in toks:
                    x = tk.reshape(-1, E).double().cpu()
                    total += len(x); s1 += x.sum(0); s2 += (x * x).sum(0)
            if (k + 1) % 10 == 0:
                print(f"  {k + 1}/{len(eps)} episodes", flush=True)
    mean = s1 / total
    std = (s2 / total - mean ** 2).clamp_min(0).sqrt()
    out = {"mode": args.mode, "mean": mean.float(), "std": std.float(), "n_tokens": total,
           "episodes": eps, "frames_per_episode": args.frames_per_episode, "seeds": args.seeds,
           "clip_len": enc.clip_len, "clip_stride": enc.clip_stride, "encoder_dtype": args.encoder_dtype}
    os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(args.out))), exist_ok=True)
    torch.save(out, os.path.expanduser(args.out))
    print(f"mode {args.mode}: {total:,} tokens; std per dim mean {std.mean():.3f} "
          f"(min {std.min():.3f}, max {std.max():.3f}); |mean| {mean.norm():.2f} -> {args.out}")


if __name__ == "__main__":
    main()
