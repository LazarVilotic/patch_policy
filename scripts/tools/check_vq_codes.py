"""Check whether the fitted VQ-VAE codebook of a VQ-BeT run has collapsed.

After the VQ fit, train_policy.py prints `n_different_codes` / `n_different_combinations`, but
bet.py computes them on the last mini-batch of the last VQ iteration only (the remainder of
n_unique_chunks / vqvae_batch_size), which can be a handful of chunks. This script instead
encodes every training action chunk, built exactly as in training, with the fitted VQ-VAE and
reports how the codes are used.

Usage (on the DGX, CPU only, safe to run next to a training job):
    source ~/lazar_zadatak/env.sh          # cd's into the patch_policy repo
    python scripts/tools/check_vq_codes.py <run_dir> [--checkpoint snapshot.pt]

<run_dir> is the Hydra run folder of a training run (it holds .hydra/config.yaml and
snapshot.pt). snapshot.pt is written after every epoch, i.e. it already holds the fitted
VQ-VAE once epoch 0 is over; model_final.pt or a model_<epoch>.pt works too.
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only: never touch the GPU of a running job

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

sys.path.insert(0, os.getcwd())  # run from the repo root (env.sh does the cd)
from datasets.core import (  # noqa: E402
    TrajectoryDataset,
    TrajectorySlicerDataset,
    split_traj_datasets,
)


class ActionsOnly(TrajectoryDataset):
    """Cube episodes without the frames: same length, same order, same actions as CubeDataset,
    so split_traj_datasets and TrajectorySlicerDataset give the same training chunks."""

    def __init__(self, data_directory, subset_fraction=None):
        data_directory = Path(data_directory)
        self.actions = torch.load(data_directory / "actions.pth")
        with open(data_directory / "seq_lengths.pkl", "rb") as f:
            self.seq_lengths = pickle.load(f)
        n = len(self.actions)
        if subset_fraction:
            n = int(n * subset_fraction)
        self.actions, self.seq_lengths = self.actions[:n], self.seq_lengths[:n]

    def get_seq_length(self, idx):
        return self.seq_lengths[idx]

    def get_all_actions(self):
        return torch.cat([self.actions[i, :T] for i, T in enumerate(self.seq_lengths)])

    def get_frames(self, idx, frames):
        act = self.actions[idx, frames]
        return torch.zeros(len(act), 1), act

    def __getitem__(self, idx):
        return self.get_frames(idx, range(self.get_seq_length(idx)))

    def __len__(self):
        return len(self.seq_lengths)


def perplexity(counts):
    p = counts[counts > 0].double() / counts.sum()
    return float(torch.exp(-(p * p.log()).sum()))


def code_usage(codes, n_codes, label):
    """codes: (N, G) integer codes. Prints usage per residual group and of (code_0, ..., code_G-1)."""
    print(f"\n{label}: {len(codes):,} chunks")
    for g in range(codes.shape[1]):
        counts = torch.bincount(codes[:, g], minlength=n_codes)
        top = counts.max().item() / counts.sum().item()
        print(f"  group {g}: {int((counts > 0).sum())}/{n_codes} codes used, "
              f"perplexity {perplexity(counts):.2f}, most frequent code {top:.1%}")
        print(f"           counts {counts.tolist()}")
    _, combo_counts = torch.unique(codes, dim=0, return_counts=True)
    print(f"  combinations: {len(combo_counts)}/{n_codes ** codes.shape[1]} used, "
          f"perplexity {perplexity(combo_counts):.2f}")
    return [perplexity(torch.bincount(codes[:, g], minlength=n_codes)) for g in range(codes.shape[1])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--checkpoint", default="snapshot.pt", help="file in run_dir (default: snapshot.pt)")
    ap.add_argument("--batch", type=int, default=8192)
    args = ap.parse_args()

    cfg = OmegaConf.load(args.run_dir / ".hydra" / "config.yaml")
    ckpt = torch.load(args.run_dir / args.checkpoint, map_location="cpu", weights_only=False)
    model = ckpt["model"] if isinstance(ckpt, dict) else ckpt  # snapshot.pt vs model_<tag>.pt
    model = getattr(model, "module", model)
    if not getattr(model, "vqvae_is_fit", False):
        sys.exit("The VQ-VAE in this checkpoint is not fitted yet (it is fitted at the end of epoch 0).")
    vq = model._vqvae_model.eval()
    n_codes, n_groups = vq.vqvae_n_embed, vq.vqvae_groups

    # Training chunks exactly as train_policy.py builds them: same split, same slicer, same unpacking.
    dataset = ActionsOnly(cfg.dataset.data_directory, cfg.dataset.get("subset_fraction"))
    train_set, _ = split_traj_datasets(dataset, train_fraction=cfg.train_fraction, random_seed=cfg.seed)
    slicer = TrajectorySlicerDataset(
        train_set,
        window=cfg.data.window_size,
        action_window=cfg.data.action_window_size,
        vqbet_get_future_action_chunk=cfg.data.vqbet_get_future_action_chunk,
        future_conditional=(cfg.data.goal_conditional == "future"),
        min_future_sep=cfg.data.action_window_size,
        future_seq_len=cfg.data.future_seq_len,
        use_libero_goal=False,
    )
    action_seq = torch.stack([slicer[i][1] for i in range(len(slicer))]).float()  # (N, W + A_w - 1, A)
    chunks = model._unpack_actions(action_seq)                                   # (N, W, A_w, A)
    chunks = chunks.reshape(-1, 1, *chunks.shape[2:])                            # (N*W, 1, A_w, A)
    unique_chunks = torch.unique(chunks.flatten(1), dim=0).reshape(-1, *chunks.shape[1:])

    print(f"run: {args.run_dir}  checkpoint: {args.checkpoint}  seed {cfg.seed}")
    print(f"codebook: {n_groups} residual groups x {n_codes} codes; "
          f"{len(train_set)} training episodes, {len(slicer):,} windows")
    rem = len(unique_chunks) % vq_batch if (vq_batch := cfg.model.get("vqvae_batch_size", 0)) else None
    if rem is not None:
        print(f"{len(unique_chunks):,} unique chunks -> the last VQ mini-batch had "
              f"{rem or vq_batch} chunks: that is all the logged n_different_codes was computed on")

    def encode(x):
        codes, recon = [], []
        for i in range(0, len(x), args.batch):
            state_vq, code = vq.get_code(x[i:i + args.batch])
            codes.append(code.reshape(-1, n_groups))
            with torch.no_grad():
                recon.append(vq.get_action_from_latent(state_vq).reshape(x[i:i + args.batch].shape))
        return torch.cat(codes).long(), torch.cat(recon)

    codes, recon = encode(chunks)
    perp = code_usage(codes, n_codes, "all training chunks (weighted as in the training loss)")
    code_usage(encode(unique_chunks)[0], n_codes, "unique training chunks (what the VQ-VAE was fit on)")

    # How much of each chunk the codes alone explain (the offset head adds the rest).
    mae_vq = (recon - chunks).abs().mean().item()
    mae_mean = (chunks.mean(0, keepdim=True) - chunks).abs().mean().item()
    print(f"\nreconstruction from codes only: MAE {mae_vq:.4f} vs {mae_mean:.4f} for always "
          f"predicting the mean chunk (ratio {mae_vq / mae_mean:.2f}; 1.0 = codes carry no information)")

    # Heuristic verdict, stated as such: a group whose effective number of codes is below 4 of 16
    # discretises the actions into a few bins only.
    verdict = "OK" if min(perp) >= 4 else "SUSPECT (few codes in use)"
    print(f"verdict (heuristic: every group perplexity >= 4): {verdict}")


if __name__ == "__main__":
    main()
