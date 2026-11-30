"""Encoder cost of LeVJEPA Mode A and Mode B (Part 2 / Q12), on synthetic frames.

- rollout: encoder time per control step for N parallel envs (train_cube: 10), steady state
  (Mode B with a full clip of clip_len frames), as train_policy.eval_on_env calls it;
- precompute: encode_episode on one episode of T frames (Cube episodes are padded to 165).
Times are wall clock with cuda.synchronize, median of the timed repetitions; peak GPU memory too.
Run on an otherwise idle GPU:
    source ~/lazar_zadatak/env.sh && python scripts/tools/bench_levjepa_encoder.py
"""
import argparse
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
from models.encoder.levjepa import LeVJEPAEncoder  # noqa: E402


def timed(fn, reps, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=10)
    ap.add_argument("--episode_len", type=int, default=165)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--encoder_dtype", default="bfloat16", choices=["float32", "bfloat16"])
    ap.add_argument("--clips_per_batch", type=int, default=10)
    args = ap.parse_args()
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name()}  torch {torch.__version__}  "
          f"tf32 matmul {torch.backends.cuda.matmul.allow_tf32}  encoder_dtype {args.encoder_dtype}  "
          f"clips_per_batch {args.clips_per_batch}")
    ckpt, repo = os.environ["LEVJEPA_CKPT"], os.environ["LEVJEPA_REPO"]
    g = torch.Generator().manual_seed(0)
    step_obs = torch.rand(args.envs, 1, 3, 224, 224, generator=g).to(dev)          # N V C H W
    episode = torch.rand(args.episode_len, 1, 3, 224, 224, generator=g).to(dev)    # T V C H W
    results = {}
    for mode in ("A", "B"):
        enc = LeVJEPAEncoder(ckpt, repo, mode=mode, output_dtype="float16", encoder_dtype=args.encoder_dtype,
                             clips_per_batch=args.clips_per_batch).to(dev)
        with torch.no_grad():
            enc.reset_history()
            for _ in range(enc.history_len):  # fill the history: steady state, full clips
                enc.encode_step(step_obs)
            torch.cuda.reset_peak_memory_stats()
            step = timed(lambda: enc.encode_step(step_obs), args.reps * 5)
            step_mem = torch.cuda.max_memory_allocated() / 2**30
            torch.cuda.reset_peak_memory_stats()
            ep = timed(lambda: enc.encode_episode(episode), max(2, args.reps // 3), warmup=1)
            ep_mem = torch.cuda.max_memory_allocated() / 2**30
        results[mode] = (step, ep)
        print(f"Mode {mode}: rollout {step * 1e3:7.1f} ms per control step ({args.envs} envs), "
              f"peak {step_mem:.1f} GiB | precompute {ep:6.2f} s per {args.episode_len}-frame episode "
              f"= {ep / args.episode_len * 1e3:6.1f} ms/frame, peak {ep_mem:.1f} GiB")
        del enc
        torch.cuda.empty_cache()
    (sa, ea), (sb, eb) = results["A"], results["B"]
    print(f"Mode B / Mode A: rollout {sb / sa:.1f}x, precompute {eb / ea:.1f}x")


if __name__ == "__main__":
    main()
