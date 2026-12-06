"""Unbiased evaluation of a trained run (Part 1, Q8): a pre-chosen checkpoint (model_final.pt) on a
fixed set of initial states that is the same for every run.

train_policy.py logs the max over all evaluations (train_policy.py:655), and its evaluations do not
control the initial states: CubeWrapper.seed only seeds the wrapper and reset passes no seed to the
OGBench env (envs/cube/cube_env.py:905, 980-984). Here episode k starts from
env.reset(seed=base_seed + k), which CubeWrapper.reset forwards to the OGBench env, so the cube
layout of episode k is identical for every run and every encoder.

The rollout loop is the one of train_policy.eval_on_env (window of encoded frames, action chunk
averaging over action_window_size, Mode B history reset at env.reset). Also written: the encoder
and policy time per control step for the 10 envs, and one success and one failure video.

    source ~/lazar_zadatak/env.sh
    python scripts/tools/eval_unbiased.py outputs/R1_dinov2_s1 [--episodes 100] [--base_seed 100000]
Output: <run_dir>/eval_unbiased.json, unbiased_success_ep<k>.mp4, unbiased_failure_ep<k>.mp4
"""
import argparse
import json
import os
import sys
import time
from collections import deque

import einops
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import hydra  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from envs.venv import SubprocVectorEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--checkpoint", default="model_final.pt")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--base_seed", type=int, default=100000)
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--fusion_subset", default=None,
                    help="bonus B4: comma-separated layer indices (0..K-1) the trunk fuses at rollout instead "
                         "of all K; results go to eval_unbiased_fusion_<subset>.json")
    ap.add_argument("--failure_videos", type=int, default=0,
                    help="Q13: also save the first N failed episodes (fewer than 2 cubes placed) to "
                         "<run_dir>/failure_videos/; results go to eval_unbiased_failures.json")
    args = ap.parse_args()
    run = os.path.abspath(args.run_dir)
    tag = "" if args.fusion_subset is None else "_fusion_" + args.fusion_subset.replace(",", "-")
    if args.failure_videos:
        fail_dir = os.path.join(run, "failure_videos" + tag)
        os.makedirs(fail_dir, exist_ok=True)
        tag += "_failures"
    n_fail_saved = 0

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(os.path.join(run, ".hydra", "config.yaml"))
    N = cfg.num_envs
    assert args.episodes % N == 0, f"--episodes must be a multiple of num_envs={N}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)  # the VQ-BeT head samples its code (bet.py:324)

    encoder = hydra.utils.instantiate(cfg.encoder).to(device).eval()
    for p in encoder.parameters():
        p.requires_grad = False
    model = torch.load(os.path.join(run, args.checkpoint), map_location=device, weights_only=False)
    model = getattr(model, "module", model).to(device)
    model.eval()
    if args.fusion_subset is not None:
        K = getattr(model, "_fusion_layers", 1)
        subset = [int(i) for i in args.fusion_subset.split(",")]
        if K < 2 or not subset or not all(0 <= i < K for i in subset):
            raise ValueError(f"--fusion_subset {args.fusion_subset} needs a fusion model and indices in 0..{K - 1}")
        model.fusion_eval_subset = subset
    encode_step = getattr(encoder, "encode_step", None)
    reset_history = getattr(encoder, "reset_history", lambda: None)

    def embed(obs):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=device)  # N V C H W
        tokens = encode_step(obs) if encode_step is not None else encoder(obs)
        return einops.rearrange(tokens, "N V P E -> N (V P) E")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    env = SubprocVectorEnv([lambda: hydra.utils.instantiate(cfg.env.gym) for _ in range(N)])
    W, A_w = cfg.eval_window_size, cfg.action_window_size
    goal = torch.zeros(N, W, 1, device=device)  # Cube: unconditional, goal unused (train_policy goal_fn)
    entered, moved, seeds = [], [], []
    t_enc, t_pol, n_steps = 0.0, 0.0, 0
    videos = {}  # "success"/"failure" -> (episode index, frames)
    t_start = time.time()
    with torch.no_grad():
        for b in range(args.episodes // N):
            batch_seeds = [args.base_seed + b * N + i for i in range(N)]
            obs = np.stack([np.asarray(env.reset(id=[i], seed=s))[0] for i, s in enumerate(batch_seeds)])
            reset_history()
            assert obs.min() >= 0 and obs.max() <= 1
            sync(); t0 = time.perf_counter()
            stack = deque([embed(obs)], maxlen=W)
            sync(); t_enc += time.perf_counter() - t0
            frames = [[] for _ in range(N)]
            action_list, done = [], np.array([False])
            while not done.all():
                sync(); t0 = time.perf_counter()
                o = einops.rearrange(torch.stack(tuple(stack)).float(), "T N P E -> N T P E")
                action, _, _ = model(o, goal[:, : o.shape[1]], None)
                sync(); t_pol += time.perf_counter() - t0
                if A_w > 1:  # as train_policy.eval_on_env
                    action_list.append(action[:, -1].cpu().numpy())
                    if len(action_list) > A_w:
                        action_list = action_list[1:]
                    curr = np.array(action_list).mean(axis=0)[:, 0]
                    action_list = [np.concatenate((a[:, 1:], np.zeros((a.shape[0], 1, a.shape[-1]))), axis=1)
                                   for a in action_list]
                else:
                    curr = action[:, -1, 0, :].cpu().numpy()
                obs, reward, done, info = env.step(curr)
                if not args.no_video and (len(videos) < 2 or n_fail_saved < args.failure_videos):
                    for i in range(N):
                        frames[i].append(info[i]["image"])
                sync(); t0 = time.perf_counter()
                stack.append(embed(obs))
                sync(); t_enc += time.perf_counter() - t0
                n_steps += 1
            for i in range(N):
                k = b * N + i
                entered.append(int(info[i]["entered"])); moved.append(int(info[i]["moved"])); seeds.append(batch_seeds[i])
                kind = "success" if entered[-1] == 2 else "failure"
                if not args.no_video and kind not in videos:
                    videos[kind] = (k, frames[i])
                if not args.no_video and kind == "failure" and n_fail_saved < args.failure_videos and frames[i]:
                    import imageio
                    imageio.mimsave(os.path.join(fail_dir, f"ep{k:03d}_seed{batch_seeds[i]}_entered{entered[-1]}"
                                                           f"_moved{moved[-1]}.mp4"), frames[i], fps=30)
                    n_fail_saved += 1
            print(f"batch {b + 1}/{args.episodes // N}: entered {entered[-N:]} "
                  f"(running mean {np.mean(entered):.3f})", flush=True)
    env.close()

    e = np.array(entered, dtype=float)
    res = {
        "run": run, "checkpoint": args.checkpoint, "episodes": len(e), "base_seed": args.base_seed,
        "entered_mean": e.mean(), "entered_sd": e.std(ddof=1), "entered_se": e.std(ddof=1) / np.sqrt(len(e)),
        "success_rate_both_cubes": float((e == 2).mean()), "moved_mean": float(np.mean(moved)),
        "encoder_ms_per_control_step": 1e3 * t_enc / (n_steps + args.episodes // N),
        "policy_ms_per_control_step": 1e3 * t_pol / n_steps, "control_steps_per_batch": n_steps / (args.episodes // N),
        "num_envs": N, "wall_clock_s": time.time() - t_start,
        "fusion_subset": args.fusion_subset, "failure_videos_saved": n_fail_saved,
        "per_episode": {"seed": seeds, "entered": entered, "moved": moved},
    }
    with open(os.path.join(run, f"eval_unbiased{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    if videos:
        import imageio
        for kind, (k, fr) in videos.items():
            imageio.mimsave(os.path.join(run, f"unbiased{tag}_{kind}_ep{k}.mp4"), fr, fps=30)
    print(f"{run}: entered {res['entered_mean']:.3f} +- {res['entered_se']:.3f} (SE) over {len(e)} episodes; "
          f"both cubes {res['success_rate_both_cubes']:.2f}; encoder {res['encoder_ms_per_control_step']:.1f} ms "
          f"and policy {res['policy_ms_per_control_step']:.1f} ms per control step ({N} envs); "
          f"{res['wall_clock_s'] / 60:.1f} min; videos: {sorted(videos)}")


if __name__ == "__main__":
    main()
