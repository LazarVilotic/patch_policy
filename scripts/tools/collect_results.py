"""Collect the results of every run (Part 3, the act_scale ablation, the bonus) into tables (markdown,
JSON, results.csv) and learning-curve plots.

Per run (outputs/<run>, logs/<run>.log, logs/<run>_mem.csv, outputs/<run>/eval_unbiased.json):
  unbiased     model_final.pt on 100 fixed seeded initial states (scripts/tools/eval_unbiased.py)
  logged       what train_policy.py reports: max over all evaluations (train_policy.py:655)
  final_eval   the in-training evaluation after the last epoch
  curve        entered per periodic evaluation (from the offline wandb file)
  resources    GPU-hours (training wall clock, plus the unbiased evaluation), peak host memory
               (/usr/bin/time max RSS), peak GPU memory (nvidia-smi samples), stored feature size
               (padded episodes x tokens x width x bytes, as TrajectoryEmbeddingDataset keeps them),
               precompute time, training time per epoch (median epoch interval), time per evaluation
  per step     encoder and policy (trunk + head) time per control step for 10 envs, from the unbiased
               evaluation (noisy if another job shared the GPU) and, for LeVJEPA, the clean encoder
               benchmark (logs/bench_levjepa_encoder.log)
Per configuration: mean +- SD over seeds.
Bonus (layer-subset fusion): B3 table with (a) = R1 seeds 1 and 2 (the last DINOv2 layer alone), B4
rollouts with other layer subsets (outputs/<run>/eval_unbiased_fusion_<subset>.json), B5 benchmark
(logs/bench_dino_layers.log).
results.csv: one row per (run, rollout layers): every unbiased evaluation, B4 included.

    source ~/lazar_zadatak/env.sh && python scripts/tools/collect_results.py --out ~/lazar_zadatak/results
"""
import argparse
import csv
import glob
import json
import os
import pickle
import re
import statistics
import struct

import torch
from omegaconf import OmegaConf

L = os.path.expanduser("~/lazar_zadatak")
CONFIGS = {  # run-name prefix -> label
    "R1_dinov2": "R1 DINOv2 patch",
    "R2_levjepa_modeA": "R2 LeVJEPA Mode A",
    "R3_levjepa_modeB": "R3 LeVJEPA Mode B",
    "R4_levjepa_modeB_w1": "R4 LeVJEPA Mode B, window 1",
    "R5_vjepa2": "R5 V-JEPA 2 patch",
    "discarded_R2_levjepa_modeA": "R2 LeVJEPA Mode A, fp32 encoder (discarded)",
    "discarded_R3_levjepa_modeB": "R3 LeVJEPA Mode B, fp32 encoder (stopped)",
    "A_dinov2_actscale1": "Ablation: DINOv2 patch, act_scale 1",
    "B3b_dinolayers_mean": "Bonus (b) DINOv2 4 layers, mean (p = 0)",
    "B3c_dinolayers_p05": "Bonus (c) DINOv2 4 layers, random subsets (p = 0.5)",
}
PART3 = ("R1_", "R2_", "R3_", "R4_", "R5_")
TS = re.compile(r"^\[\d\d:\d\d:\d\d \+\s*([\d.]+)s\] ")


def wandb_records(path):
    """Records of an offline .wandb file (LevelDB-style log of protobuf records)."""
    from wandb.proto import wandb_internal_pb2 as pb
    data, pos, buf = open(path, "rb").read(), 7, b""
    while pos + 7 <= len(data):
        left = 32768 - pos % 32768
        if left < 7:
            pos += left; continue
        _, length, typ = struct.unpack("<IHB", data[pos:pos + 7]); pos += 7
        if typ == 0:
            pos += left - 7; continue
        chunk = data[pos:pos + length]; pos += length
        if typ in (1, 4):
            rec = pb.Record(); rec.ParseFromString(buf + chunk if typ == 4 else chunk); buf = b""
            yield rec
        elif typ == 2:
            buf = chunk
        elif typ == 3:
            buf += chunk


def eval_curve(run_dir):
    """[(epoch, entered mean)] of the in-training evaluations, and the logged final_eval_on_env."""
    files = glob.glob(os.path.join(run_dir, "wandb", "offline-run-*", "run-*.wandb"))
    if not files:
        return [], None
    curve, logged = [], None
    for rec in wandb_records(files[0]):
        if rec.WhichOneof("record_type") != "history":
            continue
        it = {(i.key or "/".join(i.nested_key)): json.loads(i.value_json) for i in rec.history.item}
        if "entered mean" in it:
            curve.append((int(it["epoch"]), float(it["entered mean"])))
        if "final_eval_on_env" in it:
            logged = float(it["final_eval_on_env"])
    return curve, logged


def parse_log(path):
    """Timing and memory from a run log written by scripts/run_train.sh."""
    out = {}
    if not os.path.exists(path):
        return out
    emb, loader, train_t, eval_start, evals = [], None, [], None, []
    for line in open(path, errors="replace"):
        m = TS.match(line)
        t = float(m.group(1)) if m else None
        if "Embedding dataset on single device" in line and "save device" not in line and t is not None:
            emb.append(t)
        elif "dataloader batch size" in line and t is not None:
            loader = t
        elif "Train loss:" in line and t is not None:
            train_t.append(t)
        if "Eval on goal 0/" in line and t is not None:
            eval_start = t
        if ("finished eval_on_env" in line or "finished final eval_on_env" in line) and t is not None and eval_start:
            evals.append(t - eval_start); eval_start = None
        if "Elapsed (wall clock)" in line:
            hms = line.strip().split()[-1].split(":")
            out["train_wall_h"] = sum(float(x) * 60 ** i for i, x in enumerate(reversed(hms))) / 3600
        if "Maximum resident set size" in line:
            out["peak_host_GiB"] = int(line.strip().split()[-1]) / 2 ** 20
        if line.startswith("=== exit code"):
            out["exit_code"] = int(line.split()[3])
    if emb and loader:
        out["precompute_min"] = (loader - emb[0]) / 60
    gaps = [b - a for a, b in zip(train_t[1:], train_t[2:])]  # skip epoch 0 (VQ fit, loss x 0)
    if gaps:
        out["epoch_min_median"] = statistics.median(gaps) / 60
    if evals:
        out["eval_min_mean"] = statistics.mean(evals) / 60
        out["n_evals"] = len(evals)
    return out


def peak_gpu(path):
    if not os.path.exists(path):
        return None
    vals = [float(l.split(",")[3]) for l in open(path).readlines()[1:] if l.count(",") >= 4 and "WATCHDOG" not in l]
    return max(vals) / 1024 if vals else None


def feature_size_gb(cfg):
    """Bytes TrajectoryEmbeddingDataset holds: each split padded to its longest episode."""
    with open(os.path.join(str(cfg.dataset.data_directory), "seq_lengths.pkl"), "rb") as f:
        lengths = pickle.load(f)
    n = len(lengths)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(cfg.seed))).tolist()
    n_tr = int(cfg.train_fraction * n)
    frames = sum(len(s) * max(lengths[i] for i in s) for s in (perm[:n_tr], perm[n_tr:]))
    enc = cfg.encoder
    bytes_per = 2 if str(enc.get("output_dtype", "float32")) == "float16" else 4
    n_layers = int(enc.get("n_layers", 1) or 1)  # dino_layers_patch stores K x n_patches tokens per frame
    return frames * n_layers * int(enc.n_patches) * int(enc.output_dim) * bytes_per / 1e9


def bench():
    path = os.path.join(L, "logs", "bench_levjepa_encoder.log")
    res = {}
    if os.path.exists(path):
        for line in open(path):
            m = re.match(r"Mode (\w): rollout\s+([\d.]+) ms.*precompute\s+([\d.]+) s per (\d+)-frame", line)
            if m:
                res[m.group(1)] = {"encoder_ms_per_step_clean": float(m.group(2)),
                                   "precompute_ms_per_frame_clean": 1e3 * float(m.group(3)) / int(m.group(4))}
    return res


def fmt(xs, nd=2):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    if len(xs) == 1:
        return f"{xs[0]:.{nd}f}"
    return f"{statistics.mean(xs):.{nd}f} ± {statistics.stdev(xs):.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(L, "results"))
    ap.add_argument("--include_discarded", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    clean = bench()
    runs = []
    outputs = os.path.join(L, "patch_policy", "outputs")
    dirs = [d for pat in ("R*_s[0-9]", "A_*_s[0-9]", "B3*_s[0-9]") for d in sorted(glob.glob(os.path.join(outputs, pat)))]
    if args.include_discarded:
        dirs += sorted(glob.glob(os.path.join(outputs, "discarded_*_fp32")))
    for d in dirs:
        name = os.path.basename(d)
        prefix = re.sub(r"(_fp32)?$", "", re.sub(r"_s\d$", "", name.replace("_s1_fp32", "_s1")))
        label = next((v for k, v in CONFIGS.items() if prefix == k or name.startswith(k + "_s")), prefix)
        cfg = OmegaConf.load(os.path.join(d, ".hydra", "config.yaml"))
        r = {"run": name, "config": label, "seed": int(cfg.seed), "finished": os.path.exists(os.path.join(d, "model_final.pt"))}
        r["curve"], r["logged_max"] = eval_curve(d)
        r["final_eval"] = r["curve"][-1][1] if r["curve"] and r["curve"][-1][0] == int(cfg.epochs) else None
        ub = os.path.join(d, "eval_unbiased.json")
        if os.path.exists(ub):
            u = json.load(open(ub))
            if u["episodes"] >= 100:
                r.update(unbiased=u["entered_mean"], unbiased_se=u["entered_se"], both_cubes=u["success_rate_both_cubes"],
                         encoder_ms_per_step=u["encoder_ms_per_control_step"], policy_ms_per_step=u["policy_ms_per_control_step"],
                         unbiased_eval_h=u["wall_clock_s"] / 3600,
                         videos=sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "unbiased_*.mp4"))))
        log_name = name.replace("_fp32", "_fp32") if not name.startswith("discarded") else name
        r.update(parse_log(os.path.join(L, "logs", f"{log_name}.log")))
        r["peak_gpu_GiB"] = peak_gpu(os.path.join(L, "logs", f"{log_name}_mem.csv"))
        try:
            r["features_GB"] = feature_size_gb(cfg)
        except Exception as e:  # dataset not reachable
            r["features_GB"] = None
        mode = cfg.encoder.get("mode") if "levjepa" in str(cfg.encoder._target_) else None
        if mode in clean and "fp32" not in name:
            r.update(clean[mode])
        r["b4"] = {}
        layer_ids = list(cfg.encoder.get("layers", []) or [])
        for p in sorted(glob.glob(os.path.join(d, "eval_unbiased_fusion_*.json"))):
            u = json.load(open(p))
            idx = [int(i) for i in u["fusion_subset"].split(",")]
            key = "+".join(str(layer_ids[i]) if layer_ids else str(i) for i in idx)
            r["b4"][key] = {"entered": u["entered_mean"], "se": u["entered_se"], "both_cubes": u["success_rate_both_cubes"],
                            "fusion_subset": u["fusion_subset"]}
            r["gpu_hours_b4"] = (r.get("gpu_hours_b4") or 0) + u["wall_clock_s"] / 3600
        r["layers"] = "+".join(map(str, layer_ids)) if layer_ids else "last"
        r["gpu_hours"] = (r.get("train_wall_h") or 0) + (r.get("unbiased_eval_h") or 0) or None
        runs.append(r)

    with open(os.path.join(args.out, "runs.json"), "w") as f:
        json.dump(runs, f, indent=1)

    by_cfg = {}
    for r in runs:
        by_cfg.setdefault(r["config"], []).append(r)
    lines = ["# Results (Cube, 40 epochs, train_cube_1gpu_forced)", "",
             "entered = mean number of cubes at their target (max 2). Unbiased: model_final.pt on 100 fixed "
             "seeded initial states, the same for every run. Logged: max over the in-training evaluations "
             "(train_policy.py:655). Mean ± SD over seeds.", "",
             "| Configuration | seeds done | **unbiased entered** | both cubes | logged (max) | final in-training eval | GPU-h / run | peak GPU GiB | peak host GiB | features GB | precompute min | epoch min | eval min | encoder ms/step (10 envs) | policy ms/step |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, rs in by_cfg.items():
        done = [r for r in rs if r["finished"]]
        get = lambda k: [r.get(k) for r in done]
        enc = get("encoder_ms_per_step_clean") if any(get("encoder_ms_per_step_clean")) else get("encoder_ms_per_step")
        lines.append(f"| {label} | {len(done)}/{len(rs)} | **{fmt(get('unbiased'))}** | {fmt(get('both_cubes'))} | "
                     f"{fmt(get('logged_max'))} | {fmt(get('final_eval'))} | {fmt(get('gpu_hours'), 1)} | "
                     f"{fmt(get('peak_gpu_GiB'), 1)} | {fmt(get('peak_host_GiB'), 1)} | {fmt(get('features_GB'), 1)} | "
                     f"{fmt(get('precompute_min'), 0)} | {fmt(get('epoch_min_median'), 1)} | {fmt(get('eval_min_mean'), 1)} | "
                     f"{fmt(enc, 0)} | {fmt(get('policy_ms_per_step'), 0)} |")
    lines += ["", "## Per run", "",
              "| Run | unbiased ± SE | logged (max) | final eval | curve (entered at epochs 5, 10, ..., 40) | GPU-h | videos |",
              "|---|---|---|---|---|---|---|"]
    for r in runs:
        ub = f"{r['unbiased']:.2f} ± {r['unbiased_se']:.2f}" if "unbiased" in r else "-"
        curve = " ".join(f"{v:.2f}" for e, v in r["curve"] if e < 40) or "-"
        lines.append(f"| {r['run']}{'' if r['finished'] else ' (not finished)'} | {ub} | {fmt([r['logged_max']])} | "
                     f"{fmt([r['final_eval']])} | {curve} | {fmt([r['gpu_hours']], 1)} | {', '.join(r.get('videos', [])) or '-'} |")
    lines += ["", "Encoder ms/step for LeVJEPA is the clean benchmark on an idle GPU (logs/bench_levjepa_encoder.log); "
              "for DINOv2 and the policy it is measured during the unbiased evaluation, possibly next to a training job."]

    # Bonus: B3 (a) = R1 seeds 1 and 2, (b), (c); B4 other rollout subsets; B5 benchmark.
    bonus = {"(a) last layer only (= R1)": [r for r in runs if r["run"] in ("R1_dinov2_s1", "R1_dinov2_s2")],
             "(b) mean of 4 layers, p = 0": [r for r in runs if r["run"].startswith("B3b_")],
             "(c) random layer subsets, p = 0.5": [r for r in runs if r["run"].startswith("B3c_")]}
    if any(bonus[k] for k in list(bonus)[1:]):
        lines += ["", "## Bonus: layer-subset fusion (DINOv2 ViT-S/14, layers 6, 8, 10, 12)", "",
                  "B3: unbiased entered, rollout with every layer the policy was trained on (all 4 fused for (b), (c)).", "",
                  "| Variant | seed 1 | seed 2 | mean ± SD | both cubes | features GB | GPU-h / run |", "|---|---|---|---|---|---|---|"]
        for label, rs in bonus.items():
            per = {r["seed"]: r for r in rs}
            cell = lambda s: f"{per[s]['unbiased']:.2f} ± {per[s]['unbiased_se']:.2f}" if s in per and "unbiased" in per[s] else "-"
            lines.append(f"| {label} | {cell(1)} | {cell(2)} | **{fmt([r.get('unbiased') for r in rs])}** | "
                         f"{fmt([r.get('both_cubes') for r in rs])} | {fmt([r.get('features_GB') for r in rs], 1)} | "
                         f"{fmt([r.get('gpu_hours') for r in rs], 1)} |")
        keys = []
        for r in runs:
            keys += [k for k in r["b4"] if k not in keys]
        if keys:
            lines += ["", "B4: unbiased entered when the trunk fuses only the given layers at rollout (± SE about 0.09).", "",
                      "| Run | all 4 (deployed) | " + " | ".join(f"layer {k}" if "+" not in k else f"layers {k}" for k in keys) + " |",
                      "|---|---|" + "---|" * len(keys)]
            for r in runs:
                if r["b4"]:
                    lines.append(f"| {r['run']} | {r.get('unbiased', float('nan')):.2f} | "
                                 + " | ".join(f"{r['b4'][k]['entered']:.2f}" if k in r["b4"] else "-" for k in keys) + " |")
        b5 = os.path.join(L, "logs", "bench_dino_layers.log")
        if os.path.exists(b5):
            lines += ["", "B5 (scripts/tools/bench_dino_layers.py, idle GPU, run after all jobs):", ""] + [f"- {l.strip()}" for l in open(b5) if l.strip()]

    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    cols = ["run", "config", "seed", "train_layers", "rollout_layers", "entered", "entered_se", "both_cubes",
            "logged_max", "final_in_training_eval", "gpu_hours", "peak_gpu_GiB", "peak_host_GiB", "features_GB",
            "epoch_min", "encoder_ms_per_step", "policy_ms_per_step"]
    with open(os.path.join(args.out, "results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        rnd = lambda x, n=3: None if x is None else round(x, n)
        for r in runs:
            if not r["finished"]:
                continue
            enc = r.get("encoder_ms_per_step_clean", r.get("encoder_ms_per_step"))
            base = [r["run"], r["config"], r["seed"], r["layers"]]
            rest = [rnd(r["logged_max"]), rnd(r["final_eval"]), rnd(r["gpu_hours"], 2), rnd(r["peak_gpu_GiB"], 1),
                    rnd(r.get("peak_host_GiB"), 1), rnd(r["features_GB"], 1), rnd(r.get("epoch_min_median"), 2),
                    rnd(enc, 1), rnd(r.get("policy_ms_per_step"), 1)]
            w.writerow(base + ["as trained",rnd(r.get("unbiased")), rnd(r.get("unbiased_se")), rnd(r.get("both_cubes"))] + rest)
            for k, b in r["b4"].items():
                w.writerow(base + [k, rnd(b["entered"]), rnd(b["se"]), rnd(b["both_cubes"])] + [None] * len(rest))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def plot(sel, path):
        fig, ax = plt.subplots(figsize=(6, 3.8))
        colors = {}
        for r in sel:
            if not r["curve"]:
                continue
            c = colors.setdefault(r["config"], f"C{len(colors)}")
            ep, v = zip(*[(e + 1 if e < 40 else 40, v) for e, v in r["curve"]])
            ax.plot(ep, v, marker="o", ms=3, color=c, alpha=0.8,
                    label=r["config"] if r["config"] not in ax.get_legend_handles_labels()[1] else None)
            if "unbiased" in r:
                ax.errorbar(41.5, r["unbiased"], yerr=r["unbiased_se"], fmt="s", color=c, ms=4)
        ax.set_xlabel("epoch (square at 41.5: unbiased evaluation of model_final)")
        ax.set_ylabel("entered (max 2)"); ax.set_ylim(0, 2); ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(args.out, path), dpi=150); plt.close(fig)

    plot([r for r in runs if r["run"].startswith(PART3)], "learning_curves.png")
    plot([r for rs in bonus.values() for r in rs], "learning_curves_bonus.png")
    print("\n".join(lines))
    print(f"\nwrote {args.out}/summary.md, results.csv, runs.json, learning_curves.png, learning_curves_bonus.png")


if __name__ == "__main__":
    main()
