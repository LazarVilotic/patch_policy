"""Statistics quoted in the report (Q9, Q13, B3, re-evaluations), from the unbiased evaluation files.

Reads outputs/<run>/eval_unbiased.json (written by eval_unbiased.py; per_episode holds entered and
moved for the 100 fixed initial states) and, for the re-evaluations, eval_unbiased_failures.json.

  Q9   seed-level two-sample t-test (Student, 3 vs 3 seed means) and episode-level Welch t-test
       (all 300 episodes per configuration pooled, which treats episodes of one seed as independent);
       pooled seed SD; minimum detectable effect at alpha = 0.05 (significance at 50% power and 80%
       power, from the non-central t distribution); bias of the logged maximum (needs runs.json from
       collect_results.py).
  B3   the same tests for the bonus variants, (a) = R1 seeds 1, 2.
  Q13  failure-type counters over every evaluation episode, and Fisher's exact test for the
       shuttling split (counts from watching the videos, given below).
  E    re-evaluations of the same checkpoints (eval_unbiased.py --failure_videos): difference to the
       first evaluation.

    python scripts/tools/analysis_stats.py --outputs outputs --runs_json ~/lazar_zadatak/results/runs.json
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy import stats

CONFIGS = {
    "R1": "R1_dinov2_s{}", "R2": "R2_levjepa_modeA_s{}", "R3": "R3_levjepa_modeB_s{}",
    "R4": "R4_levjepa_modeB_w1_s{}", "ablation": "A_dinov2_actscale1_s{}",
    "B3b": "B3b_dinolayers_mean_s{}", "B3c": "B3c_dinolayers_p05_s{}",
}
# Q13 video labels (12 failures of seed 1 per configuration, one viewer): empty-handed shuttling.
SHUTTLING = {"image mode (R1 + R2)": (0, 24), "Mode B (R3 + R4)": (9, 24)}


def load(outputs, name, seeds, file="eval_unbiased.json"):
    res = {}
    for s in seeds:
        p = os.path.join(outputs, name.format(s), file)
        if os.path.exists(p):
            res[s] = json.load(open(p))
    return res


def entered(evals):
    return {s: np.array(e["per_episode"]["entered"], float) for s, e in evals.items()}


def compare(label, a, b):
    """a, b: {seed: per-episode entered}. Difference b - a."""
    ma, mb = [v.mean() for v in a.values()], [v.mean() for v in b.values()]
    t, p_seed = stats.ttest_ind(mb, ma)
    _, p_ep = stats.ttest_ind(np.concatenate(list(b.values())), np.concatenate(list(a.values())), equal_var=False)
    print(f"  {label:<28} diff {np.mean(mb) - np.mean(ma):+.3f}   seed-level t = {t:+.2f}, p = {p_seed:.3f} "
          f"({len(mb)} vs {len(ma)} seeds)   episode-level p = {p_ep:.4f}")


def mde(sd, n, alpha=0.05, power=None):
    """Smallest difference of two means of n seeds each (seed SD sd) that a two-sided t-test detects."""
    df = 2 * n - 2
    se = sd * np.sqrt(2 / n)
    tc = stats.t.ppf(1 - alpha / 2, df)
    if power is None:
        return tc * se
    d = tc
    while stats.nct.sf(tc, df, d) < power:   # P(T > tc | non-centrality d)
        d += 0.001
    return d * se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--runs_json", default=None, help="results/runs.json from collect_results.py (logged max)")
    args = ap.parse_args()

    ev = {k: load(args.outputs, v, [1, 2, 3]) for k, v in CONFIGS.items()}
    en = {k: entered(v) for k, v in ev.items()}

    print("Unbiased entered per configuration (mean over seeds +- SD of seed means):")
    for k, v in en.items():
        if v:
            m = [x.mean() for x in v.values()]
            sd = np.std(m, ddof=1) if len(m) > 1 else float("nan")
            print(f"  {k:<9} seeds {list(v)}  per seed {' / '.join(f'{x:.2f}' for x in m)}  mean {np.mean(m):.3f} +- {sd:.3f}")

    print("\nQ9 (difference = second - first):")
    compare("R3 Mode B - R2 Mode A", en["R2"], en["R3"])
    compare("R3 Mode B - R1 DINOv2", en["R1"], en["R3"])
    compare("R2 Mode A - R1 DINOv2", en["R1"], en["R2"])
    sds = [np.std([x.mean() for x in en[k].values()], ddof=1) for k in ("R1", "R2", "R3")]
    pooled = float(np.sqrt(np.mean(np.square(sds))))
    se_eval = np.mean([np.std(x, ddof=1) / np.sqrt(len(x)) for k in ("R1", "R2", "R3") for x in en[k].values()])
    print(f"  pooled seed SD {pooled:.3f}; SE of one 100-episode evaluation {se_eval:.3f}")
    for n in (3, 2):
        print(f"  MDE with {n} seeds per arm: significance {mde(pooled, n):.2f}, 80% power {mde(pooled, n, power=0.8):.2f}")
    train_sd = np.sqrt(max(pooled ** 2 - 0.09 ** 2, 0))
    sd500 = np.sqrt(train_sd ** 2 + 0.04 ** 2)
    print(f"  Q14 design (4 seeds, 500 rollouts, training SD {train_sd:.2f} -> seed SD {sd500:.2f}): "
          f"significance {mde(sd500, 4):.2f}, 80% power {mde(sd500, 4, power=0.8):.2f}")

    if args.runs_json:
        runs = json.load(open(os.path.expanduser(args.runs_json)))
        runs = runs if isinstance(runs, list) else list(runs.values())
        print("  bias of the logged maximum (logged max - unbiased), mean over seeds:")
        for k in ("R1", "R2", "R3"):
            diffs = [r["logged_max"] - r["unbiased"] for r in runs
                     if r.get("run", "").startswith(CONFIGS[k][:-4]) and r.get("logged_max") is not None
                     and r.get("unbiased") is not None]
            if diffs:
                print(f"    {k}: {np.mean(diffs):+.2f}")

    print("\nB3 (bonus; (a) = R1 seeds 1, 2):")
    a = {s: v for s, v in en["R1"].items() if s in (1, 2)}
    compare("(b) mean of 4 - (a) last", a, en["B3b"])
    compare("(c) subsets - (b) mean of 4", en["B3b"], en["B3c"])

    print("\nQ13 failure types over every evaluation episode (failure = fewer than 2 cubes entered):")
    for k, v in ev.items():
        if not v:
            continue
        e = np.concatenate([np.array(x["per_episode"]["entered"]) for x in v.values()])
        m = np.concatenate([np.array(x["per_episode"]["moved"]) for x in v.values()])
        f = e < 2
        one, moved0, none = (f & (e == 1)).sum(), (f & (e == 0) & (m > 0)).sum(), (f & (m == 0)).sum()
        nf = f.sum()
        print(f"  {k:<9} episodes {len(e)}  failures {nf}  one cube placed {one} ({one / nf:.0%})  "
              f"moved, none placed {moved0} ({moved0 / nf:.0%})  no cube moved {none} ({none / nf:.0%})")
    (x1, n1), (x2, n2) = SHUTTLING.values()
    _, p = stats.fisher_exact([[x1, n1 - x1], [x2, n2 - x2]])
    print(f"  shuttling {x1}/{n1} ({list(SHUTTLING)[0]}) vs {x2}/{n2} ({list(SHUTTLING)[1]}): Fisher exact p = {p:.4f}")

    print("\nRe-evaluations of the same checkpoint (eval_unbiased_failures.json - eval_unbiased.json):")
    diffs = []
    for p in sorted(glob.glob(os.path.join(args.outputs, "*", "eval_unbiased_failures.json"))):
        run = os.path.basename(os.path.dirname(p))
        first = json.load(open(os.path.join(os.path.dirname(p), "eval_unbiased.json")))
        second = json.load(open(p))
        d = second["entered_mean"] - first["entered_mean"]
        changed = int(np.sum(np.array(first["per_episode"]["entered"]) != np.array(second["per_episode"]["entered"])))
        diffs.append(d)
        print(f"  {run:<26} {first['entered_mean']:.2f} -> {second['entered_mean']:.2f} ({d:+.2f}), "
              f"{changed}/{len(first['per_episode']['entered'])} episodes changed outcome")
    if len(diffs) > 1:
        print(f"  SD of the difference {np.std(diffs, ddof=1):.3f} over {len(diffs)} checkpoints")


if __name__ == "__main__":
    main()
