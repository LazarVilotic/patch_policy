"""Q8 check: does every evaluation in train_policy.py start from the same initial states?
Replicates eval_on_env's seeding (train_policy.py:363) with the real SubprocVectorEnv and Cube env,
and compares the first observation of each episode across two evaluations and across training seeds."""
import os
import sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # scripts/tools/ -> repo root
sys.path.insert(0, REPO)
import numpy as np, hydra
from omegaconf import OmegaConf
from hydra import initialize_config_dir, compose
from envs.venv import SubprocVectorEnv

def main():
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    with initialize_config_dir(config_dir=os.path.join(REPO, "configs"), version_base="1.2"):
        cfg = compose(config_name="train_cube_1gpu_forced")
    env_fn = lambda: hydra.utils.instantiate(cfg.env.gym)
    N = 3
    venv = SubprocVectorEnv([env_fn for _ in range(N)])

    def evaluation(base):
        venv.seed([base + i for i in range(N)])   # as train_policy.py:363
        first = np.asarray(venv.reset(goal_idx=0))   # batch 0 of an evaluation
        second = np.asarray(venv.reset(goal_idx=1))  # batch 1: no reseed on the Cube path
        return first, second

    a1, a2 = evaluation(42)
    b1, b2 = evaluation(42)   # a later evaluation in the same run (seed 42)
    c1, c2 = evaluation(43)   # a run with training seed 43
    eq = lambda x, y: bool(np.array_equal(x, y))
    print("obs shape", a1.shape)
    print("eval#1 vs eval#2, batch 0, per env:", [eq(a1[i], b1[i]) for i in range(N)])
    print("eval#1 vs eval#2, batch 1, per env:", [eq(a2[i], b2[i]) for i in range(N)])
    print("batch 0 vs batch 1 within one evaluation (env 0):", eq(a1[0], a2[0]))
    print("env 0 vs env 1 within batch 0:", eq(a1[0], a1[1]))
    print("seed-42 env1 vs seed-43 env0:", eq(a1[1], c1[0]), "| seed-42 env2 vs seed-43 env1:", eq(a1[2], c1[1]))
    mad = lambda x, y: float(np.abs(x.astype(np.float64) - y.astype(np.float64)).mean())
    print("mean |diff| eval#1 vs eval#2 (same seeds), per env:", [round(mad(a1[i], b1[i]), 4) for i in range(N)])
    print("mean |diff| env0 vs env1 (different seeds):", round(mad(a1[0], a1[1]), 4))
    u1 = np.asarray(venv.reset(goal_idx=0)); u2 = np.asarray(venv.reset(goal_idx=0))
    print("mean |diff| two unseeded resets (env0):", round(mad(u1[0], u2[0]), 4))
    venv.close()

if __name__ == "__main__":
    main()
