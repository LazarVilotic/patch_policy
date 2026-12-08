# Q13: failure analysis (draft, to be confirmed by watching the videos)

## Outcome counters over every evaluation episode

From the unbiased evaluations (`outputs/<run>/eval_unbiased.json`, `per_episode`), all seeds.
`entered` counts cubes that reached their target at least once during the episode
(envs/cube/cube_env.py:965-971, first entry per cube, never decremented); `moved` counts cubes
displaced by more than 1 mm in x-y (cube_env.py:952-963). Every failure runs to the 300-step limit.

| Configuration | episodes | failures | one cube placed | cubes moved, none placed | no cube moved |
|---|---|---|---|---|---|
| R1 DINOv2 | 300 | 137 | 43 (31%) | 88 (64%) | 6 (4%) |
| R2 LeVJEPA Mode A | 300 | 153 | 39 (25%) | 112 (73%) | 2 (1%) |
| R3 LeVJEPA Mode B | 300 | 193 | 72 (37%) | 116 (60%) | 5 (3%) |
| R4 Mode B, window 1 | 100 | 57 | 14 (25%) | 41 (72%) | 2 (4%) |
| Ablation act_scale 1 | 100 | 63 | 27 (43%) | 33 (52%) | 3 (5%) |
| Bonus (b) 4-layer mean | 200 | 61 | 16 (26%) | 40 (66%) | 5 (8%) |
| Bonus (c) 4-layer, p = 0.5 | 200 | 65 | 23 (35%) | 37 (57%) | 5 (8%) |

## Videos watched

12 failed episodes per configuration, seed 1, same initial states for every configuration
(reset seeds 100000+k): `results/failure_videos/<run>/failure_videos/`, named
`ep<k>_seed<s>_entered<e>_moved<m>.mp4`; contact sheets (8 frames per episode) in
`results/failure_sheets/`. Produced by

    python scripts/tools/eval_unbiased.py outputs/<run> --episodes 100 --failure_videos 12

## Failure modes seen (tentative, from the contact sheets)

- **Stall at a cube**: the gripper reaches a cube and stays over it, nudging it, without lifting
  it, until the time limit (cubes moved, none placed). Frequent for R2 (e.g. ep010, ep012, ep013,
  ep019) and present for R1 (ep012, ep013) and R4 (ep010).
- **One cube placed, second not fetched**: after the first placement the gripper stays at or
  returns to the target area and the second cube remains near its start, or is pushed rather than
  grasped. The largest share of R3's failures (e.g. ep001, ep007, ep010) and of the bonus (c)
  failures (ep027, ep028, ep030).
- **Near miss**: a cube is carried to the target area but released next to its target.
- **Wrong or disturbed cube**: the second cube is knocked away while handling the first
  (moved 2, entered 0).
- Almost never: no cube touched at all (1-8%).

To check while watching: per video, the label above; whether the stall is a repeated
grasp-release loop (an action-chunk oscillation) or a fixed pose; whether Mode B's second-cube
failures look like continuing the previous motion (copycat) rather than re-targeting.
