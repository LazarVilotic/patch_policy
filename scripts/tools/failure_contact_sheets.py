"""Q13: one contact sheet per run: its first 12 failure videos (rows) x 8 frames evenly over the episode.

The videos come from eval_unbiased.py --failure_videos 12 (outputs/<run>/failure_videos/*.mp4).

    python scripts/tools/failure_contact_sheets.py --out ~/lazar_zadatak/results/failure_sheets \
        outputs/R1_dinov2_s1 outputs/R2_levjepa_modeA_s1 outputs/R3_levjepa_modeB_s1 outputs/R4_levjepa_modeB_w1_s1
"""
import argparse
import glob
import os

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

S, C = 128, 8  # tile size in pixels, frames per episode

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--out", required=True)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
for run in args.runs:
    vids = sorted(glob.glob(f"{run}/failure_videos/*.mp4"))[:12]
    rows = []
    for v in vids:
        fr = imageio.mimread(v, memtest=False)
        idx = np.linspace(0, len(fr) - 1, C).astype(int)
        row = Image.fromarray(np.concatenate([np.asarray(Image.fromarray(fr[i]).resize((S, S))) for i in idx], 1))
        ImageDraw.Draw(row).text((3, 3), os.path.basename(v)[:-4] + f" T={len(fr)}", fill=(255, 255, 0))
        rows.append(np.asarray(row))
    Image.fromarray(np.concatenate(rows, 0)).save(f"{args.out}/{os.path.basename(run.rstrip('/'))}.png")
    print(run, len(vids), "videos")
