#!/usr/bin/env python3
"""Calibrate the adaptive ICP crop's conditioning gate against real map geometry.

For every scenario, crop the prior map around the ground-truth pose at each candidate radius
and report `translational_conditioning` (see baselines/common/icp.py). The gate is meant to
distinguish an under-constrained crop (mostly one flat surface, conditioning ~0) from a crop
whose racks/walls pin horizontal translation. The known 5 m failures (`000036`, `000027`,
`000022`) are the calibration anchor: their 5 m crop should score low and their 10 m crop
high, which is what the threshold must separate.

Uses the GT pose, so it needs no SE(2) search and is fast (~0.2 s/scenario). This is a
diagnostic, not part of the submission.

Usage:
  python3.12 tools/diag_crop_conditioning.py --map map/prior_map.pcd \
      --scenarios scenarios/dev/A --gt scenarios/dev/gt/A.txt [--radii 5,7.5,10,15,20,25]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines"))
from common.icp import crop_map_near, estimate_map_normals, translational_conditioning
from common.pcd import load_xyz_f32


def load_gt(path):
    gt = {}
    for line in open(path):
        f = line.split()
        if len(f) >= 13:
            vals = list(map(float, f[1:13]))
            gt[f[0]] = (vals[3], vals[7])  # tx, ty from the KITTI 3x4 row-major line
    return gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--radii", default="5,7.5,10,15,20,25")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    radii = [float(r) for r in args.radii.split(",")]
    gt = load_gt(args.gt)
    mp = load_xyz_f32(args.map)

    ids = sorted(d for d in os.listdir(args.scenarios)
                 if os.path.isdir(os.path.join(args.scenarios, d)))
    if args.limit:
        ids = ids[:args.limit]

    header = "radii(m) = " + ", ".join(f"{r:g}" for r in radii)
    print(header)
    print(f"{'scen':>6} " + " ".join(f"{r:>7g}" for r in radii) + "   argmin>=tau")
    rows = []
    for sid in ids:
        if sid not in gt:
            continue
        gx, gy = gt[sid]
        conds = []
        for r in radii:
            local = crop_map_near(mp, gx, gy, r)
            conds.append(translational_conditioning(estimate_map_normals(local))
                         if local.shape[0] > 100 else float("nan"))
        rows.append((sid, conds))
        print(f"{sid:>6} " + " ".join(f"{c:>7.3f}" for c in conds))

    arr = np.array([c for _, c in rows], dtype=np.float64)
    print("\nper-radius distribution across scenarios:")
    print(f"{'radius':>8} {'min':>8} {'p25':>8} {'median':>8} {'max':>8}")
    for j, r in enumerate(radii):
        col = arr[:, j]
        col = col[np.isfinite(col)]
        if col.size == 0:
            continue
        print(f"{r:>8g} {col.min():>8.3f} {np.percentile(col, 25):>8.3f} "
              f"{np.median(col):>8.3f} {col.max():>8.3f}")

    # anchor: the scenarios the 5 m crop was documented to under-constrain
    for anchor in ("000036", "000027", "000022"):
        for sid, conds in rows:
            if sid == anchor:
                print(f"\nanchor {sid}: " + "  ".join(f"{r:g}m={c:.3f}" for r, c in zip(radii, conds)))


if __name__ == "__main__":
    main()
