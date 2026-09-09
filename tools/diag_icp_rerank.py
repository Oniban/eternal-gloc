#!/usr/bin/env python3
"""Test whether 'top-K coarse peaks, ICP-refine each, pick by fitness' generalizes.

Hypothesis (from scenario 000014): the coarse occupancy-grid correlation ties near-identical
bays (0.53% apart) because 0.25m/3deg gridding smooths away the fine structure, but
point-to-plane ICP on raw points recovers it -- the true bay gets markedly higher fitness.
If so, choosing the highest-fitness refined pose among the top-K coarse peaks fixes 000014
without touching the 39 already-correct scenarios.

This is the ablation that decides: for EVERY dev scenario, refine the top-K coarse peaks and
report fitness + refined error to GT, so we can see whether 'max fitness' ever flips a
correct answer.

Usage:
  python3.12 tools/diag_icp_rerank.py --map map/prior_map.pcd --scenarios scenarios/dev/A \
      --gt scenarios/dev/gt/A.txt [--topk 3]
"""
import argparse
import os
import sys

import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines", "common"))
from bev import build_slice_bands
from icp import refine_pose, crop_map_near
from diag_aliasing import load_map_and_params, CoarseSearch

ICP_CROP_RADIUS_M = 5.0
SENSOR_HEIGHT_M = 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--scenario", default=None)  # run a single scenario if given
    args = ap.parse_args()

    # GT poses: id -> (x, y, yaw_deg)
    gt = {}
    for line in open(args.gt):
        f = line.split()
        if not f:
            continue
        vals = list(map(float, f[1:13]))
        T = np.array(vals).reshape(3, 4)
        gt[f[0]] = (T[0, 3], T[1, 3], np.degrees(np.arctan2(T[1, 0], T[0, 0])))

    mp, (x_min, y_min), (length, width), bands, weights, qhalf = load_map_and_params(args.map)
    cs = CoarseSearch(mp, length, width, bands, weights, qhalf)

    ids = sorted([args.scenario]) if args.scenario else sorted(
        d for d in os.listdir(args.scenarios) if os.path.isdir(os.path.join(args.scenarios, d)))

    n_flip = 0
    n_fit_wrong_but_corr_ok = 0  # scenarios where coarse #1 correct but max-fitness picks wrong
    print(f"{'scen':>6} {'k':>1} {'coarse':>9} {'icp_fit':>8} {'ref_x':>8} {'ref_y':>8} "
          f"{'e_t':>7} {'e_r':>5} {'fit_pick_gt?':>12}")
    for sid in ids:
        sc_dir = os.path.join(args.scenarios, sid)
        scan = np.asarray(o3d.io.read_point_cloud(os.path.join(sc_dir, "lidar.pcd")).points)
        gx, gy, gyaw = gt[sid]
        _, peaks = cs.top_peaks(scan, x_min, y_min, max_peaks=args.topk)

        best = None  # (fitness, refined pose, coarse rank)
        for k, (sc, wx, wy, yawd) in enumerate(peaks):
            # mp is shifted to its min corner; match bl_bbs by working in that shifted frame
            sx, sy = wx - x_min, wy - y_min
            local = crop_map_near(mp, sx, sy, ICP_CROP_RADIUS_M)
            if local.shape[0] < 100:
                continue
            xr, yr, yrw, fitness = refine_pose(scan, local, sx, sy, np.radians(yawd),
                                               init_z=SENSOR_HEIGHT_M)
            xr, yr = xr + x_min, yr + y_min
            if best is None or fitness > best[0]:
                best = (fitness, (xr, yr, yrw), k)
            d_rot = abs(np.degrees(yrw) - gyaw) % 360
            e_r = min(d_rot, 360 - d_rot)
            e_t = np.hypot(xr - gx, yr - gy)
            print(f"{sid:>6} {k:>1} {sc:>9.1f} {fitness:>8.4f} {xr:>8.2f} {yr:>8.2f} "
                  f"{e_t:>7.3f} {e_r:>5.2f} {'' if e_t <= 2.0 else ''}")

        fit_fit, (fx, fy, fyaw), fk = best
        fit_et = np.hypot(fx - gx, fy - gy)
        coarse1_ok = np.hypot(peaks[0][1] - gx, peaks[0][2] - gy) <= 2.0
        fit_ok = fit_et <= 2.0
        mark = "FLIP!" if (coarse1_ok and not fit_ok) else ("ok" if fit_ok else "FAIL")
        print(f"{sid:>6}  -> max-fit k={fk} e_t={fit_et:.3f}  coarse1_ok={coarse1_ok} "
              f"maxfit_ok={fit_ok}  [{mark}]")
        if mark == "FLIP!":
            n_flip += 1
        if not fit_ok:
            n_fit_wrong_but_corr_ok += 1

    print(f"\nmax-fitness flips a correct coarse#1: {n_flip}; max-fitness misses GT: "
          f"{n_fit_wrong_but_corr_ok}")


if __name__ == "__main__":
    main()
