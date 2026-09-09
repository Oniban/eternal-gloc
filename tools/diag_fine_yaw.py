#!/usr/bin/env python3
"""Ablation for the hypothesis that scenario 000014's aliasing miss is a *yaw-sampling*
artifact, not a genuine correlation dead-heat.

bl_bbs searches yaw on a fixed 3-deg grid. GT yaw for 000014 is 175.86 deg, whose nearest
grid sample is 177 (1.14 deg of query mis-rotation). At fine yaw (175.5-176.0) the GT bay
scores ~2x higher than anything on the coarse grid, so the miss is really 'the coarse grid
never sampled the true yaw'. Test: after the coarse argmax, do a fine yaw sweep in a window
around it (full re-correlation each fine yaw, translation free) and keep the best. If this
fixes 000014 without disturbing the other 39, coarse-to-fine yaw is the fix.

Usage:
  python3.12 tools/diag_fine_yaw.py --map map/prior_map.pcd --scenarios scenarios/dev/A \
      --gt scenarios/dev/gt/A.txt [--scenario 000014] [--fine-step 0.5] [--win-deg 4.5]
"""
import argparse
import os
import sys

import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines", "common"))
from bev import build_slice_bands, rasterize_slice, rotate_points_2d
from bev import correlate_translation_full_precomputed, precompute_map_fft
from diag_aliasing import load_map_and_params, CoarseSearch

RES = 0.25


def argmax_at_yaw(cs, scan, yaw_deg):
    """Full-translation argmax of the combined score for one yaw. Returns
    (score, world_x, world_y, yaw_deg)."""
    yaw = np.radians(yaw_deg)
    rot = rotate_points_2d(scan, yaw)
    nx, ny = cs.nx, cs.ny
    comb = np.zeros((nx, ny), dtype=np.float32)
    for (z_lo, z_hi), (map_f, map_shape), w in zip(cs.slice_bands, cs.map_ffts, cs.slice_weights):
        qg = rasterize_slice(rot, -cs.qhalf, -cs.qhalf, 2 * cs.qhalf, 2 * cs.qhalf, RES, z_lo, z_hi).grid
        fc, (qnx, qny) = correlate_translation_full_precomputed(qg, map_f, map_shape)
        s0 = (qnx - 1) - cs.ref_px
        s1 = (qny - 1) - cs.ref_px
        ss = np.zeros((nx, ny), dtype=fc.dtype)
        i0, i1 = max(0, -s0), min(nx, fc.shape[0] - s0)
        j0, j1 = max(0, -s1), min(ny, fc.shape[1] - s1)
        ss[i0:i1, j0:j1] = fc[s0 + i0:s0 + i1, s1 + j0:s1 + j1]
        comb += w * ss
    i, j = np.unravel_index(np.argmax(comb), comb.shape)
    return float(comb[i, j]), i * RES + cs.x_min, j * RES + cs.y_min, yaw_deg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--fine-step", type=float, default=0.5)
    ap.add_argument("--win-deg", type=float, default=4.5)
    args = ap.parse_args()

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
    cs.x_min, cs.y_min = x_min, y_min

    ids = sorted([args.scenario]) if args.scenario else sorted(
        d for d in os.listdir(args.scenarios) if os.path.isdir(os.path.join(args.scenarios, d)))

    print(f"{'scen':>6} {'coarse':>7} {'coarse_e_t':>10} {'fine':>6} {'fine_e_t':>9} "
          f"{'coarse->fine':>12} {'fine_yaw':>8}")
    n_coarse_ok = n_fine_ok = 0
    n_flip_to_wrong = 0
    for sid in ids:
        scan = np.asarray(o3d.io.read_point_cloud(
            os.path.join(args.scenarios, sid, "lidar.pcd")).points)
        gx, gy, gyaw = gt[sid]

        # coarse argmax (3 deg grid), same as bl_bbs
        _, coarse_peaks = cs.top_peaks(scan, x_min, y_min, max_peaks=1)
        cx, cy, cyaw = coarse_peaks[0][1], coarse_peaks[0][2], coarse_peaks[0][3]
        c_et = np.hypot(cx - gx, cy - gy)

        # fine sweep in a window around the coarse yaw
        fine_ys = np.arange(cyaw - args.win_deg, cyaw + args.win_deg + args.fine_step / 2,
                            args.fine_step)
        fine = max((argmax_at_yaw(cs, scan, yd) for yd in fine_ys), key=lambda r: r[0])
        fs, fx, fy, fyaw = fine
        f_et = np.hypot(fx - gx, fy - gy)

        coarse_ok, fine_ok = c_et <= 2.0, f_et <= 2.0
        n_coarse_ok += coarse_ok
        n_fine_ok += fine_ok
        if coarse_ok and not fine_ok:
            n_flip_to_wrong += 1
        flip = "FIXED" if (not coarse_ok and fine_ok) else ("REGRESS" if n_flip_to_wrong and not coarse_ok else "")
        if coarse_ok and not fine_ok:
            flip = "REGRESS"
        print(f"{sid:>6} {coarse_peaks[0][0]:>7.1f} {c_et:>10.3f} {fs:>6.0f} {f_et:>9.3f} "
              f"{flip:>12} {fyaw:>8.2f}")

    print(f"\ncoarse-only correct (e_t<=2m): {n_coarse_ok}/{len(ids)}")
    print(f"coarse+fine correct           : {n_fine_ok}/{len(ids)}")
    print(f"regressions (coarse ok -> fine wrong): {n_flip_to_wrong}")


if __name__ == "__main__":
    main()
