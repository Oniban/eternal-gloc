#!/usr/bin/env python3
"""Ambiguity harness: does a candidate score better than the coarse BEV at ranking the true pose?

For each scenario it extracts the top-K distinct coarse candidates (across the four
orientation-pruned yaws), finds the candidate nearest ground truth, and reports that candidate's
rank under several signals:

  coarse      the 0.25 m binary height-union BEV score (what run.py currently argmaxes)
  align[t]    fraction of scan points within t metres of a map point at the candidate pose
  ceiling[t]  the same restricted to the top ceiling band (the part that repeats least)

If a signal ranks the true candidate first where `coarse` does not, that is the signal worth
folding into the pipeline -- measured, not guessed. A GT-consistency check also prints the
candidate's e_t so genuine aliasing can be told apart from a pipeline bug.

Usage:
  python3.12 tools/diag_ambiguity.py --map map/prior_map.pcd --scenarios latest_scenarios/dev/A \
      --gt latest_scenarios/dev/gt/gt.txt --ids-from /tmp/.../failures.csv --limit 32
"""
import argparse
import csv
import os
import sys

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines"))
from common.bev import build_slice_bands, match_scan_to_map_topk
from common.orientation import dominant_normal, yaw_candidates_deg
from common.pcd import load_xyz_f32

RES, YAW_STEP, FINE_STEP, FINE_WIN = 0.25, 3.0, 0.5, 4.5
TOP_K = 30
ORIENT_CAP, ORIENT_SEED = 200_000, 0


def load_gt(path):
    d = {}
    for line in open(path):
        f = line.split()
        if len(f) >= 13:
            v = np.array(list(map(float, f[1:13]))).reshape(3, 4)
            d[f[0]] = v
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--ids-from", help="CSV with a scenario column; run only those ids")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--taus", default="0.05,0.1,0.2,0.3")
    ap.add_argument("--no-fine", action="store_true", help="rank coarse (unrefined) candidates")
    args = ap.parse_args()

    taus = [float(t) for t in args.taus.split(",")]
    gt = load_gt(args.gt)

    # Open3D keeps the baked normals; the coarse search path uses the lighter loader, so load
    # both: shifted points (float32) for the search, and a KD-tree for the alignment signals.
    pcd = o3d.io.read_point_cloud(args.map)
    map_pts = np.asarray(pcd.points)
    x_min, y_min = float(map_pts[:, 0].min()), float(map_pts[:, 1].min())
    z_min, z_max = float(map_pts[:, 2].min()), float(map_pts[:, 2].max())
    length, width = float(map_pts[:, 0].max()) - x_min, float(map_pts[:, 1].max()) - y_min
    shift = np.array([x_min, y_min, 0.0], dtype=np.float64)
    shifted = (map_pts - shift).astype(np.float32)
    qhalf = min(75.0, min(length, width) / 2.5)
    bands, weights = build_slice_bands(z_min, z_max)
    ceil_lo = bands[-1][0]

    print("building KD-trees...", flush=True)
    tree_all = cKDTree(shifted)
    ceil_mask = map_pts[:, 2] >= ceil_lo
    tree_ceil = cKDTree(shifted[ceil_mask])
    print(f"map {shifted.shape[0]} pts, ceiling {int(ceil_mask.sum())} pts", flush=True)

    map_orientation = dominant_normal(map_pts, max_points=ORIENT_CAP, seed=ORIENT_SEED)
    if not (map_orientation.ok and map_orientation.is_manhattan):
        map_orientation = None

    ids = sorted(d for d in os.listdir(args.scenarios)
                 if os.path.isdir(os.path.join(args.scenarios, d)))
    if args.ids_from:
        with open(args.ids_from) as f:
            keep = {r["scenario"] for r in csv.DictReader(f)}
        ids = [i for i in ids if i in keep]
    if args.limit:
        ids = ids[:args.limit]

    signals = ["coarse"] + [f"align[{t:g}]" for t in taus] + [f"ceil[{t:g}]" for t in taus]
    hdr = f"{'scen':>6} {'e_t@c0':>7} " + " ".join(f"{s:>10}" for s in signals)
    print("\nrank of the true-near candidate under each signal (1 = best):")
    print(hdr)
    rank_hits = {s: 0 for s in signals}
    n = 0
    for sid in ids:
        if sid not in gt:
            continue
        scan = np.asarray(o3d.io.read_point_cloud(
            os.path.join(args.scenarios, sid, "lidar.pcd")).points).astype(np.float32)
        yaws = None
        if map_orientation is not None:
            so = dominant_normal(scan)
            if so.ok:
                yaws = yaw_candidates_deg(map_orientation.normal_deg, so.normal_deg)
        cands = match_scan_to_map_topk(
            scan, shifted, length, width, bands, weights, resolution=RES, yaw_step_deg=YAW_STEP,
            query_half_extent_m=qhalf, fine_yaw_step_deg=(None if args.no_fine else FINE_STEP), fine_yaw_win_deg=FINE_WIN,
            top_k=TOP_K, per_yaw=8, yaw_candidates_deg=yaws)
        gx, gy = gt[sid][0, 3] - x_min, gt[sid][1, 3] - y_min
        gyaw = np.arctan2(gt[sid][1, 0], gt[sid][0, 0])

        vals = {s: [] for s in signals}
        ets = []
        for x, y, yaw, score in cands:
            c, sn = np.cos(yaw), np.sin(yaw)
            world = np.empty_like(scan, dtype=np.float64)
            world[:, 0] = c * scan[:, 0] - sn * scan[:, 1] + x
            world[:, 1] = sn * scan[:, 0] + c * scan[:, 1] + y
            world[:, 2] = scan[:, 2] + 1.0
            d_all, _ = tree_all.query(world, workers=-1)
            cmask = world[:, 2] >= ceil_lo
            d_ceil = d_all if cmask.sum() == 0 else tree_ceil.query(world[cmask], workers=-1)[0]
            vals["coarse"].append(score)
            for t in taus:
                vals[f"align[{t:g}]"].append(float((d_all < t).mean()))
                vals[f"ceil[{t:g}]"].append(float((d_ceil < t).mean()) if d_ceil.size else 0.0)
            # distance of candidate from GT (position + yaw), to locate the true one
            dy = np.degrees(abs(((yaw - gyaw + np.pi) % (2 * np.pi)) - np.pi))
            ets.append((np.hypot(x - gx, y - gy), dy))

        # true-near candidate = first with <3 m and <15 deg
        true_idx = next((i for i, (dp, dy) in enumerate(ets) if dp < 3.0 and dy < 15.0), None)
        if true_idx is None:
            print(f"{sid:>6} {'NO TRUE CAND IN TOP-%d' % TOP_K:>7}")
            continue
        n += 1
        ranks = []
        for s in signals:
            order = np.argsort(-np.array(vals[s]))
            r = int(np.where(order == true_idx)[0][0]) + 1
            ranks.append(r)
            if r == 1:
                rank_hits[s] += 1
        print(f"{sid:>6} {ets[true_idx][0]:>7.2f} " + " ".join(f"{r:>10d}" for r in ranks))

    print(f"\nsignal                    top-1 on {n} scenarios")
    for s in signals:
        print(f"  {s:22s} {rank_hits[s]:>3}/{n}")


if __name__ == "__main__":
    main()
