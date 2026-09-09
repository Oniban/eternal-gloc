#!/usr/bin/env python3
"""Aliasing diagnostic for the bl_bbs coarse SE(2) search.

For one scenario it dumps the top distinct correlation peaks (position clusters merged
across yaws) plus a per-slice breakdown at each. With --sweep it does the census version:
for every scenario in a dir, print the top-3 peaks with score, world pose, and distance to
GT. The census tells us which scenarios are genuinely ambiguous (near-tied runner-up peak
far from the argmax) -- those are the only ones where multi-hypothesis hedging can help
rather than hurt.

Usage:
  # one scenario with per-slice detail
  python3.12 tools/diag_aliasing.py --map map/prior_map.pcd --scenario scenarios/dev/A/000014 --gt scenarios/dev/gt/A.txt
  # census over a whole split
  python3.12 tools/diag_aliasing.py --map map/prior_map.pcd --scenarios-dir scenarios/dev/A --gt scenarios/dev/gt/A.txt --sweep
"""
import argparse
import os
import sys

import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines", "common"))
from bev import build_slice_bands, rasterize_slice, rotate_points_2d
from bev import correlate_translation_full_precomputed, precompute_map_fft

RESOLUTION_M = 0.25
YAW_STEP_DEG = 3.0
K_PER_YAW = 4          # top-K peaks kept per yaw before cross-yaw clustering
SUPPRESS_PX = 8        # suppression radius (px) so one bay is not counted twice in a yaw
CLUSTER_PX = 8         # cluster radius (px) merging the same bay across neighbouring yaws


def parse_gt_pose(line: str):
    f = line.split()
    if len(f) < 13:
        return None
    vals = list(map(float, f[1:13]))
    return np.array(vals).reshape(3, 4)


def load_gt(path):
    gt = {}
    if path and os.path.exists(path):
        for line in open(path):
            f = line.split()
            if f:
                gt[f[0]] = parse_gt_pose(line)
    return gt


class CoarseSearch:
    """Replicates the bl_bbs coarse SE(2) search exactly (same bands/weights/resolution/yaw
    step/query half-extent/map shift) but keeps the top distinct peaks instead of only the
    argmax. Returns peak tuples (score, world_x, world_y, yaw_deg) sorted descending, with
    peaks that are the same physical bay merged across yaws."""

    def __init__(self, map_points, length, width, slice_bands, slice_weights,
                 query_half_extent_m):
        self.map_ffts = None
        self.nx = self.ny = None
        self.ref_px = int(round(query_half_extent_m / RESOLUTION_M))
        self.qhalf = query_half_extent_m
        self.x_min = self.y_min = 0.0
        self.slice_bands, self.slice_weights = slice_bands, slice_weights
        map_grids = [rasterize_slice(map_points, 0.0, 0.0, length, width, RESOLUTION_M, z_lo, z_hi).grid
                     for z_lo, z_hi in slice_bands]
        self.nx, self.ny = map_grids[0].shape
        qn = max(1, int(np.ceil(2 * query_half_extent_m / RESOLUTION_M)))
        self.map_ffts = [precompute_map_fft(g, qn, qn) for g in map_grids]

    def _slice_scores(self, rotated):
        combined = np.zeros((self.nx, self.ny), dtype=np.float32)
        per_slice = []
        for (z_lo, z_hi), (map_f, map_shape), w in zip(self.slice_bands, self.map_ffts, self.slice_weights):
            qg = rasterize_slice(rotated, -self.qhalf, -self.qhalf,
                                 length=2 * self.qhalf, width=2 * self.qhalf,
                                 resolution=RESOLUTION_M, z_lo=z_lo, z_hi=z_hi).grid
            full_corr, (qnx, qny) = correlate_translation_full_precomputed(qg, map_f, map_shape)
            s0 = (qnx - 1) - self.ref_px
            s1 = (qny - 1) - self.ref_px
            ss = np.zeros((self.nx, self.ny), dtype=full_corr.dtype)
            i_lo, i_hi = max(0, -s0), min(self.nx, full_corr.shape[0] - s0)
            j_lo, j_hi = max(0, -s1), min(self.ny, full_corr.shape[1] - s1)
            if i_hi > i_lo and j_hi > j_lo:
                ss[i_lo:i_hi, j_lo:j_hi] = full_corr[s0 + i_lo:s0 + i_hi, s1 + j_lo:s1 + j_hi]
            per_slice.append(ss.copy())
            combined += w * ss
        return combined, per_slice

    def top_peaks(self, scan, x_min, y_min, max_peaks=8):
        """Returns (argmax_pose, merged_peaks) where merged_peaks are (score, world_x, world_y,
        yaw_deg) for up to max_peaks distinct bays, plus per-slice at each via later call."""
        yaws = np.arange(0.0, 2 * np.pi, np.radians(YAW_STEP_DEG))
        self.x_min, self.y_min = x_min, y_min
        best = (None, -np.inf)
        raw = []
        for yaw in yaws:
            rotated = rotate_points_2d(scan, yaw)
            combined, _ = self._slice_scores(rotated)
            i, j = np.unravel_index(np.argmax(combined), combined.shape)
            sc = float(combined[i, j])
            if sc > best[1]:
                best = ((i * RESOLUTION_M + x_min, j * RESOLUTION_M + y_min, yaw), sc)
            # top-K with local suppression inside this yaw
            work = combined.copy()
            for _ in range(K_PER_YAW):
                idx = int(np.argmax(work))
                ci, cj = np.unravel_index(idx, work.shape)
                sc_pk = float(work[ci, cj])
                if sc_pk <= 0.0:
                    break
                raw.append((sc_pk, ci * RESOLUTION_M + x_min, cj * RESOLUTION_M + y_min,
                            np.degrees(yaw)))
                y0, y1 = max(0, ci - SUPPRESS_PX), min(self.nx, ci + SUPPRESS_PX + 1)
                x0, x1 = max(0, cj - SUPPRESS_PX), min(self.ny, cj + SUPPRESS_PX + 1)
                work[y0:y1, x0:x1] = -np.inf
        raw.sort(key=lambda p: -p[0])
        merged = []
        for sc, wx, wy, yawd in raw:
            if not any((m[1] - wx) ** 2 + (m[2] - wy) ** 2 <= (CLUSTER_PX * RESOLUTION_M) ** 2
                       for m in merged):
                merged.append([sc, wx, wy, yawd])
        return best, merged[:max_peaks]

    def per_slice_at(self, scan, wx, wy, yaw_deg):
        gi = int(round((wx - self.x_min) / RESOLUTION_M))
        gj = int(round((wy - self.y_min) / RESOLUTION_M))
        yaw = np.radians(yaw_deg)
        combined, per_slice = self._slice_scores(rotate_points_2d(scan, yaw))
        out = [float(s[gi, gj]) if (0 <= gi < self.nx and 0 <= gj < self.ny) else float("nan")
               for s in per_slice]
        return out, float(combined[gi, gj])


def load_map_and_params(map_path):
    map_pcd = o3d.io.read_point_cloud(map_path)
    mp = np.asarray(map_pcd.points)
    x_min, x_max = mp[:, 0].min(), mp[:, 0].max()
    y_min, y_max = mp[:, 1].min(), mp[:, 1].max()
    z_min, z_max = mp[:, 2].min(), mp[:, 2].max()
    length, width = x_max - x_min, y_max - y_min
    mp = mp - np.array([x_min, y_min, 0.0])
    bands, weights = build_slice_bands(z_min, z_max)
    qhalf = min(75.0, min(length, width) / 2.5)
    return mp, (x_min, y_min), (length, width), bands, weights, qhalf


def one_scenario(args, gt=None):
    mp, (x_min, y_min), (length, width), bands, weights, qhalf = load_map_and_params(args.map)
    scan = np.asarray(o3d.io.read_point_cloud(os.path.join(args.scenario, "lidar.pcd")).points)
    sid = os.path.basename(args.scenario.rstrip("/"))
    gt_pose = gt.get(sid) if gt else None
    gt_world = (gt_pose[0, 3], gt_pose[1, 3]) if gt_pose is not None else None

    cs = CoarseSearch(mp, length, width, bands, weights, qhalf)
    (bx, by, byaw), peaks = cs.top_peaks(scan, x_min, y_min)
    return sid, gt_world, peaks, cs, scan, x_min, y_min


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--scenarios-dir", default=None)
    ap.add_argument("--gt", default=None)
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()
    gt = load_gt(args.gt)

    if args.sweep:
        mp, (x_min, y_min), (length, width), bands, weights, qhalf = load_map_and_params(args.map)
        cs = CoarseSearch(mp, length, width, bands, weights, qhalf)
        print(f"{'scen':>6} {'#1 score':>9} {'#1 (x,y)':>20} {'#2 score':>9} {'#2(x,y)':>20} "
              f"{'gap%':>7} {'#2-#1dist':>9} {'GT at #1?':>8}")
        for d in sorted(os.listdir(args.scenarios_dir)):
            sc = os.path.join(args.scenarios_dir, d)
            if not os.path.isdir(sc):
                continue
            scan = np.asarray(o3d.io.read_point_cloud(os.path.join(sc, "lidar.pcd")).points)
            _, peaks = cs.top_peaks(scan, x_min, y_min)
            g = gt.get(d)
            gt_xy = (g[0, 3], g[1, 3]) if g is not None else (float("nan"), float("nan"))
            p1 = peaks[0] if peaks else (None, 0, 0, 0)
            p2 = peaks[1] if len(peaks) > 1 else None
            gap = 100.0 * (p1[0] - p2[0]) / p1[0] if (p1[0] and p2) else float("nan")
            dist = np.hypot(p1[1] - p2[1], p1[2] - p2[2]) if p2 else float("nan")
            near_gt = np.hypot(p1[1] - gt_xy[0], p1[2] - gt_xy[1]) < 2.0 if g is not None else "?"
            # ceiling (sl4) and upper-rack (sl3) scores at each peak, to test whether the
            # ceiling band ranks the GT bay first even when the weighted sum does not
            s1 = cs.per_slice_at(scan, p1[1], p1[2], p1[3]) if p1[0] else (None, None)
            s2 = cs.per_slice_at(scan, p2[1], p2[2], p2[3]) if p2 else (None, None)
            ceil_agrees = ""
            if s1[0] and s2[0]:
                # does the peak closer to GT also have the higher sl4 (ceiling) score?
                d1 = np.hypot(p1[1] - gt_xy[0], p1[2] - gt_xy[1]) if g is not None else 0.0
                d2 = np.hypot(p2[1] - gt_xy[0], p2[2] - gt_xy[1]) if g is not None else 0.0
                ceil_better_gt = (s1[0][4] > s2[0][4]) if d1 <= d2 else (s2[0][4] > s1[0][4])
                ceil_agrees = "OK" if ceil_better_gt else "WRONG"
            p1s = f"({p1[1]:.0f},{p1[2]:.0f})"
            p2s = f"({p2[1]:.0f},{p2[2]:.0f})" if p2 else "-"
            c1 = f"{s1[0][4]:.0f}" if s1[0] else "-"
            c2 = f"{s2[0][4]:.0f}" if s2[0] else "-"
            print(f"{d:>6} {p1[0] if p1[0] else float('nan'):>9.1f} {p1s:>20} "
                  f"{p2[0] if p2 else float('nan'):>9.1f} {p2s:>20} {gap:>7.2f} {dist:>9.1f} {near_gt!s:>8} "
                  f"ceil1={c1:>5} ceil2={c2:>5} {ceil_agrees:>5}")
        return

    sid, gt_world, peaks, cs, scan, x_min, y_min = one_scenario(args, gt)
    print(f"scenario {sid}: GT world (x={gt_world[0]:.2f}, y={gt_world[1]:.2f})" if gt_world else f"scenario {sid}")
    print(f"{'rank':>4} {'score':>9} {'world_x':>9} {'world_y':>9} {'yaw':>7} {'dist_gt':>8}")
    for r, (sc, wx, wy, yawd) in enumerate(peaks, 1):
        dgt = np.hypot(wx - gt_world[0], wy - gt_world[1]) if gt_world else float("nan")
        print(f"{r:>4} {sc:>9.1f} {wx:>9.2f} {wy:>9.2f} {yawd:>7.1f} {dgt:>8.2f}")
    print("\nper-slice at top 6 peaks (sl0..sl4, raw unweighted):")
    hdr = "  ".join(f"sl{i}" for i in range(5))
    print(f"{'rank':>4} {'dist':>7}  {hdr}")
    for r, (sc, wx, wy, yawd) in enumerate(peaks[:6], 1):
        psv, _ = cs.per_slice_at(scan, wx, wy, yawd)
        dgt = np.hypot(wx - gt_world[0], wy - gt_world[1]) if gt_world else float("nan")
        print(f"{r:>4} {dgt:>7.2f}  " + "  ".join(f"{v:7.1f}" for v in psv))


if __name__ == "__main__":
    main()
