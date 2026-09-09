#!/usr/bin/env python3
"""Stage-level profiler for the bl_bbs localization pipeline.

Instead of re-implementing the matching loop (which drifts when a repo
changes it), this script imports the repo it lives in, monkey-patches the
leaf functions in `common.bev` / `common.icp` with perf_counter() wrappers,
and then calls the repo's *real* `match_scan_to_map` + ICP driver. It therefore
profiles whatever pipeline the current repo actually runs, including the
"ours" fork's multi-hypothesis path (extract_peak_candidates + NMS + up to 20
ICP refinements).

Leaf stages timed (auto-detected — absent functions are simply not patched):

    scan_load            read lidar.pcd
    map_rast[z]          per-band map rasterization (loop-invariant -> hoistable)
    map_fft              the 5 map FFTs (loop-invariant -> hoistable)
    yaw.rotate           rotate scan points (120x)
    yaw.query_rasterize  rasterize rotated scan (600x)
    yaw.correlate        query FFT + complex-mul + IFFT (600x)   <- dominates
    yaw.reindex          reference_point_scores (600x)
    yaw.extract_peaks    top-K local maxima extraction (per yaw, "ours" fork only)
    yaw.nms              non-max suppression ("ours" fork only)
    icp.crop             crop_map_near (per hypothesis)
    icp.estimate_normals Open3D normal re-estimate (per hypothesis)
    icp.registration     Open3D point-to-plane ICP (per hypothesis)

Any time not attributed to the above shows up as "unaccounted (loop overhead)"
so python-level scaffolding is not silently hidden.

Usage:
    python tools/profile_stages.py --map map/prior_map.pcd --scenario scenarios/dev/A/000000
    python tools/profile_stages.py --map map/prior_map.pcd --scenarios scenarios/dev/A --limit 5
Every run also writes a results text file (see --out).
"""

import argparse
import inspect
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from functools import wraps

import numpy as np

RESOLUTION_M = 0.25
YAW_STEP_DEG = 3.0
# The current model (bl_bbs/run.py) runs a coarse 3-deg pass followed by a fine
# 0.5-deg re-correlation in a +-4.5-deg window around the coarse winner. A
# profiler that omits the fine pass measures a *stale* model (it undercounts the
# yaw loop by ~14%). These must match run.py exactly or the timing is biased.
FINE_YAW_STEP_DEG = 0.5
FINE_YAW_WIN_DEG = 4.5
ICP_CROP_RADIUS_M = 5.0
SENSOR_HEIGHT_M = 1.0


class Tee:
    """Mirror stdout to a file so every printed result is saved."""

    def __init__(self, path):
        self.console = sys.stdout
        self.file = open(path, "w", encoding="utf-8")

    def write(self, data):
        self.console.write(data)
        self.file.write(data)

    def flush(self):
        self.console.flush()
        self.file.flush()

    def close(self):
        self.file.close()


class Accum:
    def __init__(self):
        self.times = defaultdict(float)
        self.counts = defaultdict(int)

    def add(self, name, secs):
        self.times[name] += secs
        self.counts[name] += 1

    def reset(self):
        self.times.clear()
        self.counts.clear()

    def snapshot(self):
        return dict(self.times), dict(self.counts)


def _wrap(fn, acc, key, keyfn=None):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        k = keyfn(*args, **kwargs) if keyfn else key
        t = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            acc.add(k, time.perf_counter() - t)
    return wrapper


def _load_modules():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines"))
    import open3d as o3d
    import common.bev as bev
    import common.icp as icp
    return bev, icp, o3d


def _install_patches(bev, icp, o3d, acc):
    _map_rast_key = lambda points, origin_x, origin_y, length, width, resolution, z_lo, z_hi: (
        f"map_rast[{z_lo:.2f}]" if (origin_x == 0.0 and origin_y == 0.0) else "yaw.query_rasterize")

    if hasattr(bev, "rasterize_slice"):
        bev.rasterize_slice = _wrap(bev.rasterize_slice, acc, "rasterize", _map_rast_key)
    if hasattr(bev, "precompute_map_fft"):
        bev.precompute_map_fft = _wrap(bev.precompute_map_fft, acc, "map_fft")
    if hasattr(bev, "correlate_translation_full_precomputed"):
        bev.correlate_translation_full_precomputed = _wrap(
            bev.correlate_translation_full_precomputed, acc, "yaw.correlate")
    if hasattr(bev, "reference_point_scores"):
        bev.reference_point_scores = _wrap(bev.reference_point_scores, acc, "yaw.reindex")
    if hasattr(bev, "rotate_points_2d"):
        bev.rotate_points_2d = _wrap(bev.rotate_points_2d, acc, "yaw.rotate")
    if hasattr(bev, "extract_peak_candidates"):
        bev.extract_peak_candidates = _wrap(bev.extract_peak_candidates, acc, "yaw.extract_peaks")
    if hasattr(bev, "nms_candidates"):
        bev.nms_candidates = _wrap(bev.nms_candidates, acc, "yaw.nms")

    if hasattr(icp, "crop_map_near"):
        icp.crop_map_near = _wrap(icp.crop_map_near, acc, "icp.crop")
    o3d.geometry.PointCloud.estimate_normals = _wrap(
        o3d.geometry.PointCloud.estimate_normals, acc, "icp.estimate_normals")
    o3d.pipelines.registration.registration_icp = _wrap(
        o3d.pipelines.registration.registration_icp, acc, "icp.registration")


def load_map(map_path, o3d):
    pts = np.asarray(o3d.io.read_point_cloud(map_path).points)
    x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
    z_min, z_max = pts[:, 2].min(), pts[:, 2].max()
    x_max, y_max = pts[:, 0].max(), pts[:, 1].max()
    length, width = x_max - x_min, y_max - y_min
    return pts - np.array([x_min, y_min, 0.0]), x_min, y_min, z_min, z_max, length, width


def drive_scenario(scenario_dir, map_points, length, width, slice_bands, slice_weights,
                   qhe, yaw_step_deg, bev, icp, o3d, acc):
    """Replay the repo's actual run_scenario driver, using return_candidates when
    supported (exactly what bl_bbs/run.py does in the 'ours' fork)."""
    with _Region(acc, "scan_load"):
        scan = np.asarray(
            o3d.io.read_point_cloud(os.path.join(scenario_dir, "lidar.pcd")).points)

    params = inspect.signature(bev.match_scan_to_map).parameters
    has_candidates = "return_candidates" in params
    base = dict(resolution=RESOLUTION_M, yaw_step_deg=yaw_step_deg, query_half_extent_m=qhe,
                fine_yaw_step_deg=FINE_YAW_STEP_DEG, fine_yaw_win_deg=FINE_YAW_WIN_DEG)

    n_icp = 0
    if has_candidates:
        cands = bev.match_scan_to_map(
            scan, map_points, length, width, slice_bands, slice_weights,
            return_candidates=True, raw_top_k=30, max_candidates=20, **base)
        for cand in cands:
            x, y, yaw = cand["x"], cand["y"], cand["yaw"]
            local = icp.crop_map_near(map_points, x, y, ICP_CROP_RADIUS_M)
            if local.shape[0] > 100:
                n_icp += 1
                icp.refine_pose(scan, local, x, y, yaw, init_z=SENSOR_HEIGHT_M)
    else:
        x, y, yaw, score, per_slice = bev.match_scan_to_map(
            scan, map_points, length, width, slice_bands, slice_weights, **base)
        local = icp.crop_map_near(map_points, x, y, ICP_CROP_RADIUS_M)
        if local.shape[0] > 100:
            n_icp += 1
            icp.refine_pose(scan, local, x, y, yaw, init_z=SENSOR_HEIGHT_M)

    return scan.shape[0], n_icp


class _Region:
    def __init__(self, acc, name):
        self.acc = acc
        self.name = name

    def __enter__(self):
        self.t = time.perf_counter()

    def __exit__(self, *exc):
        self.acc.add(self.name, time.perf_counter() - self.t)


def _group(times, counts, wall):
    """Fold raw stage keys into a clean table and compute the unaccounted residual."""
    rows = {}
    band_rows = {}
    grouped_counts = {}
    for name, secs in times.items():
        if name.startswith("map_rast["):
            band_rows[name] = secs
            rows["map_rasterize (5 bands)"] = rows.get("map_rasterize (5 bands)", 0.0) + secs
            grouped_counts["map_rasterize (5 bands)"] = counts.get(name, 0)
        elif name == "map_fft":
            rows["map_fft (5 bands)"] = secs
            grouped_counts["map_fft (5 bands)"] = counts.get(name, 0)
        elif name.startswith("yaw."):
            key = "yaw_loop:" + name[4:]
            rows[key] = secs
            grouped_counts[key] = counts.get(name, 0)
        elif name.startswith("icp."):
            key = "icp:" + name[4:]
            rows[key] = secs
            grouped_counts[key] = counts.get(name, 0)
        else:
            rows[name] = secs
            grouped_counts[name] = counts.get(name, 0)
    yaw_total = sum(v for k, v in rows.items() if k.startswith("yaw_loop:"))
    if yaw_total:
        rows["yaw_loop (TOTAL)"] = yaw_total
    accounted = sum(v for k, v in rows.items() if k != "yaw_loop (TOTAL)")
    rows["unaccounted (loop overhead)"] = max(0.0, wall - accounted)
    return rows, band_rows, grouped_counts


def print_table(rows, total, title, counts=None):
    print(f"\n=== {title} ({total:.3f}s total) ===")
    print(f"{'stage':30s} {'seconds':>10s} {'% wall':>8s} {'calls':>8s}")
    print("-" * 60)
    # Parent subtotal rows (e.g. "yaw_loop (TOTAL)") are grouping aids only: they
    # are sums of the leaf rows above them, so printing them with their own % of
    # wall would double-count and make the column sum past 100%. Leaf rows sum to
    # ~100% on their own; the subtotal is printed without a percentage.
    subtotal_rows = [k for k in rows if k.endswith("(TOTAL)")]
    leaf = {k: v for k, v in rows.items() if k not in subtotal_rows}
    for name, secs in sorted(leaf.items(), key=lambda kv: -kv[1]):
        c = counts.get(name, "") if counts else ""
        print(f"{name:30s} {secs:10.3f} {100.0 * secs / total:7.1f}% {c:>8}")
    for k in subtotal_rows:
        c = counts.get(k, "") if counts else ""
        print(f"{k:30s} {rows[k]:10.3f}  (subtotal) {c:>8}")


def _run(args):
    bev, icp, o3d = _load_modules()

    t0 = time.perf_counter()
    map_points, x_min, y_min, z_min, z_max, length, width = load_map(args.map, o3d)
    slice_bands, slice_weights = bev.build_slice_bands(z_min, z_max)
    qhe = min(75.0, min(length, width) / 2.5)
    setup_sec = time.perf_counter() - t0
    print(f"map: {map_points.shape[0]} pts, {length:.2f}x{width:.2f}m, "
          f"query_half_extent={qhe:.2f}m  (setup {setup_sec:.2f}s)")
    print(f"match_scan_to_map supports return_candidates: "
          f"{'return_candidates' in inspect.signature(bev.match_scan_to_map).parameters}")

    acc = Accum()
    _install_patches(bev, icp, o3d, acc)

    def one(scenario_dir):
        acc.reset()
        w0 = time.perf_counter()
        nscan, n_icp = drive_scenario(
            scenario_dir, map_points, length, width, slice_bands, slice_weights,
            qhe, args.yaw_step, bev, icp, o3d, acc)
        wall = time.perf_counter() - w0
        times, counts = acc.snapshot()
        return times, counts, wall, nscan, n_icp

    if args.scenario:
        sum_times = defaultdict(float)
        sum_counts = defaultdict(int)
        mean_wall = 0.0
        last_nscan = last_nicp = 0
        for r in range(args.repeat):
            times, counts, wall, nscan, n_icp = one(args.scenario)
            mean_wall += wall / args.repeat
            last_nscan, last_nicp = nscan, n_icp
            for k, v in times.items():
                sum_times[k] += v / args.repeat
                sum_counts[k] = counts[k]
            print(f"repeat {r}: scan={nscan} pts, {n_icp} ICP refinements, wall={wall:.2f}s")
        rows, band_rows, gcounts = _group(dict(sum_times), dict(sum_counts), mean_wall)
        print_table(rows, mean_wall, f"per-stage timing ({args.repeat} run(s))", gcounts)
        if band_rows:
            print("\n=== map rasterization by band (point-count driven) ===")
            for name, secs in sorted(band_rows.items(), key=lambda kv: -kv[1]):
                print(f"{name:30s} {secs:10.3f}")
        return

    ids = sorted(d for d in os.listdir(args.scenarios)
                 if os.path.isdir(os.path.join(args.scenarios, d)))
    if args.limit:
        ids = ids[:args.limit]

    agg_rows = defaultdict(float)
    agg_counts = defaultdict(int)
    mean_wall = 0.0
    for sid in ids:
        times, counts, wall, nscan, n_icp = one(os.path.join(args.scenarios, sid))
        mean_wall += wall / len(ids)
        rows, _, gcounts = _group(times, counts, wall)
        print(f"{sid}: wall={wall:6.2f}s  n_icp={n_icp}  "
              f"yaw={rows.get('yaw_loop (TOTAL)', 0):5.2f}s  "
              f"map_rast={rows.get('map_rasterize (5 bands)', 0):5.2f}s  "
              f"map_fft={rows.get('map_fft (5 bands)', 0):5.2f}s")
        for k, v in rows.items():
            agg_rows[k] += v / len(ids)
            agg_counts[k] += gcounts.get(k, 0)
    # mean_wall is the honest denominator: summing agg_rows would double-count the
    # "yaw_loop (TOTAL)" parent subtotal (it equals the sum of its leaf rows) and
    # inflate the total, understating every stage's share of runtime.
    print_table(dict(agg_rows), mean_wall, f"mean per-stage over {len(ids)} scenarios", dict(agg_counts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True)
    parser.add_argument("--scenario", help="single scenario dir")
    parser.add_argument("--scenarios", help="dir of many scenario subdirs (aggregate)")
    parser.add_argument("--limit", type=int, help="max scenarios to profile with --scenarios")
    parser.add_argument("--repeat", type=int, default=1, help="repeats per scenario (avg out noise)")
    parser.add_argument("--yaw-step", type=float, default=3.0)
    parser.add_argument("--out", help="output text file (default: auto-named with timestamp)")
    args = parser.parse_args()

    if not args.scenario and not args.scenarios:
        parser.error("provide --scenario or --scenarios")

    tag = os.path.basename(os.path.normpath(args.scenario or args.scenarios))
    out_path = args.out or f"profile_stages_{tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    tee = Tee(out_path)
    sys.stdout = tee
    try:
        _run(args)
    finally:
        sys.stdout = tee.console
        tee.close()
    print(f"\nresults written to {out_path}")


if __name__ == "__main__":
    main()
