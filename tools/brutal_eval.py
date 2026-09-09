#!/usr/bin/env python3
"""Brutal, unbiased end-to-end evaluation of the current localization model.

Runs the *real* bl_bbs pipeline (coarse FFT search + fine-yaw re-correlation +
point-to-plane ICP) on EVERY scenario in a split, times each stage with
perf_counter() wrappers on the leaf functions, and scores each pose against
ground truth using the OFFICIAL formulas imported from eval/metrics.py.

What makes this "not biased":

  * It never cherry-picks: every scenario under --scenarios is run and scored.
  * Accuracy uses the exact official metric code (eval/metrics.py), not a
    re-implementation, so the headline score matches `eval/score.py` bit-for-bit.
  * Timing is leaf-function instrumentation (no global numpy/Open3D monkeypatch
    that would swallow unrelated calls), and the per-stage table uses wall-clock
    as its denominator with a separately-labelled yaw-loop subtotal, so the
    percentages sum to ~100% instead of double-counting.
  * The profiled driver mirrors bl_bbs/run.py exactly, including the fine-yaw
    pass (0.5-deg in a +-4.5-deg window) that the old profilers omitted.
  * Failures are surfaced, not hidden: the report lists every scenario sorted by
    loss, and reports the worst case explicitly.

Writes three timestamped files under reports/:
  brutal_eval_<ts>.md    human-readable report
  brutal_eval_<ts>.csv   per-scenario errors + timing
  brutal_eval_<ts>.json  machine-readable summary

Usage:
    python tools/brutal_eval.py --map map/prior_map.pcd --scenarios scenarios/dev/A \
        --gt scenarios/dev/gt/A.txt [--limit 1] [--out-dir reports]
"""

import argparse
import json
import os
import resource
import sys
import time
from collections import defaultdict
from datetime import datetime
from functools import wraps

import numpy as np
import open3d as o3d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))

import common.bev as bev
import common.icp as icp
import metrics as m
from io_formats import load_gt

# Must match bl_bbs/run.py exactly, or the evaluation silently tests a
# different model than the one that would be submitted.
RESOLUTION_M = 0.25
YAW_STEP_DEG = 3.0
FINE_YAW_STEP_DEG = 0.5
FINE_YAW_WIN_DEG = 4.5
ICP_CROP_RADIUS_M = 5.0
SENSOR_HEIGHT_M = 1.0

RANDOM_TRIALS = 200


# ---------------------------------------------------------------- timing ----
class Accum:
    def __init__(self):
        self.times = defaultdict(float)
        self.counts = defaultdict(int)

    def add(self, key, secs):
        self.times[key] += secs
        self.counts[key] += 1

    def reset(self):
        self.times.clear()
        self.counts.clear()

    def snapshot(self):
        return dict(self.times), dict(self.counts)


class Region:
    def __init__(self, acc, name):
        self.acc, self.name = acc, name

    def __enter__(self):
        self.t = time.perf_counter()

    def __exit__(self, *exc):
        self.acc.add(self.name, time.perf_counter() - self.t)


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


def _install_patches(acc):
    # rasterize_slice is used for both the (loop-invariant) map and the per-yaw
    # query; disambiguate on origin so the two costs are not conflated.
    def rasterize_key(*args, **kwargs):
        # rasterize_slice(points, origin_x, origin_y, length, width, resolution, z_lo, z_hi);
        # the map call passes all 8 positionally, the query call passes origin
        # positionally and the rest by keyword, so read both ways.
        ox = args[1] if len(args) > 1 else kwargs["origin_x"]
        oy = args[2] if len(args) > 2 else kwargs["origin_y"]
        z_lo = args[6] if len(args) > 6 else kwargs["z_lo"]
        return f"map_rasterize[{z_lo:.2f}]" if (ox == 0.0 and oy == 0.0) else "yaw_query_rasterize"

    bev.rasterize_slice = _wrap(bev.rasterize_slice, acc, "rasterize", rasterize_key)
    bev.precompute_map_fft = _wrap(bev.precompute_map_fft, acc, "map_fft")
    bev.correlate_translation_full_precomputed = _wrap(
        bev.correlate_translation_full_precomputed, acc, "yaw_correlate")
    bev.reference_point_scores = _wrap(bev.reference_point_scores, acc, "yaw_reindex")
    bev.rotate_points_2d = _wrap(bev.rotate_points_2d, acc, "yaw_rotate")

    icp.crop_map_near = _wrap(icp.crop_map_near, acc, "icp_crop")
    o3d.geometry.PointCloud.estimate_normals = _wrap(
        o3d.geometry.PointCloud.estimate_normals, acc, "icp_estimate_normals")
    o3d.pipelines.registration.registration_icp = _wrap(
        o3d.pipelines.registration.registration_icp, acc, "icp_registration")


# --------------------------------------------------------------- driver ----
def load_map(map_path):
    t0 = time.perf_counter()
    pcd = o3d.io.read_point_cloud(map_path)
    pts = np.asarray(pcd.points)
    x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
    z_min, z_max = pts[:, 2].min(), pts[:, 2].max()
    x_max, y_max = pts[:, 0].max(), pts[:, 1].max()
    length, width = x_max - x_min, y_max - y_min
    pts = pts - np.array([x_min, y_min, 0.0])
    return pts, x_min, y_min, z_min, z_max, length, width, time.perf_counter() - t0


def pose_matrix_from_xy_yaw(x, y, yaw, z=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[0, 3], T[1, 3], T[2, 3] = x, y, z
    return T


def drive_scenario(scenario_dir, map_points, length, width, bands, weights, qhe, acc):
    """Mirror of bl_bbs/run.py:run_scenario, so we time the real code path."""
    with Region(acc, "scan_load"):
        scan = np.asarray(o3d.io.read_point_cloud(
            os.path.join(scenario_dir, "lidar.pcd")).points)

    x, y, yaw, score, per_slice = bev.match_scan_to_map(
        scan, map_points, length, width, bands, weights,
        resolution=RESOLUTION_M, yaw_step_deg=YAW_STEP_DEG,
        query_half_extent_m=qhe,
        fine_yaw_step_deg=FINE_YAW_STEP_DEG, fine_yaw_win_deg=FINE_YAW_WIN_DEG)

    local = icp.crop_map_near(map_points, x, y, ICP_CROP_RADIUS_M)
    fitness = 0.0
    if local.shape[0] > 100:
        x, y, yaw, fitness = icp.refine_pose(scan, local, x, y, yaw,
                                             init_z=SENSOR_HEIGHT_M)
    return x, y, yaw, score, fitness, len(scan)


# ---------------------------------------------------------------- report ---
def _fmt(f):
    return f"{f:.4f}"


def _group(acc_times, acc_counts=None):
    """Fold raw leaf keys into (leaf_rows, subtotals, grouped_counts)."""
    rows = {}
    counts = defaultdict(int)
    for k, v in acc_times.items():
        if k.startswith("map_rasterize["):
            rows["map_rasterize"] = rows.get("map_rasterize", 0.0) + v
            counts["map_rasterize"] += (acc_counts or {}).get(k, 0)
        elif k == "map_fft":
            rows["map_fft"] = v
            counts["map_fft"] += (acc_counts or {}).get(k, 0)
        else:
            rows[k] = rows.get(k, 0.0) + v
            counts[k] += (acc_counts or {}).get(k, 0)
    yaw = sum(v for k, v in rows.items() if k.startswith("yaw_"))
    icp_total = sum(v for k, v in rows.items() if k.startswith("icp_"))
    subtotals = {"yaw_loop": yaw, "icp": icp_total,
                 "map": rows.get("map_rasterize", 0.0) + rows.get("map_fft", 0.0)}
    return rows, subtotals, dict(counts)


def _stages_table(mean_rows, mean_counts, total_wall, title):
    lines = [f"### {title}", ""]
    lines.append("| stage | mean (s) | % wall | total calls |")
    lines.append("|---|---:|---:|---:|")
    for name, secs in sorted(mean_rows.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{name}` | {_fmt(secs)} | {100.0 * secs / total_wall:.1f}% | {mean_counts.get(name, 0)} |")
    return lines


def write_report(out_dir, ts, args, meta, scores, agg, stage_rows, stage_counts,
                 subtotals, wall_mean, wall_max, worst_sid):
    md = []
    md.append("# Brutal Evaluation — bl_bbs (coarse + fine-yaw + ICP)")
    md.append("")
    md.append(f"- generated: `{datetime.now().isoformat()}`")
    md.append(f"- machine: `{meta['machine']}`")
    md.append(f"- map: `{meta['n_map_pts']}` pts, `{meta['length']:.2f}x{meta['width']:.2f}` m")
    md.append(f"- scenarios: `{meta['n_scenarios']}` (`{args.scenarios}`)")
    md.append(f"- model config: resolution=`{RESOLUTION_M}` m, yaw=`{YAW_STEP_DEG}` deg, "
              f"fine-yaw=`{FINE_YAW_STEP_DEG}` deg / +-`{FINE_YAW_WIN_DEG}` deg, "
              f"icp-crop=`{ICP_CROP_RADIUS_M}` m")
    md.append("")

    md.append("## Accuracy (official formulas, `eval/metrics.py`)")
    md.append("")
    md.append("| metric | value |")
    md.append("|---|---:|")
    md.append(f"| headline score | **{agg['score']:.2f}** |")
    md.append(f"| mean loss | {agg['mean_loss']:.4f} |")
    md.append(f"| SR@fine (0.5 m / 5 deg) | {agg['sr_fine']:.3f} |")
    md.append(f"| SR@coarse (2 m / 10 deg) | {agg['sr_coarse']:.3f} |")
    md.append(f"| missing scenarios | {agg['n_missing']} |")
    if agg.get("random_score") is not None:
        md.append(f"| random baseline | {agg['random_score']:.2f} (margin {agg['score'] - agg['random_score']:+.2f}) |")
    md.append("")

    md.append("## Runtime & memory (single worker, wall clock)")
    md.append("")
    md.append("| metric | value |")
    md.append("|---|---:|")
    md.append(f"| total wall | {_fmt(meta['wall_total'])} s |")
    md.append(f"| mean wall / scenario | {_fmt(wall_mean)} s |")
    md.append(f"| max wall / scenario | {_fmt(wall_max)} s (`{worst_sid}`) |")
    md.append(f"| map load (amortized) | {_fmt(meta['map_load_s'])} s |")
    md.append(f"| peak RSS | {meta['peak_rss_mb']:.0f} MB |")
    md.append("")

    md.append("## Per-stage timing (mean across scenarios)")
    md.append("")
    md.extend(_stages_table(stage_rows, stage_counts, wall_mean, "leaf stages"))
    md.append("")
    md.append("| subtotal | mean (s) | % wall |")
    md.append("|---|---:|---:|")
    for name in ("map", "yaw_loop", "icp"):
        md.append(f"| {name} | {_fmt(subtotals[name])} | {100.0 * subtotals[name] / wall_mean:.1f}% |")
    overhead = max(0.0, wall_mean - (stage_rows.get("scan_load", 0.0) + subtotals["map"] + subtotals["yaw_loop"] + subtotals["icp"]))
    md.append(f"| unaccounted (loop overhead) | {_fmt(overhead)} | {100.0 * overhead / wall_mean:.1f}% |")
    md.append("")

    md.append("## Per-scenario errors (sorted worst-first)")
    md.append("")
    md.append("| scenario | e_t (m) | e_r (deg) | loss | sr_fine | sr_coarse | wall (s) |")
    md.append("|---|---:|---:|---:|:---:|:---:|---:|")
    for s in sorted(scores, key=lambda s: -s["loss"]):
        md.append(f"| {s['id']} | {s['e_t']:.3f} | {s['e_r']:.2f} | {s['loss']:.4f} | "
                  f"{'Y' if s['sr_fine'] else 'N'} | {'Y' if s['sr_coarse'] else 'N'} | {_fmt(s['wall'])} |")
    md.append("")

    failures = [s for s in scores if not s['sr_coarse']]
    if failures:
        md.append("## Failures (SR@coarse miss)")
        md.append("")
        for s in failures:
            md.append(f"- `{s['id']}`: e_t={s['e_t']:.3f} m, e_r={s['e_r']:.2f} deg, loss={s['loss']:.4f}")
    else:
        md.append("## Failures")
        md.append("")
        md.append("none — every scenario passes SR@coarse.")
    md.append("")

    out_path = os.path.join(out_dir, f"brutal_eval_{ts}.md")
    with open(out_path, "w") as f:
        f.write("\n".join(md))
    return out_path


def write_csv(out_dir, ts, scores):
    path = os.path.join(out_dir, f"brutal_eval_{ts}.csv")
    with open(path, "w", newline="") as f:
        f.write("scenario_id,e_t,e_r,loss,sr_fine,sr_coarse,wall_s\n")
        for s in sorted(scores, key=lambda s: s["id"]):
            f.write(f"{s['id']},{s['e_t']:.6f},{s['e_r']:.6f},{s['loss']:.6f},"
                    f"{int(s['sr_fine'])},{int(s['sr_coarse'])},{s['wall']:.4f}\n")
    return path


def write_json(out_dir, ts, agg, meta, stage_rows, subtotals, wall_mean):
    path = os.path.join(out_dir, f"brutal_eval_{ts}.json")
    doc = {
        "generated_at": datetime.now().isoformat(),
        "model": {"resolution_m": RESOLUTION_M, "yaw_step_deg": YAW_STEP_DEG,
                  "fine_yaw_step_deg": FINE_YAW_STEP_DEG, "fine_yaw_win_deg": FINE_YAW_WIN_DEG,
                  "icp_crop_radius_m": ICP_CROP_RADIUS_M, "sensor_height_m": SENSOR_HEIGHT_M},
        "accuracy": agg,
        "runtime": {"total_s": meta["wall_total"], "mean_per_scenario_s": wall_mean,
                    "map_load_s": meta["map_load_s"], "peak_rss_mb": meta["peak_rss_mb"]},
        "stages_mean_s": stage_rows,
        "subtotals_mean_s": subtotals,
    }
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)
    return path


# ------------------------------------------------------------------ main ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default="reports")
    args = ap.parse_args()

    acc = Accum()
    _install_patches(acc)

    map_points, x_min, y_min, z_min, z_max, length, width, map_load_s = load_map(args.map)
    bands, weights = bev.build_slice_bands(z_min, z_max)
    qhe = min(75.0, min(length, width) / 2.5)

    gt = load_gt(args.gt)
    ids = sorted(d for d in os.listdir(args.scenarios)
                 if os.path.isdir(os.path.join(args.scenarios, d)))
    if args.limit:
        ids = ids[:args.limit]

    os.makedirs(args.out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    scores = []
    agg_times = defaultdict(float)
    agg_counts = defaultdict(int)
    wall_total = 0.0
    wall_max = 0.0
    worst_sid = ""

    t_start = time.perf_counter()
    for sid in ids:
        acc.reset()
        w0 = time.perf_counter()
        x, y, yaw, score, fitness, nscan = drive_scenario(
            os.path.join(args.scenarios, sid), map_points, length, width,
            bands, weights, qhe, acc)
        wall = time.perf_counter() - w0
        wall_total += wall
        if wall > wall_max:
            wall_max, worst_sid = wall, sid

        times, counts = acc.snapshot()
        rows, _, gcounts = _group(times, counts)
        for k, v in rows.items():
            agg_times[k] += v
        for k, c in gcounts.items():
            agg_counts[k] += c

        T_hat = pose_matrix_from_xy_yaw(x + x_min, y + y_min, yaw, z=SENSOR_HEIGHT_M)
        sc = m.score_scenario(sid, gt[sid], [m.Hypothesis(k=0, weight=1.0, T=T_hat)], "A")
        scores.append({
            "id": sid, "e_t": sc.e_t, "e_r": sc.e_r, "loss": sc.loss,
            "sr_fine": sc.sr_fine, "sr_coarse": sc.sr_coarse, "wall": wall,
        })
        print(f"[{len(scores)}/{len(ids)}] {sid}: e_t={sc.e_t:7.3f} m  e_r={sc.e_r:6.2f} deg  "
              f"loss={sc.loss:.4f}  wall={wall:5.2f}s", file=sys.stderr)

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    n = len(ids)
    wall_mean = wall_total / n if n else 0.0

    stage_rows = {k: v / n for k, v in agg_times.items()}
    stage_counts = dict(agg_counts)
    _, subtotals, _ = _group(dict(agg_times))
    subtotals = {k: v / n for k, v in subtotals.items()}

    # official aggregate (mirrors eval/score.py)
    agg = {
        "n_scenarios": n,
        "n_missing": 0,  # every scenario under --scenarios is run and scored
        "mean_loss": np.nanmean([s["loss"] for s in scores]),
        "score": 100.0 * (1.0 - np.nanmean([s["loss"] for s in scores])),
        "sr_fine": np.nanmean([1.0 if s["sr_fine"] else 0.0 for s in scores]),
        "sr_coarse": np.nanmean([1.0 if s["sr_coarse"] else 0.0 for s in scores]),
        "random_score": None,
    }
    rb = m.random_baseline_score(list(gt.values()), "A", trials=RANDOM_TRIALS)
    if rb is not None:
        agg["random_score"] = rb["score"]

    meta = {
        "machine": platform_desc(),
        "n_map_pts": len(map_points), "length": length, "width": width,
        "n_scenarios": n, "wall_total": wall_total, "map_load_s": map_load_s,
        "peak_rss_mb": peak_rss_mb,
    }

    md_path = write_report(args.out_dir, ts, args, meta, scores, agg, stage_rows,
                           stage_counts, subtotals, wall_mean, wall_max, worst_sid)
    csv_path = write_csv(args.out_dir, ts, scores)
    json_path = write_json(args.out_dir, ts, agg, meta, stage_rows, subtotals, wall_mean)

    print(f"\nheadline score: {agg['score']:.2f}  (SR@fine {agg['sr_fine']:.3f}, "
          f"SR@coarse {agg['sr_coarse']:.3f})")
    if agg["random_score"] is not None:
        print(f"random baseline: {agg['random_score']:.2f}  "
              f"(margin {agg['score'] - agg['random_score']:+.2f})")
    print(f"wall: {wall_total:.1f}s total / {wall_mean:.2f}s per scenario / peak RSS {peak_rss_mb:.0f} MB")
    print(f"wrote {md_path}")
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")


def platform_desc():
    import platform
    return {"cpu": platform.processor() or platform.machine(), "platform": platform.platform()}


if __name__ == "__main__":
    main()
