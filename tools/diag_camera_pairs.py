#!/usr/bin/env python3
"""Pairwise camera discrimination on LiDAR's top-2 bays.

The camera is only ever consulted when the top-2 LiDAR bays are near-tied (run_camera.py's
TIE_MARGIN gate), so the question that decides whether it earns its place is not "how does the
camera rank 40 candidates" -- that is the camera-only ranking an earlier diagnostic measured --
but "given the two bays LiDAR cannot separate, does the camera pick the correct one".

This measures exactly that, for four scorers, bucketed by the LiDAR score margin so the
near-tie regime is separable from the easy pairs where the gate never opens:

  edge_sym    the shipped scorer: symmetric binary edge overlap (run_camera.py today)
  edge_one    the same, one-sided (symmetric=False): does not charge the true pose for
              camera-only clutter the map cannot predict
  dense_dt    dense z-buffered map depth -> depth-jump edges -> one-sided distance transform.
              No model, no onnxruntime: tests the front-end fix alone (the shipped front-end
              splats sparse points and Cannys the dots, ~2.5-6% pixel coverage)
  depth_nols  monocular depth (DepthAnything-V2-small ONNX) correlated against rendered map
              depth, at the candidate pose
  depth_ls    the same with the bounded +-0.5 m / +-1 deg local search from f79312e

Every arm scores the same ICP-refined candidates the shipped runner would submit, and uses the
map-frame scan for the LiDAR search (the BEV banding fix), so the pairs are the deployed ones.

Usage:
    python tools/diag_camera_pairs.py --map map/prior_map.pcd --scenarios scenarios/dev/A \
        --gt scenarios/dev/gt/A.txt [--limit N] [--workers 6]
"""

import argparse
import json
import multiprocessing
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
sys.path.insert(0, os.path.join(HERE, "..", "baselines", "bl_bbs"))
sys.path.insert(0, os.path.join(HERE, "..", "baselines", "bl_vpr_rerank"))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))

from PIL import Image

from common.bev import build_slice_bands, match_scan_to_map_topk
from common.icp import crop_map_near, refine_pose
from common.pcd import load_xyz_f32
from common.orientation import dominant_normal, yaw_candidates_deg

from projection import (
    project_points, hypothesis_pose_matrix, remove_occluded, K_from_camera_info,
    T_base_camera_from_calib,
)
from edge_score import image_edge_map, projected_edge_map, score_edge_agreement

# The dense-render and monocular-depth arms need modules that are not part of the shipped
# branch: `depth_render`/`monodepth` live on origin/anshs-camera-obsession and the ONNX model
# they load is fetched, not tracked. They are optional so this tool runs standalone, which is
# what makes the two shipped arms below reproducible from a clean checkout.
try:
    from depth_render import render_depth, depth_edge_map, distance_transform_score
    from monodepth import load_session, predict_depth, depth_match_score
    HAVE_DEPTH = True
except ImportError:  # pragma: no cover
    HAVE_DEPTH = False

from common.submission_writer import pose_matrix_from_xy_yaw
from metrics import pose_error, is_success, S_FINE_TRANS_M, S_FINE_ROT_DEG
from io_formats import load_gt

RESOLUTION_M = 0.25
YAW_STEP_DEG = 3.0
FINE_YAW_STEP_DEG = 0.5
FINE_YAW_WIN_DEG = 4.5
ICP_CROP_RADIUS_M = 10.0
SENSOR_HEIGHT_M = 1.0
TOP_K = 2
CAMERA_CROP_RADIUS_M = 30.0
RENDER_VOXEL_M = 0.15
DEPTH_WIDTH = 320

# the f79312e local search: score a small window around the candidate so the score measures
# place ambiguity rather than the 0.25 m / 0.5 deg candidate-grid offset
SEARCH_TRANS_COARSE_M = (-0.5, 0.0, 0.5)
SEARCH_TRANS_FINE_M = (-0.25, 0.0, 0.25)
SEARCH_YAW_COARSE_DEG = (-1.0, 0.0, 1.0)
SEARCH_YAW_FINE_DEG = (-0.5, 0.0, 0.5)

TIE_MARGIN = 0.02
MARGIN_BUCKETS = [(0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, float("inf"))]
EDGE_SCORERS = ("edge_sym", "edge_one")
DENSE_SCORERS = ("dense_dt", "depth_nols", "depth_ls")
SCORERS = EDGE_SCORERS + DENSE_SCORERS


# ------------------------------------------------------------- camera scorers ----
def edge_score_at(original_map, x_world, y_world, yaw, T_base_camera, K, w, h, image_edges,
                  symmetric):
    """Mirror of run_camera.py's camera_edge_score (the shipped scorer)."""
    T_map_base = hypothesis_pose_matrix(x_world, y_world, yaw, z=SENSOR_HEIGHT_M)
    dist2 = (original_map[:, 0] - x_world) ** 2 + (original_map[:, 1] - y_world) ** 2
    local_map = original_map[dist2 <= CAMERA_CROP_RADIUS_M ** 2]
    if local_map.shape[0] == 0:
        return 0.0
    u, v, d = project_points(local_map, T_map_base, T_base_camera, K, w, h)
    if len(u) == 0:
        return 0.0
    u, v, d = remove_occluded(u, v, d, w, h)
    return score_edge_agreement(projected_edge_map(u, v, w, h), image_edges,
                                symmetric=symmetric)


def dense_at(original_map, x_world, y_world, yaw, T_base_camera, K, w, h, image_edges):
    """Dense z-buffered map depth -> depth-jump edges -> one-sided distance transform.
    No model: `depth_render.py`'s front-end swap alone."""
    T_map_base = hypothesis_pose_matrix(x_world, y_world, yaw, z=SENSOR_HEIGHT_M)
    dist2 = (original_map[:, 0] - x_world) ** 2 + (original_map[:, 1] - y_world) ** 2
    local = original_map[dist2 <= (CAMERA_CROP_RADIUS_M + 1.0) ** 2]
    if local.shape[0] == 0:
        return 0.0
    depth, valid = render_depth(local, T_map_base, T_base_camera, K, w, h, fill_iters=2)
    return distance_transform_score(depth_edge_map(depth, valid), image_edges)


def depth_at(original_map, x_world, y_world, yaw, T_base_camera, K, w, h, pred_small,
             local_search):
    """Mirror of f79312e's camera_depth_score (monocular depth vs rendered map depth)."""
    dist2 = (original_map[:, 0] - x_world) ** 2 + (original_map[:, 1] - y_world) ** 2
    local = original_map[dist2 <= (CAMERA_CROP_RADIUS_M + 1.0) ** 2]
    if local.shape[0] == 0:
        return 0.0

    def corr(x, y, yw):
        depth, valid = render_depth(
            local, hypothesis_pose_matrix(x, y, yw, z=SENSOR_HEIGHT_M),
            T_base_camera, K, w, h, fill_iters=2)
        return depth_match_score(pred_small, depth, valid)

    best = corr(x_world, y_world, yaw)
    if not local_search:
        return best

    bx, by, byaw = x_world, y_world, yaw
    for dx in SEARCH_TRANS_COARSE_M:
        for dy in SEARCH_TRANS_COARSE_M:
            for dyaw in SEARCH_YAW_COARSE_DEG:
                s = corr(x_world + dx, y_world + dy, yaw + np.radians(dyaw))
                if s > best:
                    best, bx, by, byaw = s, x_world + dx, y_world + dy, yaw + np.radians(dyaw)
    for dx in SEARCH_TRANS_FINE_M:
        for dy in SEARCH_TRANS_FINE_M:
            for dyaw in SEARCH_YAW_FINE_DEG:
                s = corr(bx + dx, by + dy, byaw + np.radians(dyaw))
                if s > best:
                    best = s
    return best


# ------------------------------------------------------------------- driver ----
_CTX = {}


def _maybe_session():
    """The monocular-depth session, or None to run only the two shipped edge arms."""
    if not HAVE_DEPTH:
        return None
    model = os.path.join(HERE, "..", "models", "depth_anything_v2_small_quantized.onnx")
    if not os.path.exists(model):
        print(f"note: {os.path.basename(model)} absent -- running edge arms only")
        return None
    return load_session(model)


def _init_worker(map_path, scenarios, gt_path, limit):
    world = load_xyz_f32(map_path)
    x_min, x_max = float(world[:, 0].min()), float(world[:, 0].max())
    y_min, y_max = float(world[:, 1].min()), float(world[:, 1].max())
    z_min, z_max = float(world[:, 2].min()), float(world[:, 2].max())
    length, width = x_max - x_min, y_max - y_min
    bands, weights = build_slice_bands(z_min, z_max)
    map_orientation = dominant_normal(world, max_points=200_000, seed=0)
    if map_orientation is not None and not (map_orientation.ok and map_orientation.is_manhattan):
        map_orientation = None
    ids = sorted(d for d in os.listdir(scenarios) if os.path.isdir(os.path.join(scenarios, d)))
    if limit:
        ids = ids[:limit]
    _CTX.update(
        original_map=world,
        map_points=world - np.array([x_min, y_min, 0.0], dtype=np.float32),
        x_min=x_min, y_min=y_min, length=length, width=width, bands=bands, weights=weights,
        qhe=min(75.0, min(length, width) / 2.5), scenarios=scenarios,
        map_orientation=map_orientation, gt=load_gt(gt_path), ids=ids,
        session=_maybe_session(),
    )


def _pruned_yaws(scan, map_orientation):
    if map_orientation is None:
        return None
    so = dominant_normal(scan)
    if not so.ok:
        return None
    return yaw_candidates_deg(map_orientation.normal_deg, so.normal_deg)


def _one(sid):
    import open3d as o3d
    t0 = time.time()
    sc_dir = os.path.join(_CTX["scenarios"], sid)
    scan = np.asarray(o3d.io.read_point_cloud(
        os.path.join(sc_dir, "lidar.pcd")).points).astype(np.float32)
    yaws = _pruned_yaws(scan, _CTX["map_orientation"])

    # map-frame scan for the LiDAR search (the BEV banding fix), world-frame map for the camera
    scan_map_frame = scan + np.array([0.0, 0.0, SENSOR_HEIGHT_M], dtype=np.float32)
    topk = match_scan_to_map_topk(
        scan_map_frame, _CTX["map_points"], _CTX["length"], _CTX["width"], _CTX["bands"],
        _CTX["weights"], resolution=RESOLUTION_M, yaw_step_deg=YAW_STEP_DEG,
        query_half_extent_m=_CTX["qhe"], fine_yaw_step_deg=FINE_YAW_STEP_DEG,
        fine_yaw_win_deg=FINE_YAW_WIN_DEG, top_k=TOP_K, yaw_candidates_deg=yaws)
    if len(topk) < 2:
        return {"sid": sid, "usable": False, "reason": "fewer than 2 distinct peaks"}

    # ICP the same way run_camera.py would before it consults the camera
    cands = []
    for x, y, yaw, score in topk[:2]:
        local_map = crop_map_near(_CTX["map_points"], x, y, ICP_CROP_RADIUS_M)
        if local_map.shape[0] > 100:
            x, y, yaw, _fit = refine_pose(scan, local_map, x, y, yaw, init_z=SENSOR_HEIGHT_M)
        cands.append((x, y, yaw, score))

    gt = _CTX["gt"].get(sid)
    if gt is None:
        return {"sid": sid, "usable": False, "reason": "no ground truth"}
    correct = []
    for x, y, yaw, _s in cands:
        T = pose_matrix_from_xy_yaw(x + _CTX["x_min"], y + _CTX["y_min"], yaw, z=SENSOR_HEIGHT_M)
        e_t, e_r = pose_error(gt, T)
        correct.append(bool(is_success(e_t, e_r, S_FINE_TRANS_M, S_FINE_ROT_DEG)))

    s0, s1 = cands[0][3], cands[1][3]
    margin = (s0 - s1) / s0 if s0 else 1.0
    out = {"sid": sid, "usable": True, "margin": float(margin), "correct": correct,
           "n_correct": int(sum(correct)), "secs": time.time() - t0}
    if sum(correct) != 1:
        return out

    # ---- the discriminative case: exactly one of the two bays is right ----
    cam_info_p = os.path.join(sc_dir, "camera_info.json")
    calib_p = os.path.join(sc_dir, "calib.json")
    img_p = os.path.join(sc_dir, "camera.png")
    if not all(os.path.exists(p) for p in (cam_info_p, calib_p, img_p)):
        out["usable"] = False
        out["reason"] = "camera files missing"
        return out

    with open(cam_info_p) as f:
        camera_info = json.load(f)
    with open(calib_p) as f:
        calib = json.load(f)
    image = np.array(Image.open(img_p))
    K0 = K_from_camera_info(camera_info)
    T_base_camera = T_base_camera_from_calib(calib)
    w_img, h_img = camera_info["width"], camera_info["height"]
    image_edges = image_edge_map(image)

    run_depth = HAVE_DEPTH and _CTX["session"] is not None
    K = dw = dh = pred_small = edges_small = None
    if run_depth:
        # downsample intrinsics for the dense depth arms, exactly as f79312e does
        dw = DEPTH_WIDTH
        dh = int(round(h_img * dw / w_img))
        s = w_img / dw
        K = K0.copy()
        K[0, 0] /= s
        K[1, 1] /= s
        K[0, 2] /= s
        K[1, 2] /= s
        pred_small = np.asarray(Image.fromarray(
            predict_depth(_CTX["session"], image)).resize((dw, dh), Image.BILINEAR))
        # the dense arms render and score at (dw, dh), so their image edges must be at that
        # resolution too -- distance_transform_score indexes one map with the other's pixels
        edges_small = image_edge_map(np.asarray(
            Image.fromarray(image).resize((dw, dh), Image.BILINEAR)))

    world_xy = [(c[0] + _CTX["x_min"], c[1] + _CTX["y_min"], c[2]) for c in cands]
    out["scores"] = {}
    for name in (SCORERS if run_depth else EDGE_SCORERS):
        vals = []
        for (wx, wy, wyaw) in world_xy:
            if name == "edge_sym":
                vals.append(edge_score_at(_CTX["original_map"], wx, wy, wyaw, T_base_camera,
                                          K0, w_img, h_img, image_edges, True))
            elif name == "edge_one":
                vals.append(edge_score_at(_CTX["original_map"], wx, wy, wyaw, T_base_camera,
                                          K0, w_img, h_img, image_edges, False))
            elif name == "dense_dt":
                vals.append(dense_at(_CTX["original_map"], wx, wy, wyaw, T_base_camera,
                                     K, dw, dh, edges_small))
            elif name == "depth_nols":
                vals.append(depth_at(_CTX["original_map"], wx, wy, wyaw, T_base_camera,
                                     K, dw, dh, pred_small, False))
            else:
                vals.append(depth_at(_CTX["original_map"], wx, wy, wyaw, T_base_camera,
                                     K, dw, dh, pred_small, True))
        out["scores"][name] = [float(v) for v in vals]
    out["secs"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default=None, help="write per-scenario JSON here")
    args = ap.parse_args()

    init_args = (args.map, args.scenarios, args.gt, args.limit)
    ids = _scenario_ids(args)
    t0 = time.time()
    if args.workers == 1:
        _init_worker(*init_args)
        rows = [_one(s) for s in ids]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(args.workers or (os.cpu_count() or 1), initializer=_init_worker,
                      initargs=init_args) as pool:
            rows = pool.map(_one, ids)
    wall = time.time() - t0

    usable = [r for r in rows if r.get("usable")]
    disc = [r for r in usable if r["n_correct"] == 1]
    print(f"\nscenarios: {len(rows)}   usable: {len(usable)}   "
          f"exactly-one-correct pairs: {len(disc)}   wall {wall:.1f}s")

    if not disc:
        print("no discriminative pairs -- nothing to measure")
        return

    print(f"\ncorrect-bay split: both-correct {sum(1 for r in usable if r['n_correct'] == 2)}  "
          f"both-wrong {sum(1 for r in usable if r['n_correct'] == 0)}  "
          f"exactly-one {len(disc)}")

    hdr = f"{'scorer':<11} {'overall':>9} " + " ".join(
        f"{lo:.2f}-{hi:.2f}" if hi != float('inf') else f">={lo:.2f}   "
        for lo, hi in MARGIN_BUCKETS)
    print("\naccuracy on exactly-one-correct pairs (pick the higher-scoring bay):\n")
    print(hdr)
    for name in [s for s in SCORERS if s in disc[0]["scores"]]:
        picks = [1 if r["scores"][name][1] > r["scores"][name][0] else 0 for r in disc]
        hits = [p == r["correct"].index(True) for p, r in zip(picks, disc)]
        overall = 100.0 * sum(hits) / len(hits)
        cells = []
        for lo, hi in MARGIN_BUCKETS:
            sel = [(h, r) for h, r in zip(hits, disc) if lo <= r["margin"] < hi]
            cells.append(f"{100.0 * sum(h for h, _ in sel) / len(sel):>5.1f}%({len(sel)})"
                         if sel else f"{'--':>5}(0)")
        print(f"{name:<11} {overall:>7.1f}%({len(disc)}) " + " ".join(cells))

    near = [r for r in disc if r["margin"] < TIE_MARGIN]
    print(f"\nthe gate regime (LiDAR margin < {TIE_MARGIN}): {len(near)} of {len(disc)} pairs")
    print("a scorer is only usable as a tie-breaker if it beats 50% there with real support")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=2)
        print(f"\nwrote {args.out}")


def _scenario_ids(args):
    """The scenario list, computed identically in the parent and in every spawned worker."""
    ids = sorted(d for d in os.listdir(args.scenarios)
                 if os.path.isdir(os.path.join(args.scenarios, d)))
    return ids[:args.limit] if args.limit else ids


if __name__ == "__main__":
    main()
