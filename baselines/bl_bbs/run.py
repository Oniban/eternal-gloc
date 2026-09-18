#!/usr/bin/env python3
"""B1 baseline: multi-slice 2D correlative matching (an exhaustive FFT-accelerated SE(2) search
standing in for branch-and-bound) plus point-to-plane ICP refinement.

Usage: run.py --scenarios <dir_root> --map <prior_map.pcd> --out <submission.txt>
"""

import argparse
import multiprocessing
import os
import sys
import time

import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from common.bev import build_slice_bands, match_scan_to_map
from common.ambiguity import (best_ceiling_candidate, build_ceiling_index, ceiling_alignment,
                              scan_ceiling_points, choose_ambiguity_action, rack_pitch_neighbours,
                              CEILING_TAU_M, OVERRIDE_DIST_M, CEILING_OVERRIDE_MARGIN,
                              HEDGE_TIE_MARGIN, HEDGE_WEIGHT, RACK_PITCH_M)
from common.icp import (adaptive_refine_pose, crop_map_near, refine_pose, ICP_CROP_LADDER_M,
                        ICP_CROP_COND_TAU)
from common.pcd import load_xyz_f32, sanitize_xyz, unusable_reason
from common.resources import cap_workers
from common.orientation import dominant_normal, yaw_candidates_deg
from common.submission_writer import SubmissionWriter, write_submission_meta, pose_matrix_from_xy_yaw

RESOLUTION_M = 0.25
YAW_STEP_DEG = 3.0
# The 3-deg coarse grid never samples the true yaw more precisely than +-1.5 deg. At that
# mis-rotation a near-identical bay can beat the true one (scenario 000014), so after the
# coarse argmax we re-correlate on a fine yaw grid in a window around it (translation free
# to move) and keep whichever of the two passes scores higher. 0.0 disables the fine pass.
FINE_YAW_STEP_DEG = 0.5
FINE_YAW_WIN_DEG = 4.5
# The winning placement is a lattice point, so it can be up to half a 0.25 m cell from the true
# pose. Re-score the top two distinct peaks of the winning yaw at 0.1 m within +-0.2 m and keep
# the sharper one before ICP. This is a translation-only counterpart to the fine-yaw pass; the
# extra cost is a few rasterizations and dot products, no second FFT. None disables it.
REFINE_STEP_M = 0.1
REFINE_RADIUS_M = 0.2
REFINE_TOP_K = 2
# 3D ceiling re-rank: the binary BEV unions all heights, so adjacent rack rows and 90/180-deg
# flips score almost identically. The ceiling (trusses/lamps/HVAC) is the least repetitive
# structure in the map, so re-ranking distinct candidate poses by how tightly the scan's ceiling
# points land on the map's separates them. The decision is *relative*: a candidate replaces the
# incumbent only if it beats it by CEILING_OVERRIDE_MARGIN on the same sub-cell lattice, so
# there is no absolute alignment floor that a confidently aligned alias can hide behind. The
# deterministic candidate set -- refined sibling peaks plus the rack-pitch neighbours -- is
# scored on every scenario, so a ~5 m alias can no longer hide behind a high absolute alignment.
# The top-K BEV pass is the expensive part (it rebuilds the map FFTs), so it stays behind a gate.
# That gate is deliberately high: 0.95 sits *above* the alias distribution, so it only skips the
# pass on an incumbent that is already almost certainly the true pose, instead of sitting at 0.90
# where a confidently aligned alias could suppress the re-rank entirely.
CEILING_INCUMBENT_GATE = 0.95
# A near-tied rack-pitch rival is submitted as a second weighted hypothesis instead of being
# silently dropped.
# 5 m was too small a context window for ICP to constrain the fit. Point-to-plane ICP is only
# pinned where surface normals span several orientations, and a 5 m disc around a warehouse
# pose is mostly one flat floor, so the solution slides (scenario 000036 lands 0.175 m / 2.4 deg
# off). A dev sweep over 5/7.5/10/15/20/25/30/40 m is monotone in score (99.510 -> 99.857) but
# ICP cost grows ~r^2 (124 -> 2926 ms/scenario); 10 m is the knee: +0.297 score for +2.7% runtime.
ICP_CROP_RADIUS_M = 10.0
SENSOR_HEIGHT_M = 1.0  # fixed rig height (see docs/SENSORS.md); ICP needs
                       # this as initial Z to find correspondences

# In a Manhattan building the map's walls fall into two orthogonal families, so the scan's yaw
# relative to the map is pinned to within a multiple of 90 deg by matching one dominant wall
# normal (see common/orientation.py). That replaces the 120-hypothesis coarse yaw grid with 4
# candidates and drops the coarse correlation count from 600 to 20. This is a COMPUTE change,
# not an accuracy one: selection is already perfect (SR@fine 40/40) and the fine pass above
# already fixed the only miss (000014), so there is no accuracy headroom left to win.
#
# Every estimate is gated; a gate failure falls back to the full 120-yaw sweep, which is the
# shipped behaviour, so the worst case costs only the estimate itself.
ORIENT_PRUNE = True
# The map estimate is taken once, from a seeded subsample: the projection sweep costs one
# histogram per angle, so 8.8 M points would spend seconds there for a normal the dev split
# cannot distinguish from the 200 k-point one. Both values are recorded in meta.json so a
# graded run's orientation input is not an unexplainable artifact of one random seed.
ORIENT_MAP_SUBSAMPLE_CAP = 200_000
ORIENT_MAP_SUBSAMPLE_SEED = 0


def _pruned_yaws(scan: np.ndarray, map_orientation):
    """This scan's four 90-deg-spaced yaw hypotheses, or None to run the full coarse sweep.

    None whenever the estimate cannot be trusted: no map orientation (the map failed its own
    gate), or a scan whose normal does not clear the gate. A bad pair of normals puts all four
    candidates in the wrong place, which is strictly worse than paying for the sweep -- and the
    sweep is exactly the shipped behaviour -- so failing closed here bounds the downside at the
    cost of the estimate itself."""
    if map_orientation is None:
        return None
    scan_orientation = dominant_normal(scan)
    if not scan_orientation.ok:
        return None
    return yaw_candidates_deg(map_orientation.normal_deg, scan_orientation.normal_deg)


def run_scenario(scenario_dir: str, map_points: np.ndarray, length: float, width: float,
                  slice_bands, slice_weights, query_half_extent_m: float,
                  map_orientation=None, refine_step_m: float = REFINE_STEP_M,
                  return_pruned: bool = False,
                  adaptive_crop: bool = True, conditioning_tau: float = ICP_CROP_COND_TAU,
                  ceiling_tree=None, ceil_lo: float = None, ambiguity: bool = True,
                  icp_info: dict = None):
    lidar_path = os.path.join(scenario_dir, "lidar.pcd")
    scan = sanitize_xyz(np.asarray(o3d.io.read_point_cloud(lidar_path).points))
    if scan.shape[0] == 0:
        raise ValueError(f"{lidar_path} has no finite points")

    yaw_candidates = _pruned_yaws(scan, map_orientation)

    # The slice bands are built from the MAP's z-extent (map frame), but lidar returns are in the
    # sensor's own frame (sensor at z=0, floor at ~-1 m). Feed the BEV match a map-frame copy so
    # each return lands in its true height band; ICP below keeps the raw scan and its
    # SENSOR_HEIGHT_M init, and the yaw estimate above is z-invariant.
    scan_map_frame = scan + np.array([0.0, 0.0, SENSOR_HEIGHT_M], dtype=np.float32)

    x, y, yaw, score, per_slice, sibling_peaks = match_scan_to_map(
        scan_map_frame, map_points, length, width, slice_bands, slice_weights,
        resolution=RESOLUTION_M, yaw_step_deg=YAW_STEP_DEG, query_half_extent_m=query_half_extent_m,
        fine_yaw_step_deg=FINE_YAW_STEP_DEG, fine_yaw_win_deg=FINE_YAW_WIN_DEG,
        yaw_candidates_deg=yaw_candidates,
        refine_step_m=refine_step_m, refine_radius_m=REFINE_RADIUS_M, refine_top_k=REFINE_TOP_K,
        return_peaks=True,
    )

    # 3D ceiling re-rank. The incumbent is already sub-cell/fine-yaw refined, so every rival is
    # put through the same refinement before the comparison: the refined sibling peaks come out
    # of the winner's own pass, the rack-pitch neighbours are exact shifts of the refined
    # incumbent, and the top-K BEV peaks are refined inside best_ceiling_candidate. The decision
    # is relative (see choose_ambiguity_action): an absolute gate would hide a confidently
    # aligned alias, while the margin alone protects a good incumbent once both sides are
    # measured on the same lattice. The candidate search bands the scan, so it gets the map-frame
    # copy; the alignment signal lifts raw scan z itself.
    info = {} if icp_info is None else icp_info
    info["ambiguity_override"] = False
    info["incumbent_ceiling_align"] = None
    # Decision trace. A graded run is a text file, so when the re-rank misbehaves on unseen data
    # the only way to see why is to have recorded the numbers that decided it.
    info["incumbent_pose"] = (float(x), float(y), float(yaw))
    info["candidate_ceiling_align"] = None
    info["candidate_pose"] = None
    info["ceiling_decision"] = "disabled"
    info["sibling_aligns"] = None
    info["hedge_pose"] = None
    info["hedge_refined_pose"] = None
    info["hedge_weight"] = None
    if ambiguity and ceiling_tree is not None and ceil_lo is not None:
        scan_ceil = scan_ceiling_points(scan, ceil_lo)
        incumbent_align = ceiling_alignment(scan_ceil, ceiling_tree, x, y, yaw, CEILING_TAU_M)
        info["incumbent_ceiling_align"] = incumbent_align

        # Every entry is (x, y, yaw, ceiling_alignment, kind), measured on the incumbent's lattice.
        candidates = []
        # Refined sibling peaks (same yaw, same sub-cell lattice as the winner).
        sibling_aligns = []
        for px, py, pyaw, _s in sibling_peaks:
            if np.hypot(px - x, py - y) > OVERRIDE_DIST_M:
                palign = ceiling_alignment(scan_ceil, ceiling_tree, px, py, pyaw, CEILING_TAU_M)
                sibling_aligns.append(palign)
                candidates.append((float(px), float(py), float(pyaw), palign, "sibling"))
        info["sibling_aligns"] = sibling_aligns
        # Deterministic rack-pitch neighbours: the one-aisle aliases the top-K peaks cannot be
        # trusted to surface (a spurious far peak can out-align the true bay).
        for nx, ny, nyaw in rack_pitch_neighbours(x, y, yaw):
            nalign = ceiling_alignment(scan_ceil, ceiling_tree, nx, ny, nyaw, CEILING_TAU_M)
            candidates.append((float(nx), float(ny), float(nyaw), nalign, "rack_pitch"))
        # Refined top-K BEV peaks: the refined candidates make the margin meaningful. This is
        # the expensive pass (it rebuilds the map FFTs), so it is skipped when the incumbent is
        # already aligned above the gate -- see CEILING_INCUMBENT_GATE. The deterministic
        # candidates above still ran, so an alias the gate would have shielded is still caught.
        if incumbent_align < CEILING_INCUMBENT_GATE:
            for cx, cy, cyaw, calign in best_ceiling_candidate(
                    scan_map_frame, map_points, length, width, slice_bands, slice_weights,
                    query_half_extent_m, scan_ceil, ceiling_tree, tau=CEILING_TAU_M,
                    yaw_candidates_deg=yaw_candidates,
                    fine_yaw_step_deg=FINE_YAW_STEP_DEG, fine_yaw_win_deg=FINE_YAW_WIN_DEG,
                    refine_step_m=refine_step_m if refine_step_m else 0.0,
                    refine_radius_m=REFINE_RADIUS_M):
                if np.hypot(cx - x, cy - y) > OVERRIDE_DIST_M:
                    candidates.append((float(cx), float(cy), float(cyaw), calign, "topk"))

        action, chosen = choose_ambiguity_action(incumbent_align, candidates)
        if chosen is not None:
            info["candidate_ceiling_align"] = float(chosen[3])
            info["candidate_pose"] = (float(chosen[0]), float(chosen[1]), float(chosen[2]))
        if action == "override":
            x, y, yaw = float(chosen[0]), float(chosen[1]), float(chosen[2])
            info["ambiguity_override"] = True
            info["ceiling_decision"] = f"override_{chosen[4]}"
        elif action == "hedge":
            info["hedge_pose"] = (float(chosen[0]), float(chosen[1]), float(chosen[2]))
            info["hedge_weight"] = HEDGE_WEIGHT
            info["ceiling_decision"] = f"hedge_{chosen[4]}"
        else:
            info["ceiling_decision"] = "keep"

    # The adaptive path grows the crop until its normals constrain horizontal translation; the
    # fixed path is the shipped 10 m crop, kept for A/B and as the fallback.
    if adaptive_crop:
        x, y, yaw, fitness, radius, cond = adaptive_refine_pose(
            scan, map_points, x, y, yaw, init_z=SENSOR_HEIGHT_M,
            crop_ladder=ICP_CROP_LADDER_M, conditioning_tau=conditioning_tau)
    else:
        local_map = crop_map_near(map_points, x, y, ICP_CROP_RADIUS_M)
        radius, cond = None, None
        if local_map.shape[0] > 100:
            x, y, yaw, fitness = refine_pose(scan, local_map, x, y, yaw, init_z=SENSOR_HEIGHT_M)
            radius = ICP_CROP_RADIUS_M
        else:
            fitness = 0.0
    info["icp_crop_radius_m"] = radius
    info["icp_conditioning"] = cond

    # The hedge gets the same ICP refinement as the incumbent, or the second hypothesis would be
    # left on the BEV lattice and could miss SR@fine even when it is the true bay.
    if info["hedge_pose"] is not None:
        hx, hy, hyaw = info["hedge_pose"]
        if adaptive_crop:
            hx, hy, hyaw, _hfit, _hr, _hc = adaptive_refine_pose(
                scan, map_points, hx, hy, hyaw, init_z=SENSOR_HEIGHT_M,
                crop_ladder=ICP_CROP_LADDER_M, conditioning_tau=conditioning_tau)
        else:
            hedge_map = crop_map_near(map_points, hx, hy, ICP_CROP_RADIUS_M)
            if hedge_map.shape[0] > 100:
                hx, hy, hyaw, _hfit = refine_pose(scan, hedge_map, hx, hy, hyaw,
                                                  init_z=SENSOR_HEIGHT_M)
        info["hedge_refined_pose"] = (float(hx), float(hy), float(hyaw))

    if return_pruned:
        return x, y, yaw, score, fitness, per_slice, yaw_candidates is not None
    return x, y, yaw, score, fitness, per_slice


# Scenarios are independent and numpy's FFT is single-threaded, so a
# sequential run leaves every core but one idle.
#
# Workers start via "spawn" and load the map themselves rather than
# inheriting it through fork. Inheriting is tempting, copy-on-write would
# share the 9 M-point map for free, but the parent has already used Open3D
# by then, and forking a process with live thread pools gives the child locks
# whose owning threads do not exist in it. Confirmed here: every fork worker
# completed its scenario, then hung forever at pool teardown. Re-reading the
# map costs a few seconds per worker and cannot deadlock. Same shape as
# generate_dataset._init_worker in the datagen package.
_CTX = {}


def _init_worker(map_path, x_min, y_min, length, width, slice_bands, slice_weights,
                  query_half_extent_m, scenarios, map_orientation, refine_step_m, adaptive_crop,
                  conditioning_tau, ambiguity):
    map_points = load_xyz_f32(map_path)
    shifted = map_points - np.array([x_min, y_min, 0.0], dtype=np.float32)
    ceil_lo = float(slice_bands[-1][0])
    ceiling_tree = build_ceiling_index(shifted, ceil_lo) if ambiguity else None
    _CTX.update(scenarios=scenarios,
                map_points=shifted,
                length=length, width=width, slice_bands=slice_bands,
                slice_weights=slice_weights, query_half_extent_m=query_half_extent_m,
                map_orientation=map_orientation, refine_step_m=refine_step_m,
                adaptive_crop=adaptive_crop, conditioning_tau=conditioning_tau,
                ceiling_tree=ceiling_tree, ceil_lo=ceil_lo, ambiguity=ambiguity)


def _run_one(scenario_id: str):
    t0 = time.time()
    icp_info = {}
    try:
        result = run_scenario(
            os.path.join(_CTX["scenarios"], scenario_id), _CTX["map_points"],
            _CTX["length"], _CTX["width"], _CTX["slice_bands"], _CTX["slice_weights"],
            _CTX["query_half_extent_m"], _CTX["map_orientation"],
            refine_step_m=_CTX["refine_step_m"], return_pruned=True,
            adaptive_crop=_CTX["adaptive_crop"], conditioning_tau=_CTX["conditioning_tau"],
            ceiling_tree=_CTX["ceiling_tree"], ceil_lo=_CTX["ceil_lo"], ambiguity=_CTX["ambiguity"],
            icp_info=icp_info)
    except Exception as exc:
        # A single unreadable or empty scan must not abort the whole batch: emit no hypothesis
        # for it (the scorer charges maximal loss) and let the other scenarios complete.
        print(f"{scenario_id}: skipped ({type(exc).__name__}: {exc})")
        return (scenario_id, None, None, None, float("-inf"), 0.0, None, False,
                time.time() - t0, {"failed": True})
    return (scenario_id, *result, time.time() - t0, icp_info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=0,
                         help="parallel scenario workers (0 = all cores, capped by available "
                              "memory; 1 = sequential)")
    parser.add_argument("--no-orient-prune", action="store_true",
                         help="disable orientation-pruned yaw search and run the full "
                              "120-hypothesis coarse sweep (the pre-pruning behaviour)")
    parser.add_argument("--no-refine", action="store_true",
                         help="disable the sub-cell (0.1 m) translation refinement of the top-2 "
                              "BEV peaks (the pre-refinement behaviour: 0.25 m lattice answer)")
    parser.add_argument("--no-adaptive-crop", action="store_true",
                         help="disable observability-adaptive ICP cropping and use the fixed "
                              "--icp-crop-radius crop (the pre-adaptive behaviour)")
    parser.add_argument("--icp-cond-tau", type=float, default=ICP_CROP_COND_TAU,
                         help="horizontal-translation conditioning a crop must reach before it "
                              "is used for ICP; lower grows the crop less eagerly")
    parser.add_argument("--no-ambiguity", action="store_true",
                         help="disable ceiling-alignment candidate re-ranking (the pre-ambiguity "
                              "behaviour: bare BEV argmax)")
    args = parser.parse_args()
    refine_step_m = None if args.no_refine else REFINE_STEP_M
    adaptive_crop = not args.no_adaptive_crop
    ambiguity = not args.no_ambiguity

    map_points = load_xyz_f32(args.map)
    scenario_ids = sorted(d for d in os.listdir(args.scenarios)
                           if os.path.isdir(os.path.join(args.scenarios, d)))
    problem = unusable_reason(map_points)
    if problem is not None:
        # The map is the substituted input. If it carries no usable geometry, emit an empty
        # submission rather than dying on a reduction, so the harness still gets a file.
        print(f"map {args.map} is unusable: {problem}; writing an empty submission "
              f"for {len(scenario_ids)} scenario(s)")
        SubmissionWriter(args.out).write()
        return
    x_min, x_max = float(map_points[:, 0].min()), float(map_points[:, 0].max())
    y_min, y_max = float(map_points[:, 1].min()), float(map_points[:, 1].max())
    z_min, z_max = float(map_points[:, 2].min()), float(map_points[:, 2].max())
    length, width = x_max - x_min, y_max - y_min
    # match_scan_to_map assumes map origin (0, 0); shift points so the map's min corner sits there
    map_points = map_points - np.array([x_min, y_min, 0.0], dtype=np.float32)

    slice_bands, slice_weights = build_slice_bands(z_min, z_max)
    # cap the 70 m lidar range so small maps still leave room for the correlation search (see match_scan_to_map)
    query_half_extent_m = min(75.0, min(length, width) / 2.5)

    # Estimated ONCE here, never per scenario: a projection sweep over the full 8.8 M-point map
    # costs seconds, and paying that inside the scenario loop would swamp what the pruning saves
    # (subsampled to 200 k it is 0.23 s, once). The estimate is also translation-robust, so the
    # origin shift just applied above is irrelevant to it.
    map_orientation = dominant_normal(
        map_points, max_points=ORIENT_MAP_SUBSAMPLE_CAP,
        seed=ORIENT_MAP_SUBSAMPLE_SEED) if (ORIENT_PRUNE and not args.no_orient_prune) else None
    if map_orientation is not None:
        if map_orientation.ok and map_orientation.is_manhattan:
            print(f"map wall normal {map_orientation.normal_deg:.1f} deg (contrast "
                  f"{map_orientation.contrast:.1f}x, orthogonal {map_orientation.orthogonal_contrast:.1f}x)")
        else:
            print(f"orientation pruning off: map normal contrast {map_orientation.contrast:.1f}x "
                  f"with orthogonal family {map_orientation.orthogonal_contrast:.1f}x "
                  f"does not clear the gate (mod-90 needs a Manhattan map)")
            map_orientation = None

    writer = SubmissionWriter(args.out)

    # Each worker reloads the whole map and builds its own grids, FFTs and KD-tree, so the
    # pool's footprint scales with the worker count; cap it by the host's memory ceiling.
    per_worker_bytes = map_points.nbytes + 400 * 1024 ** 2
    workers = cap_workers(args.workers, len(scenario_ids), per_worker_bytes)
    if args.workers > 0 and workers < args.workers:
        print(f"capping workers to {workers} (requested {args.workers}) to bound memory")
    init_args = (args.map, x_min, y_min, length, width, slice_bands, slice_weights,
                 query_half_extent_m, args.scenarios, map_orientation, refine_step_m,
                 adaptive_crop, args.icp_cond_tau, ambiguity)

    t_start = time.time()
    if workers == 1:
        _init_worker(*init_args)
        results = [_run_one(sid) for sid in scenario_ids]
    else:
        # map() keeps results in scenario order, so the submission is
        # identical to the sequential one regardless of worker count
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, initargs=init_args) as pool:
            results = pool.map(_run_one, scenario_ids)

    cpu_sec_total = sum(r[-2] for r in results)
    n_pruned = sum(1 for r in results if r[-3])
    n_failed = sum(1 for r in results if r[1] is None)
    radii = [r[-1].get("icp_crop_radius_m") for r in results
             if r[-1].get("icp_crop_radius_m") is not None]
    n_expanded = sum(1 for r in radii if r > ICP_CROP_LADDER_M[0])
    n_override = sum(1 for r in results if r[-1].get("ambiguity_override"))
    n_hedge = sum(1 for r in results if r[-1].get("hedge_refined_pose") is not None)
    for scenario_id, x, y, yaw, score, fitness, per_slice, pruned, elapsed, icp_info in results:
        if x is None:
            continue
        # answers are in the ORIGINAL map frame (undo the shift above)
        T = pose_matrix_from_xy_yaw(x + x_min, y + y_min, yaw, z=SENSOR_HEIGHT_M)
        hedge = icp_info.get("hedge_refined_pose")
        if hedge is not None:
            # near-tied rack-pitch alias: submit both, incumbent kept as the primary (k=0)
            w = float(icp_info.get("hedge_weight") or HEDGE_WEIGHT)
            writer.add(scenario_id, T, weight=1.0 - w, k=0)
            Th = pose_matrix_from_xy_yaw(hedge[0] + x_min, hedge[1] + y_min, hedge[2],
                                         z=SENSOR_HEIGHT_M)
            writer.add(scenario_id, Th, weight=w, k=1)
        else:
            writer.add(scenario_id, T, weight=1.0, k=0)
        r_used = icp_info.get("icp_crop_radius_m")
        r_str = "adaptive" if adaptive_crop else "fixed"
        print(f"{scenario_id}: pose=({x + x_min:.2f}, {y + y_min:.2f}, yaw={np.degrees(yaw):.1f}deg) "
              f"score={score:.1f} icp_fitness={fitness:.2f} crop={r_used}m [{r_str}] "
              f"{'reranked ' if icp_info.get('ambiguity_override') else ''}"
              f"{'hedged ' if hedge is not None else ''}"
              f"slices={[f'{s:.1f}' for s in per_slice]} "
              f"{'pruned' if pruned else 'full-sweep'} ({elapsed:.1f}s)")

    writer.write()
    write_submission_meta(
        args.out + ".meta.json", method_name="bl_bbs", runtime_sec_total=time.time() - t_start,
        params={"resolution_m": RESOLUTION_M, "yaw_step_deg": YAW_STEP_DEG,
                "fine_yaw_step_deg": FINE_YAW_STEP_DEG, "fine_yaw_win_deg": FINE_YAW_WIN_DEG,
                "refine_step_m": refine_step_m, "refine_radius_m": REFINE_RADIUS_M,
                "refine_top_k": REFINE_TOP_K,
                "ceiling_override_margin": CEILING_OVERRIDE_MARGIN,
                "ceiling_incumbent_gate": CEILING_INCUMBENT_GATE,
                "rack_pitch_m": RACK_PITCH_M,
                "hedge_tie_margin": HEDGE_TIE_MARGIN,
                "hedge_weight": HEDGE_WEIGHT,
                "icp_crop_radius_m": ICP_CROP_RADIUS_M,
                "icp_adaptive_crop": adaptive_crop,
                "icp_crop_ladder_m": list(ICP_CROP_LADDER_M),
                "icp_cond_tau": args.icp_cond_tau,
                "icp_crop_radius_used": {"min": min(radii) if radii else None,
                                          "max": max(radii) if radii else None,
                                          "expanded": n_expanded},
                "slice_weights": slice_weights,
                "ambiguity_rerank": ambiguity,
                "ambiguity_overrides": n_override,
                "ambiguity_hedges": n_hedge,
                "orient_prune": map_orientation is not None,
                "orient_pruned_scenarios": n_pruned,
                "orient_map_subsample_cap": ORIENT_MAP_SUBSAMPLE_CAP,
                "orient_map_subsample_seed": ORIENT_MAP_SUBSAMPLE_SEED,
                 "workers": workers, "cpu_sec_total": cpu_sec_total,
                 "scenarios_failed": n_failed},
        n_scenarios=len(scenario_ids),
    )
    print(f"wrote {args.out} ({len(scenario_ids)} scenarios)")


if __name__ == "__main__":
    main()
