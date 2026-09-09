import sys, os, time
import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines"))
import common.bev as bev
from bl_bbs.run import run_scenario

map_path = "/workspace/map/prior_map.pcd"
scenario_dir = "/workspace/scenarios/dev/A/000000"
map_pcd = o3d.io.read_point_cloud(map_path)
map_points = np.asarray(map_pcd.points)

x_min, x_max = map_points[:, 0].min(), map_points[:, 0].max()
y_min, y_max = map_points[:, 1].min(), map_points[:, 1].max()
z_min, z_max = map_points[:, 2].min(), map_points[:, 2].max()
length, width = x_max - x_min, y_max - y_min
map_points = map_points - np.array([x_min, y_min, 0.0])

slice_bands, slice_weights = bev.build_slice_bands(z_min, z_max)
query_half_extent_m = min(75.0, min(length, width) / 2.5)

# Custom match_scan_to_map with pruning
def match_scan_to_map_pruned(scan_local, map_points, length, width, slice_bands, slice_weights,
                             resolution=0.25, yaw_step_deg=3.0, query_half_extent_m=75.0,
                             raw_top_k=30, max_candidates=20):
    map_grids = [bev.rasterize_slice(map_points, 0.0, 0.0, length, width, resolution, z_lo, z_hi).grid
                 for z_lo, z_hi in slice_bands]
    nx, ny = map_grids[0].shape
    ref_px = int(round(query_half_extent_m / resolution))
    
    yaws = np.arange(0.0, 2 * np.pi, np.radians(yaw_step_deg))
    qn = max(1, int(np.ceil(2 * query_half_extent_m / resolution)))
    map_ffts = [bev.precompute_map_fft(g, qn, qn) for g in map_grids]

    # PASS 1: Rack band (band 1) and ceiling band (band 4)
    # We will do band 1 and band 4, find max for each yaw
    yaw_scores = []
    
    t0 = time.time()
    for yaw in yaws:
        rotated = bev.rotate_points_2d(scan_local, yaw)
        
        # Band 1 (Racks)
        z_lo, z_hi = slice_bands[1]
        map_f, map_shape = map_ffts[1]
        q_grid = bev.rasterize_slice(rotated, -query_half_extent_m, -query_half_extent_m,
                                     2*query_half_extent_m, 2*query_half_extent_m, resolution, z_lo, z_hi).grid
        f_corr, (qnx, qny) = bev.correlate_translation_full_precomputed(q_grid, map_f, map_shape)
        score1 = np.max(bev.reference_point_scores(f_corr, qnx, qny, ref_px, ref_px, nx, ny))
        
        # Band 4 (Top ceiling)
        z_lo, z_hi = slice_bands[4]
        map_f, map_shape = map_ffts[4]
        q_grid = bev.rasterize_slice(rotated, -query_half_extent_m, -query_half_extent_m,
                                     2*query_half_extent_m, 2*query_half_extent_m, resolution, z_lo, z_hi).grid
        f_corr, (qnx, qny) = bev.correlate_translation_full_precomputed(q_grid, map_f, map_shape)
        score4 = np.max(bev.reference_point_scores(f_corr, qnx, qny, ref_px, ref_px, nx, ny))
        
        yaw_scores.append((yaw, score1 * slice_weights[1] + score4 * slice_weights[4]))
    
    yaw_scores.sort(key=lambda x: x[1], reverse=True)
    best_yaws = [y for y, s in yaw_scores[:12]] # keep top 10%
    t1 = time.time()
    print(f"Pass 1 took {t1 - t0:.2f}s, best yaws: {[np.degrees(y) for y in best_yaws]}")
    
    # PASS 2: Full 5-band correlation for best yaws
    all_candidates = []
    t2 = time.time()
    for yaw in best_yaws:
        rotated = bev.rotate_points_2d(scan_local, yaw)
        combined = np.zeros((nx, ny), dtype=np.float32)
        per_slice = []
        for (z_lo, z_hi), (map_f, map_shape), w in zip(slice_bands, map_ffts, slice_weights):
            query_grid = bev.rasterize_slice(rotated, -query_half_extent_m, -query_half_extent_m,
                                             2*query_half_extent_m, 2*query_half_extent_m, resolution, z_lo, z_hi).grid
            full_corr, (qnx, qny) = bev.correlate_translation_full_precomputed(query_grid, map_f, map_shape)
            slice_scores = bev.reference_point_scores(full_corr, qnx, qny, ref_px, ref_px, nx, ny)
            per_slice.append(slice_scores)
            combined += w * slice_scores
            
        local_cands = bev.extract_peak_candidates(combined, resolution, yaw, per_slice, raw_top_k=raw_top_k)
        all_candidates.extend(local_cands)
    t3 = time.time()
    print(f"Pass 2 took {t3 - t2:.2f}s")
    
    candidates = sorted(all_candidates, key=lambda c: c["score"], reverse=True)
    candidates = bev.nms_candidates(candidates)
    return candidates[:max_candidates]

scan = np.asarray(o3d.io.read_point_cloud(os.path.join(scenario_dir, "lidar.pcd")).points)
cands = match_scan_to_map_pruned(scan, map_points, length, width, slice_bands, slice_weights)
for i, c in enumerate(cands[:3]):
    print(f"Cand {i}: x={c['x']:.2f}, y={c['y']:.2f}, yaw={np.degrees(c['yaw']):.2f}, score={c['score']:.2f}")

