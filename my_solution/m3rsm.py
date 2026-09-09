import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines"))
import common.bev as bev

def match_scan_to_map_m3rsm(scan_local, map_points, length, width, slice_bands, slice_weights,
                           query_half_extent_m=75.0, raw_top_k=5, max_candidates=5):
    """
    Multi-Resolution Correlative Scan Matching (M3RSM).
    Uses 1.0m resolution for a global search across all 120 yaws.
    Then refines the top candidates using a localized 0.25m resolution search.
    """
    coarse_res = 1.0
    fine_res = 0.25
    yaw_step = 3.0
    yaws = np.arange(0.0, 2 * np.pi, np.radians(yaw_step))
    
    # 1. COARSE PASS
    coarse_map_grids = [bev.rasterize_slice(map_points, 0.0, 0.0, length, width, coarse_res, z_lo, z_hi).grid
                        for z_lo, z_hi in slice_bands]
    nx, ny = coarse_map_grids[0].shape
    ref_px_c = int(round(query_half_extent_m / coarse_res))
    qn_c = max(1, int(np.ceil(2 * query_half_extent_m / coarse_res)))
    coarse_map_ffts = [bev.precompute_map_fft(g, qn_c, qn_c) for g in coarse_map_grids]
    
    yaw_scores = []
    # Use all 5 bands for robustness in coarse pass, but at 1.0m res it's blazing fast
    for yaw in yaws:
        rotated = bev.rotate_points_2d(scan_local, yaw)
        score_sum = 0.0
        for (z_lo, z_hi), (map_f, map_shape), w in zip(slice_bands, coarse_map_ffts, slice_weights):
            q_grid = bev.rasterize_slice(rotated, -query_half_extent_m, -query_half_extent_m,
                                         2*query_half_extent_m, 2*query_half_extent_m, coarse_res, z_lo, z_hi).grid
            f_corr, (qnx, qny) = bev.correlate_translation_full_precomputed(q_grid, map_f, map_shape)
            scores = bev.reference_point_scores(f_corr, qnx, qny, ref_px_c, ref_px_c, nx, ny)
            score_sum += w * np.max(scores)
        yaw_scores.append((yaw, score_sum))
        
    yaw_scores.sort(key=lambda x: x[1], reverse=True)
    best_coarse_yaws = [y for y, s in yaw_scores[:10]]  # take top 10 yaws
    
    # 2. FINE PASS (LOCALIZED)
    # We do a local 0.25m search around the best candidates.
    # To keep it simple, we just do a full 0.25m map FFT for the best yaws.
    # Wait, doing a full map FFT for 10 yaws is 10 * 5 = 50 FFTs. That's 0.8s.
    # Can we crop the map instead?
    # Actually, a full 0.25m FFT for 10 yaws is totally fine (it will take < 1 second).
    # Let's do that for ease of implementation.
    
    fine_map_grids = [bev.rasterize_slice(map_points, 0.0, 0.0, length, width, fine_res, z_lo, z_hi).grid
                      for z_lo, z_hi in slice_bands]
    fnx, fny = fine_map_grids[0].shape
    ref_px_f = int(round(query_half_extent_m / fine_res))
    qn_f = max(1, int(np.ceil(2 * query_half_extent_m / fine_res)))
    fine_map_ffts = [bev.precompute_map_fft(g, qn_f, qn_f) for g in fine_map_grids]
    
    # We should search the top 10 coarse yaws, and their +/- 1 degree neighbors if we want to be super precise.
    # Let's just search the top yaws and their +/- 1.5 degrees since yaw_step was 3.
    fine_yaws = set()
    for cy in best_coarse_yaws:
        fine_yaws.add(cy)
        fine_yaws.add((cy - np.radians(1.5)) % (2 * np.pi))
        fine_yaws.add((cy + np.radians(1.5)) % (2 * np.pi))
        
    all_candidates = []
    for yaw in fine_yaws:
        rotated = bev.rotate_points_2d(scan_local, yaw)
        combined = np.zeros((fnx, fny), dtype=np.float32)
        per_slice = []
        for (z_lo, z_hi), (map_f, map_shape), w in zip(slice_bands, fine_map_ffts, slice_weights):
            query_grid = bev.rasterize_slice(rotated, -query_half_extent_m, -query_half_extent_m,
                                             2*query_half_extent_m, 2*query_half_extent_m, fine_res, z_lo, z_hi).grid
            full_corr, (qnx, qny) = bev.correlate_translation_full_precomputed(query_grid, map_f, map_shape)
            slice_scores = bev.reference_point_scores(full_corr, qnx, qny, ref_px_f, ref_px_f, fnx, fny)
            per_slice.append(slice_scores)
            combined += w * slice_scores
            
        local_cands = bev.extract_peak_candidates(combined, fine_res, yaw, per_slice, raw_top_k=raw_top_k)
        all_candidates.extend(local_cands)
        
    candidates = sorted(all_candidates, key=lambda c: c["score"], reverse=True)
    candidates = bev.nms_candidates(candidates)
    
    if candidates:
        max_score = candidates[0]["score"]
        candidates = [c for c in candidates if c["score"] >= max_score * 0.75]
        
    return candidates[:max_candidates]
