import sys
import os
import time
import numpy as np
import open3d as o3d
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "baselines"))
import common.bev as bev
import common.icp as icp
import bl_bbs.run as bbs_run

timings = defaultdict(lambda: {"count": 0, "total_time": 0.0})

def profile_wrapper(func, name):
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        res = func(*args, **kwargs)
        t1 = time.perf_counter()
        timings[name]["count"] += 1
        timings[name]["total_time"] += (t1 - t0)
        return res
    return wrapper

# Phase 1
bev.build_slice_bands = profile_wrapper(bev.build_slice_bands, "build_slice_bands")
bev.rasterize_slice = profile_wrapper(bev.rasterize_slice, "rasterize_slice")

# Phase 2
bev.precompute_map_fft = profile_wrapper(bev.precompute_map_fft, "precompute_map_fft")
bev.correlate_translation_full_precomputed = profile_wrapper(bev.correlate_translation_full_precomputed, "correlate_translation_full_precomputed")

# Phase 3
bev.rotate_points_2d = profile_wrapper(bev.rotate_points_2d, "rotate_points_2d")
bev.reference_point_scores = profile_wrapper(bev.reference_point_scores, "reference_point_scores")
bev.extract_peak_candidates = profile_wrapper(bev.extract_peak_candidates, "extract_peak_candidates")

# Phase 4 (Monkey-patch where they are actually used)
bbs_run.crop_map_near = profile_wrapper(bbs_run.crop_map_near, "crop_map_near")
bbs_run.refine_pose = profile_wrapper(bbs_run.refine_pose, "refine_pose")

# Load map and run single scenario
map_path = "/workspace/map/prior_map.pcd"
scenario_dir = "/workspace/scenarios/dev/A/000000"

print("Loading map...")
map_pcd = o3d.io.read_point_cloud(map_path)
map_points = np.asarray(map_pcd.points)

x_min, x_max = map_points[:, 0].min(), map_points[:, 0].max()
y_min, y_max = map_points[:, 1].min(), map_points[:, 1].max()
z_min, z_max = map_points[:, 2].min(), map_points[:, 2].max()
length, width = x_max - x_min, y_max - y_min
map_points = map_points - np.array([x_min, y_min, 0.0])

print("Building slice bands...")
slice_bands, slice_weights = bev.build_slice_bands(z_min, z_max)
query_half_extent_m = min(75.0, min(length, width) / 2.5)

print("Running scenario...")
t_start = time.perf_counter()
hypotheses = bbs_run.run_scenario(
    scenario_dir, map_points, length, width, slice_bands, slice_weights,
    query_half_extent_m, return_candidates=True
)
t_end = time.perf_counter()

print("\n--- TIMING REPORT ---")
print(f"Total Scenario Time: {t_end - t_start:.4f}s")
print(f"{'Process':<40} | {'Count':<6} | {'Total Time (s)':<15} | {'Avg Time (s)':<15}")
print("-" * 85)

# Ordered by logical phases
ordered_keys = [
    "build_slice_bands", "rasterize_slice", 
    "precompute_map_fft", "correlate_translation_full_precomputed",
    "rotate_points_2d", "reference_point_scores", "extract_peak_candidates",
    "crop_map_near", "refine_pose"
]

for name in ordered_keys:
    stats = timings.get(name, {"count": 0, "total_time": 0.0})
    avg_time = stats["total_time"] / stats["count"] if stats["count"] > 0 else 0.0
    print(f"{name:<40} | {stats['count']:<6} | {stats['total_time']:<15.4f} | {avg_time:<15.4f}")

