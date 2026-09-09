import multiprocessing
#!/usr/bin/env python3
import argparse, json, os, sys, time
import numpy as np
import open3d as o3d
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "baselines"))
import common.bev as bev
from common.icp import refine_pose, crop_map_near
from common.submission_writer import SubmissionWriter, pose_matrix_from_xy_yaw, WEIGHT_DECIMALS
from bl_vpr_rerank.projection import (
    project_points, hypothesis_pose_matrix, remove_occluded, K_from_camera_info, T_base_camera_from_calib,
)
from bl_vpr_rerank.edge_score import image_edge_map, projected_edge_map, score_edge_agreement

RESOLUTION_M = 0.25
YAW_STEP_DEG = 3.0
ICP_CROP_RADIUS_M = 5.0
SENSOR_HEIGHT_M = 1.0

_CTX = {}

def _init_worker(map_path, x_min, y_min, length, width, slice_bands, slice_weights,
                  query_half_extent_m, scenarios):
    map_points = np.asarray(o3d.io.read_point_cloud(map_path).points)
    _CTX.update(scenarios=scenarios, map_points=map_points - np.array([x_min, y_min, 0.0]),
                original_map=map_points,
                length=length, width=width, slice_bands=slice_bands,
                slice_weights=slice_weights, query_half_extent_m=query_half_extent_m,
                x_min=x_min, y_min=y_min)

def match_scan_to_map_fast(scan_local, map_points, length, width, slice_bands, slice_weights,
                           resolution=0.25, yaw_step_deg=3.0, query_half_extent_m=75.0,
                           raw_top_k=30, max_candidates=5):
    from m3rsm import match_scan_to_map_m3rsm
    return match_scan_to_map_m3rsm(scan_local, map_points, length, width, slice_bands, slice_weights, query_half_extent_m, raw_top_k, max_candidates)

def score_hypothesis_vision(map_points, T_hyp, T_base_camera, K, width, height, image_edges):
    x, y = T_hyp[0, 3], T_hyp[1, 3]
    yaw = float(np.arctan2(T_hyp[1, 0], T_hyp[0, 0]))
    T_map_base = hypothesis_pose_matrix(x, y, yaw, z=T_hyp[2, 3])

    dist2 = (map_points[:, 0] - x) ** 2 + (map_points[:, 1] - y) ** 2
    local_map = map_points[dist2 <= 30.0 ** 2]
    if local_map.shape[0] == 0: return 0.0

    u, v, z = project_points(local_map, T_map_base, T_base_camera, K, width, height)
    if len(u) == 0: return 0.0
    u, v, z = remove_occluded(u, v, z, width, height)

    proj_edges = projected_edge_map(u, v, width, height)
    return score_edge_agreement(proj_edges, image_edges)

def _run_one(scenario_id):
    import time
    t_start = time.time()
    scenario_dir = os.path.join(_CTX["scenarios"], scenario_id)
    scan = np.asarray(o3d.io.read_point_cloud(os.path.join(scenario_dir, "lidar.pcd")).points)
    
    t0 = time.time()
    candidates = match_scan_to_map_fast(
        scan, _CTX["map_points"], _CTX["length"], _CTX["width"], 
        _CTX["slice_bands"], _CTX["slice_weights"], query_half_extent_m=_CTX["query_half_extent_m"]
    )
    
    t1 = time.time()
    print(f"[{scenario_id}] LiDAR M3RSM Search Time: {t1-t0:.3f}s")
    refined = []
    x_min, y_min = _CTX["x_min"], _CTX["y_min"]
    for cand in candidates:
        x, y, yaw = cand["x"], cand["y"], cand["yaw"]
        local_map = crop_map_near(_CTX["map_points"], x, y, ICP_CROP_RADIUS_M)
        if local_map.shape[0] > 100:
            x, y, yaw, fitness = refine_pose(scan, local_map, x, y, yaw, init_z=SENSOR_HEIGHT_M)
        else:
            fitness = 0.0
        
        T = pose_matrix_from_xy_yaw(x + x_min, y + y_min, yaw, z=SENSOR_HEIGHT_M)
        refined.append({"T": T, "lidar_score": cand["score"], "fitness": fitness})
        
    t2 = time.time()
    print(f"[{scenario_id}] Point-to-Plane ICP Time: {t2-t1:.3f}s")
    # VPR
    with open(os.path.join(scenario_dir, "camera_info.json")) as f:
        camera_info = json.load(f)
    with open(os.path.join(scenario_dir, "calib.json")) as f:
        calib = json.load(f)
    image = np.array(Image.open(os.path.join(scenario_dir, "camera.png")))

    K = K_from_camera_info(camera_info)
    T_base_camera = T_base_camera_from_calib(calib)
    width_img, height_img = camera_info["width"], camera_info["height"]
    from cnn_edge import CNNEdgeDetector
    cnn_detector = CNNEdgeDetector("/workspace/models/edge_cnn.onnx")
    image_edges = cnn_detector(image)

    scored = []
    for hyp in refined:
        v_score = score_hypothesis_vision(_CTX["original_map"], hyp["T"], T_base_camera, K, width_img, height_img, image_edges)
        # Multiply VPR score by LiDAR score to combine them. This prevents VPR from picking a terrible LiDAR alignment!
        # But VPR score can be 0. Let's do lidar_score * (1 + 10 * v_score)
        combined_score = hyp["lidar_score"] * (1.0 + 10.0 * v_score)
        scored.append((combined_score, hyp))

    t3 = time.time()
    print(f"[{scenario_id}] Vision Re-ranking Time: {t3-t2:.3f}s")
    scored.sort(key=lambda t: t[0], reverse=True)
    scored = scored[:3]
    
    scores = np.array([s for s, _ in scored])
    total = scores.sum()
    if total > 0:
        weights = scores / total
    else:
        weights = np.full(len(scores), 1.0 / len(scores))

    weights = np.round(weights, WEIGHT_DECIMALS)
    excess = weights.sum() - 1.0
    if excess > 0: weights[np.argmax(weights)] -= excess

    hyps_out = []
    for k, ((score, hyp), w) in enumerate(zip(scored, weights)):
        hyps_out.append({"T": hyp["T"], "w": w, "k": k})
        
    print(f"[{scenario_id}] Done.")
    print(f"[{scenario_id}] Total Pipeline Time: {time.time()-t_start:.3f}s")
    return scenario_id, hyps_out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=40)
    args = parser.parse_args()

    map_pcd = o3d.io.read_point_cloud(args.map)
    map_points = np.asarray(map_pcd.points)
    x_min, x_max = map_points[:, 0].min(), map_points[:, 0].max()
    y_min, y_max = map_points[:, 1].min(), map_points[:, 1].max()
    z_min, z_max = map_points[:, 2].min(), map_points[:, 2].max()
    length, width = x_max - x_min, y_max - y_min
    
    slice_bands, slice_weights = bev.build_slice_bands(z_min, z_max)
    query_half_extent_m = min(75.0, min(length, width) / 2.5)

    scenario_ids = sorted(d for d in os.listdir(args.scenarios)
                           if os.path.isdir(os.path.join(args.scenarios, d)))[args.start:args.end]

    init_args = (args.map, x_min, y_min, length, width, slice_bands, slice_weights,
                 query_half_extent_m, args.scenarios)

    # Use 4 workers
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(4, initializer=_init_worker, initargs=init_args) as pool:

        results = pool.map(_run_one, scenario_ids)

    writer = SubmissionWriter(args.out)
    for scenario_id, hyps_out in results:
        for h in hyps_out:
            writer.add(scenario_id, h["T"], weight=float(h["w"]), k=h["k"])

    writer.write()

if __name__ == "__main__":
    main()

