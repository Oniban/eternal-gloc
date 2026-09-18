#!/usr/bin/env bash
# CI smoke test: builds the runtime image, constructs a tiny synthetic
# fixture, runs bl_bbs against it, scores the result, and verifies nothing crashed.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIXTURE_DIR="$(mktemp -d)"
trap 'rm -rf "$FIXTURE_DIR"' EXIT
IMAGE=eternal-gloc-runtime

# --user avoids root-owned output files from container runs
dr() {
    docker run --rm --user "$(id -u):$(id -g)" \
        -v "$REPO_ROOT:/workspace" -v "$FIXTURE_DIR:/fixture" \
        -w /workspace "$IMAGE" "$@"
}

echo "== building runtime image =="
docker build -f "$REPO_ROOT/docker/runtime.Dockerfile" -t "$IMAGE" "$REPO_ROOT"

echo "== writing synthetic fixture =="
mkdir -p "$FIXTURE_DIR/scenarios/000000"
dr python3.12 -c "
import json
import numpy as np
import open3d as o3d
from PIL import Image

rng = np.random.default_rng(0)
map_pts = np.concatenate([
    rng.normal([5, 5, 0.5], 0.3, size=(300, 3)),
    rng.normal([5, 5, 10.5], 0.3, size=(100, 3)),
], axis=0)
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(map_pts)
o3d.io.write_point_cloud('/fixture/prior_map.pcd', pcd)

scan_pts = np.concatenate([
    rng.normal([0, 0, 0.5], 0.3, size=(300, 3)),
    rng.normal([0, 0, 10.0], 0.3, size=(100, 3)),
], axis=0)
spcd = o3d.geometry.PointCloud()
spcd.points = o3d.utility.Vector3dVector(scan_pts)
o3d.io.write_point_cloud('/fixture/scenarios/000000/lidar.pcd', spcd)

WIDTH, HEIGHT, HFOV_DEG = 64, 64, 90.0
img = rng.integers(60, 90, size=(HEIGHT, WIDTH, 3)).astype('uint8')
Image.fromarray(img).save('/fixture/scenarios/000000/camera.png')

# Camera intrinsics and sensor calibration: a scenario is not complete without them
# (they are two of the five inputs the challenge defines), and run_camera.py only takes
# its camera branch when they are present.
fx = (WIDTH / 2) / np.tan(np.deg2rad(HFOV_DEG) / 2)
with open('/fixture/scenarios/000000/camera_info.json', 'w') as f:
    json.dump({'width': WIDTH, 'height': HEIGHT,
               'K': [fx, 0.0, WIDTH / 2, 0.0, fx, HEIGHT / 2, 0.0, 0.0, 1.0],
               'distortion': [0.0] * 5}, f, indent=2)

p = np.deg2rad(10.0)
T_base_camera = np.eye(4)
T_base_camera[:3, :3] = [[np.cos(-p), 0, np.sin(-p)], [0, 1, 0], [-np.sin(-p), 0, np.cos(-p)]]
T_base_camera[:3, 3] = [0.10, 0.0, 0.0]
with open('/fixture/scenarios/000000/calib.json', 'w') as f:
    json.dump({'T_base_lidar': np.eye(4).tolist(),
               'T_base_camera': T_base_camera.tolist(),
               'gravity_in_base': [0.0, 0.0, -9.81],
               'lidar': {'beams': 32, 'horizontal_samples': 1800, 'vertical_min_deg': -15.0,
                         'vertical_max_deg': 45.0, 'range_min_m': 0.5, 'range_max_m': 70.0},
               'camera': {'width_px': WIDTH, 'height_px': HEIGHT, 'hfov_deg': HFOV_DEG}},
              f, indent=2)

with open('/fixture/scenarios/000000/meta.json', 'w') as f:
    json.dump({'scenario_id': '000000', 'track': 'A', 'world_id': 'smoke'}, f)
with open('/fixture/gt.txt', 'w') as f:
    f.write('000000 1 0 0 5.0 0 1 0 5.0 0 0 1 0.5\n')
print('fixture written')
"

echo "== running bl_bbs =="
dr python3.12 baselines/bl_bbs/run.py \
    --scenarios /fixture/scenarios --map /fixture/prior_map.pcd --out /fixture/submission.txt

echo "== scoring =="
dr python3.12 eval/score.py \
    --submission /fixture/submission.txt --gt /fixture/gt.txt --track A --out-dir /fixture/results

# The camera runner pulls in bl_vpr_rerank -> edge_score -> cv2, a dependency the slim
# image has to keep. Running it here is what catches that going missing.
echo "== running bl_bbs + camera =="
dr python3.12 baselines/bl_bbs/run_camera.py \
    --scenarios /fixture/scenarios --map /fixture/prior_map.pcd --out /fixture/submission_cam.txt

echo "== scoring (camera) =="
dr python3.12 eval/score.py \
    --submission /fixture/submission_cam.txt --gt /fixture/gt.txt --track A \
    --out-dir /fixture/results_cam

echo "== smoke test passed =="
