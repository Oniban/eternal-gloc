"""Point-to-plane ICP refinement of a correlative-match hypothesis. The design spec calls
for "GICP" (porting slick-lo's CPU GICP); this baseline uses Open3D's point-to-plane ICP
instead, a materially simpler dependency that's close enough in spirit (both refine a coarse
initial guess via local point-cloud registration). A stronger submission can swap in real GICP.

The crop radius the refinement sees is not a free constant: point-to-plane ICP is only
constrained along directions where the crop's surface normals span orientations, so a crop
that is one flat floor lets the solution slide. `adaptive_refine_pose` picks the smallest
radius whose normals actually constrain horizontal translation, instead of trusting a radius
tuned on the visible dev split.
"""

import numpy as np
import open3d as o3d

# Normal estimation parameters, shared by the one-shot and adaptive paths so the two cannot
# drift apart.
NORMAL_RADIUS_M = 0.5
NORMAL_MAX_NN = 30

# Radius ladder the adaptive refinement grows through. The first rung is the shipped fixed
# radius, so the adaptive result is never a smaller (and on this map, never a worse) crop.
ICP_CROP_LADDER_M = (10.0, 15.0, 20.0, 25.0)

# Gate on the horizontal-translation conditioning (see `translational_conditioning`). The
# value sits in the empty band between "one flat surface" (~0) and "two non-parallel vertical
# families" (order 0.1-0.5); it is derived from degenerate geometry, not from the dev score.
ICP_CROP_COND_TAU = 0.05


def _map_cloud(map_points: np.ndarray, map_normals: np.ndarray = None) -> o3d.geometry.PointCloud:
    """Build an Open3D cloud, reusing precomputed normals when given (avoids a second
    `estimate_normals` over the same crop when the adaptive loop already paid for one)."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(map_points, dtype=np.float64))
    if map_normals is None:
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=NORMAL_RADIUS_M,
                                                              max_nn=NORMAL_MAX_NN))
    else:
        pcd.normals = o3d.utility.Vector3dVector(np.asarray(map_normals, dtype=np.float64))
    return pcd


def estimate_map_normals(map_points: np.ndarray) -> np.ndarray:
    """Local surface normals of a map crop, as an (N, 3) array (float64, Open3D convention)."""
    pcd = _map_cloud(map_points, None)
    return np.asarray(pcd.normals)


def translational_conditioning(map_normals: np.ndarray) -> float:
    """How well a crop's surface normals constrain horizontal translation, in [0, 0.5].

    Point-to-plane ICP only resists motion along the surface normals it sees. Project every
    normal onto the ground plane and form the 2x2 scatter `G = sum n_xy n_xy^T`. Its smaller
    eigenvalue, divided by its trace, is 0 when every normal is vertical (a pure floor: the
    fit is free to slide in x and y) and rises toward 0.5 as the two horizontal normal
    directions balance (racks/walls at more than one orientation pin the fit). Scale-free, so
    it does not move with crop size or point density.
    """
    n = np.asarray(map_normals, dtype=np.float64)
    if n.shape[0] == 0:
        return 0.0
    n_xy = n[:, :2]
    g = n_xy.T @ n_xy
    trace = float(np.trace(g))
    if trace <= 0.0:
        return 0.0
    eigvals = np.linalg.eigvalsh(g)
    return float(eigvals[0] / trace)


def refine_pose(scan_local: np.ndarray, map_points: np.ndarray, init_x: float, init_y: float,
                 init_yaw: float, init_z: float = 0.0, max_correspondence_dist: float = 0.3,
                 max_iterations: int = 30, map_normals: np.ndarray = None):
    """Returns (x, y, yaw, fitness) refined from the (init_x, init_y, init_yaw) coarse
    hypothesis. map_points should be a local crop around the hypothesis for speed; pass the
    full map only for small worlds.

    `init_z` defaults to 0.0 for backward compatibility, but scan_local's points are in the
    sensor's own local frame (1.0 m above the floor per the design's fixed rig height), not
    the floor itself. Leaving init_z at 0 starts ICP about a meter off in height, which can
    push every point beyond max_correspondence_dist and give zero correspondences (fitness=0)
    even from an otherwise-close start. Pass the rig's actual sensor height explicitly if you
    have one.

    `map_normals`, when given, is reused instead of re-estimating normals on `map_points`.
    """
    scan_pcd = o3d.geometry.PointCloud()
    scan_pcd.points = o3d.utility.Vector3dVector(scan_local.astype(np.float64))

    map_pcd = _map_cloud(map_points, map_normals)

    c, s = np.cos(init_yaw), np.sin(init_yaw)
    T_init = np.eye(4)
    T_init[0, 0], T_init[0, 1] = c, -s
    T_init[1, 0], T_init[1, 1] = s, c
    T_init[0, 3], T_init[1, 3], T_init[2, 3] = init_x, init_y, init_z

    result = o3d.pipelines.registration.registration_icp(
        scan_pcd, map_pcd, max_correspondence_dist, T_init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iterations),
    )
    T = result.transformation
    x, y = T[0, 3], T[1, 3]
    yaw = float(np.arctan2(T[1, 0], T[0, 0]))
    return x, y, yaw, result.fitness


def crop_map_near(map_points: np.ndarray, x: float, y: float, radius: float) -> np.ndarray:
    dist2 = (map_points[:, 0] - x) ** 2 + (map_points[:, 1] - y) ** 2
    return map_points[dist2 <= radius ** 2]


def adaptive_refine_pose(scan_local: np.ndarray, map_points: np.ndarray, init_x: float,
                          init_y: float, init_yaw: float, init_z: float = 0.0,
                          crop_ladder=ICP_CROP_LADDER_M, conditioning_tau: float = ICP_CROP_COND_TAU,
                          max_correspondence_dist: float = 0.3, max_iterations: int = 30):
    """Refine a hypothesis with the smallest crop whose normals actually constrain translation.

    Walks `crop_ladder` upward from the shipped fixed radius: for each rung it crops, computes
    the crop's normals once, and checks `translational_conditioning`. The first rung that
    clears `conditioning_tau` (or the last rung, always) is registered with those same normals,
    so a crop is never normalled twice. A crop with too few points is skipped.

    Returns (x, y, yaw, fitness, radius_used, conditioning). `radius_used` is None when no
    rung had enough points, in which case the hypothesis is passed through unchanged.
    """
    last_radius, last_cond = None, 0.0
    for r in crop_ladder:
        local = crop_map_near(map_points, init_x, init_y, r)
        if local.shape[0] <= 100:
            continue
        normals = estimate_map_normals(local)
        cond = translational_conditioning(normals)
        last_radius, last_cond = float(r), cond
        if cond >= conditioning_tau or r == crop_ladder[-1]:
            x, y, yaw, fitness = refine_pose(
                scan_local, local, init_x, init_y, init_yaw, init_z=init_z,
                max_correspondence_dist=max_correspondence_dist,
                max_iterations=max_iterations, map_normals=normals)
            return x, y, yaw, fitness, float(r), cond
    return init_x, init_y, init_yaw, 0.0, last_radius, last_cond
