"""Ceiling-alignment candidate re-ranking for repetitive-warehouse localization.

The coarse BEV in `common/bev.py` unions all heights into a binary 0.25 m grid, which makes
adjacent rack rows and 90/180-deg-rotated poses score almost identically. The ceiling
(trusses, lamps, HVAC, skylights) is the least repetitive structure in the map, but a binary
2D union throws away its 3D detail.

This module keeps that detail: it builds a KD-tree of the map's ceiling points and scores a
candidate pose by the fraction of the scan's ceiling points that land within `tau` of a map
ceiling point. At the true pose the alignment is ~1.0 (the scan was measured on the map); at an
aliased row or a flipped pose it is lower. Measured on 32 known dev-hard failures, this signal
ranks the true candidate first where the coarse score ranks it 2nd-13th.

Nothing here is scenario-specific: it is a scan-to-map consistency measure, the same kind a
localizer uses to verify a hypothesis. Kept independent of ICP fitness (which did not separate
the aliases) and of the retrieval descriptors.
"""

import numpy as np
from scipy.spatial import cKDTree

try:  # imported as a package member (run.py) vs. a flat module (pytest in this dir)
    from common.bev import match_scan_to_map_topk, rasterize_slice, refine_candidate_local
except ImportError:  # pragma: no cover
    from bev import match_scan_to_map_topk, rasterize_slice, refine_candidate_local

SENSOR_HEIGHT_M = 1.0

# Candidate generation: top distinct coarse peaks across the orientation-pruned yaws. The
# top-K peaks are fine-yaw and sub-cell refined before they are compared (see
# RERANK_REFINE_TOP), so a true candidate reads ~1.0 just like the incumbent.
RERANK_TOP_K = 80
RERANK_PER_YAW = 25
# Only the strongest few peaks by coarse alignment are worth the sub-cell pass: refining all
# 80 would multiply the FFT-free but still quadratic rasterisation cost for candidates that
# cannot win anyway. The deterministic rack-pitch and sibling candidates are already refined.
RERANK_REFINE_TOP = 4

# Alignment tolerance. 5 m rack pitch and 90-deg flips are far apart at this scale, so 0.25 m
# cleanly separates a real match from an alias while tolerating map/scan registration error.
CEILING_TAU_M = 0.25
# The override decision uses a looser tolerance so a coarse (0.25 m-grid) candidate is not
# penalised against the fine-refined incumbent on quantization alone.
CEILING_DECISION_TAU_M = 0.5
# Only bother refining a re-ranked candidate when it is this far from the incumbent answer.
OVERRIDE_DIST_M = 3.0
# Rack pitch: the physical bay spacing that makes one aisle look like the next. The dominant
# failure is a ~5 m one-aisle alias, and the runner-up BEV peak is not a reliable way to find
# it (a spurious far peak can out-align the true bay), so the deterministic +-pitch neighbours
# are always added to the candidate list as well.
RACK_PITCH_M = 5.0
# The override is a *relative* decision: replace the incumbent iff a refined rival beats it by
# this margin. There is deliberately no absolute alignment floor -- a confidence floor
# calibrated to one split (0.90) sits below the alias distribution on another, so a confidently
# aligned alias would block the re-rank entirely. A correct pose aligns at ~1.0, so the margin
# alone protects an already-good incumbent.
CEILING_OVERRIDE_MARGIN = 0.05
# A near-tie between the incumbent and its deterministic rack-pitch neighbour is a structural
# ambiguity, not a winner: submitting both caps the bounded loss at HEDGE_WEIGHT * 0.70 instead
# of a full 0.70 when the incumbent is the alias. Only the rack-pitch rival is hedged; a
# spurious top-K peak at the tie boundary is not evidence of a repeating bay. The band is
# deliberately asymmetric: the rival must be *at least as aligned* as the incumbent (within the
# small tolerance) but not clearly better, because when the incumbent is the true bay its alias
# scores below it -- hedging there is a guaranteed 0.35 loss for no recovered pose.
HEDGE_TIE_MARGIN = 0.01
HEDGE_WEIGHT = 0.5
CEILING_VOXEL_M = 0.1


def build_ceiling_index(map_points: np.ndarray, z_lo: float, voxel: float = CEILING_VOXEL_M):
    """KD-tree over the map's ceiling points (z >= z_lo), voxel-downsampled to `voxel`.

    Voxel-downsampling bounds memory and query cost; at 0.1 m it is far finer than the 0.25 m
    alignment tolerance, so it does not change which points are "near" a query. Returns None
    when the map has no points in the ceiling band (the caller then falls back to the plain
    coarse answer)."""
    ceiling = np.asarray(map_points[:, 2] >= z_lo)
    ceil_pts = np.asarray(map_points)[ceiling]
    if ceil_pts.shape[0] == 0:
        return None
    keys = np.floor(ceil_pts[:, :3] / voxel).astype(np.int64)
    _, unique = np.unique(keys, axis=0, return_index=True)
    return cKDTree(ceil_pts[unique].astype(np.float64))


def ceiling_alignment(scan_ceiling: np.ndarray, tree, x: float, y: float, yaw: float,
                       tau: float) -> float:
    """Fraction of the scan's ceiling points within `tau` of a map ceiling point at (x, y, yaw)."""
    if tree is None or scan_ceiling.shape[0] == 0:
        return 0.0
    c, s = np.cos(yaw), np.sin(yaw)
    world = np.empty((scan_ceiling.shape[0], 3), dtype=np.float64)
    world[:, 0] = c * scan_ceiling[:, 0] - s * scan_ceiling[:, 1] + x
    world[:, 1] = s * scan_ceiling[:, 0] + c * scan_ceiling[:, 1] + y
    world[:, 2] = scan_ceiling[:, 2] + SENSOR_HEIGHT_M
    dist, _ = tree.query(world, workers=-1)
    return float((dist < tau).mean())


def scan_ceiling_points(scan_local: np.ndarray, z_lo: float) -> np.ndarray:
    """The scan points that fall in the map's ceiling band once lifted to the map frame.

    z is independent of (x, y, yaw), so this subset is fixed for the whole scenario and is
    computed once."""
    return scan_local[(scan_local[:, 2] + SENSOR_HEIGHT_M) >= z_lo]


def rack_pitch_neighbours(x: float, y: float, yaw: float, pitch: float = RACK_PITCH_M):
    """The deterministic one-bay aliases of a pose: +-pitch along each map axis.

    A Manhattan warehouse puts the rack pitch on a map axis, and shifting both axes covers the
    along-aisle and across-aisle cases without having to decide which axis is the aisle. The
    shifted pose inherits the incumbent's yaw and, because it moves by a whole pitch, stays on
    whatever refinement lattice the incumbent reached -- so it is directly comparable."""
    return [(x + dx, y + dy, yaw) for dx, dy in
            ((pitch, 0.0), (-pitch, 0.0), (0.0, pitch), (0.0, -pitch))]


def choose_ambiguity_action(incumbent_align: float, candidates,
                            margin: float = CEILING_OVERRIDE_MARGIN,
                            tie: float = HEDGE_TIE_MARGIN):
    """Relative ceiling decision over already-refined candidates.

    `candidates` is a list of (x, y, yaw, alignment, kind). Returns (action, candidate) with
    action in {"keep", "override", "hedge"}:

      override  the best rival beats the incumbent by more than `margin`;
      hedge     the best *rack-pitch* rival is at least as aligned as the incumbent (within the
                small `tie` tolerance) but has not crossed the override margin -- a structural
                ambiguity, so both are submitted to cap the loss;
      keep      otherwise (including a rack-pitch rival that scores clearly below the
                incumbent, which is the plain "correct incumbent, worse alias" case).

    Nothing here compares to an absolute alignment level; a confidently aligned alias can no
    longer suppress the re-rank and a confidently aligned incumbent is protected only by the
    margin, which is what the refined-candidate comparison makes meaningful."""
    if not candidates:
        return "keep", None
    best = max(candidates, key=lambda c: c[3])
    if best[3] > incumbent_align + margin:
        return "override", best
    rack = [c for c in candidates if c[4] == "rack_pitch"]
    if rack:
        rack_best = max(rack, key=lambda c: c[3])
        if rack_best[3] >= incumbent_align - tie:
            return "hedge", rack_best
    return "keep", best


def best_ceiling_candidate(scan_local: np.ndarray, map_points: np.ndarray, length: float,
                            width: float, slice_bands, slice_weights, query_half_extent_m: float,
                            scan_ceiling: np.ndarray, tree, tau: float = CEILING_TAU_M,
                            yaw_candidates_deg=None, top_k: int = RERANK_TOP_K,
                            per_yaw: int = RERANK_PER_YAW, resolution: float = 0.25,
                            fine_yaw_step_deg: float = 0.5, fine_yaw_win_deg: float = 4.5,
                            refine_step_m: float = 0.1, refine_radius_m: float = 0.2,
                            refine_top: int = RERANK_REFINE_TOP):
    """Distinct candidate bays ranked by ceiling alignment, best first.

    The coarse top-K peaks are scored on the ceiling first; the strongest `refine_top` are then
    put through the same fine-yaw + sub-cell pass as the incumbent (`refine_candidate_local`),
    so the alignments are measured like-for-like and a true candidate reads ~1.0. The rest are
    kept at their coarse alignment and still ranked, so a good candidate is not dropped just
    because the cheap refinement budget went to a peak that turned out to be spurious.
    Returns a list of (x, y, yaw, alignment)."""
    weights = slice_weights or [1.0] * len(slice_bands)
    map_grids = [rasterize_slice(map_points, 0.0, 0.0, length, width, resolution, z_lo, z_hi).grid
                 for z_lo, z_hi in slice_bands]
    # Coarse peaks first; the fine-yaw and sub-cell passes are O(candidates x yaws x offsets), so
    # they are spent only on the ones that already look like the true bay on the coarse raster.
    cands = match_scan_to_map_topk(
        scan_local, map_points, length, width, slice_bands, slice_weights,
        resolution=resolution, yaw_step_deg=3.0, query_half_extent_m=query_half_extent_m,
        fine_yaw_step_deg=None, fine_yaw_win_deg=0.0,
        top_k=top_k, per_yaw=per_yaw, yaw_candidates_deg=yaw_candidates_deg, map_grids=map_grids)
    scored = [(x, y, yaw, ceiling_alignment(scan_ceiling, tree, x, y, yaw, tau))
              for x, y, yaw, _score in cands]
    scored.sort(key=lambda c: -c[3])
    refined = []
    for rank, (x, y, yaw, align) in enumerate(scored):
        if rank < refine_top:
            rx, ry, ryaw, _score = refine_candidate_local(
                scan_local, map_grids, slice_bands, weights, resolution, query_half_extent_m,
                x, y, yaw, fine_yaw_step_deg, fine_yaw_win_deg, refine_step_m, refine_radius_m)
            align = ceiling_alignment(scan_ceiling, tree, rx, ry, ryaw, tau)
            refined.append((rx, ry, ryaw, align))
        else:
            refined.append((x, y, yaw, align))
    return sorted(refined, key=lambda c: -c[3])
