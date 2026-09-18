import numpy as np

from ambiguity import (build_ceiling_index, ceiling_alignment, scan_ceiling_points,
                       rack_pitch_neighbours, choose_ambiguity_action)


def test_rack_pitch_neighbours_are_four_exact_pitch_shifts():
    """The deterministic aliases must be the incumbent shifted a whole rack pitch on each map
    axis, keeping its yaw, so they inherit whatever lattice the incumbent was refined onto."""
    got = rack_pitch_neighbours(10.0, 20.0, 0.5, pitch=5.0)
    assert got == [(15.0, 20.0, 0.5), (5.0, 20.0, 0.5), (10.0, 25.0, 0.5), (10.0, 15.0, 0.5)]


def test_choice_overrides_only_on_a_clear_margin():
    """No absolute floor: a rival at 0.50 beats a weak incumbent at 0.30 by 0.20 > margin, so it
    takes over even though both are far below the old 0.85 admission threshold."""
    cands = [(100.0, 0.0, 0.0, 0.50, "topk")]
    action, chosen = choose_ambiguity_action(0.30, cands, margin=0.05, tie=0.05)
    assert action == "override"
    assert chosen[4] == "topk"


def test_choice_keeps_a_good_incumbent_protected_by_the_margin():
    cands = [(100.0, 0.0, 0.0, 0.98, "topk")]
    action, _ = choose_ambiguity_action(0.96, cands, margin=0.05, tie=0.05)
    assert action == "keep"


def test_choice_hedges_a_near_tied_rack_pitch_alias():
    """The structural ambiguity: the rack-pitch rival leads the incumbent but not by the
    override margin, so the incumbent is kept but the rival is submitted as a second
    hypothesis."""
    cands = [(105.0, 0.0, 0.0, 0.98, "rack_pitch")]
    action, chosen = choose_ambiguity_action(0.95, cands, margin=0.05, tie=0.01)
    assert action == "hedge"
    assert chosen[4] == "rack_pitch"


def test_choice_does_not_hedge_a_rack_pitch_alias_that_clearly_loses():
    """A correct incumbent's alias scores below it; hedging there is a guaranteed 0.35 loss for
    no recovered pose, so only an at-least-as-aligned rival is hedged."""
    cands = [(105.0, 0.0, 0.0, 0.91, "rack_pitch")]
    action, _ = choose_ambiguity_action(0.95, cands, margin=0.05, tie=0.01)
    assert action == "keep"


def test_choice_does_not_hedge_a_near_tied_topk_peak():
    """Only the deterministic rack-pitch alias is hedged; a spurious top-K peak near the tie
    boundary is not evidence of a repeating bay."""
    cands = [(100.0, 0.0, 0.0, 0.98, "topk")]
    action, _ = choose_ambiguity_action(0.95, cands, margin=0.05, tie=0.01)
    assert action == "keep"


def test_choice_keeps_when_no_candidates():
    assert choose_ambiguity_action(0.5, []) == ("keep", None)


def _ceiling_cloud(n=400, seed=0):
    """Random 3D points in a 12 m ceiling band, distinct enough that a shifted query misses."""
    rng = np.random.default_rng(seed)
    return np.stack([
        rng.uniform(0.0, 40.0, n),
        rng.uniform(0.0, 40.0, n),
        rng.uniform(10.0, 12.0, n),
    ], axis=1).astype(np.float32)


def test_ceiling_index_is_none_when_band_is_empty():
    low = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.5]], dtype=np.float32)
    assert build_ceiling_index(low, z_lo=10.0) is None


def test_alignment_is_perfect_when_scan_sits_on_the_map():
    """A subset of the map's own ceiling points, placed at the map frame's origin, must align
    with itself -- this is the property the re-ranker relies on at the true pose."""
    pts = _ceiling_cloud()
    tree = build_ceiling_index(pts, z_lo=10.0)
    # the scan is in the sensor frame 1 m below the map: alignment lifts it back up
    scan = pts[:50].copy()
    scan[:, 2] -= 1.0
    assert ceiling_alignment(scan, tree, 0.0, 0.0, 0.0, tau=0.25) == 1.0


def test_alignment_drops_when_the_candidate_is_an_alias():
    """The same scan placed 5 m away (the rack pitch) must lose alignment: no ceiling points sit
    there, which is what lets the signal separate an aisle alias from the true pose."""
    pts = _ceiling_cloud()
    tree = build_ceiling_index(pts, z_lo=10.0)
    scan = pts[:50].copy()
    scan[:, 2] -= 1.0
    assert ceiling_alignment(scan, tree, 5.0, 5.0, 0.0, tau=0.25) < 0.1


def test_alignment_handles_yaw():
    """Rotating the map points and querying with the inverse yaw must recover alignment; a wrong
    yaw (90 deg) must not."""
    pts = _ceiling_cloud()
    tree = build_ceiling_index(pts, z_lo=10.0)
    theta = np.radians(37.0)
    c, s = np.cos(theta), np.sin(theta)
    rotated = pts[:50].copy()
    rotated[:, 0] = c * pts[:50, 0] - s * pts[:50, 1]
    rotated[:, 1] = s * pts[:50, 0] + c * pts[:50, 1]
    rotated[:, 2] -= 1.0
    # scan = R(theta) @ map, so the pose that maps it back is yaw = -theta
    assert ceiling_alignment(rotated, tree, 0.0, 0.0, -theta, tau=0.25) == 1.0
    assert ceiling_alignment(rotated, tree, 0.0, 0.0, -theta + np.pi / 2, tau=0.25) < 0.1


def test_scan_ceiling_points_selects_by_lifted_height():
    scan = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, 11.0]], dtype=np.float32)
    # sensor is 1 m up, so map-frame z is z+1; ceiling band starts at 10 m
    got = scan_ceiling_points(scan, z_lo=10.0)
    assert got.shape[0] == 1
    np.testing.assert_array_equal(got[0], [0.0, 0.0, 11.0])
