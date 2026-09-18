"""Tests for the boundary hardening that keeps a swapped-in map from aborting a run."""

import numpy as np

from pcd import load_xyz_f32, sanitize_xyz, unusable_reason
from resources import cap_workers


def test_sanitize_drops_nan_and_inf_rows():
    pts = np.array([
        [1.0, 2.0, 3.0],
        [np.nan, 0.0, 0.0],
        [0.0, np.inf, 0.0],
        [4.0, 5.0, 6.0],
    ], dtype=np.float64)
    out = sanitize_xyz(pts)
    assert out.dtype == np.float32
    assert out.shape == (2, 3)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, [[1, 2, 3], [4, 5, 6]])


def test_sanitize_is_a_noop_on_clean_float32():
    pts = np.arange(9, dtype=np.float32).reshape(3, 3)
    out = sanitize_xyz(pts)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, pts)


def test_sanitize_empty_is_shaped():
    out = sanitize_xyz(np.empty((0, 3), dtype=np.float64))
    assert out.shape == (0, 3)
    assert out.dtype == np.float32


def test_unusable_reason_flags_empty_and_degenerate():
    assert unusable_reason(np.zeros((0, 3), np.float32)) is not None
    assert unusable_reason(np.zeros((5, 3), np.float32)) is not None  # collapsed in XY
    rng = np.random.default_rng(0)
    assert unusable_reason(rng.normal(0, 1, (100, 3)).astype(np.float32)) is None


def test_load_xyz_f32_drops_non_finite_from_binary_pcd(tmp_path):
    """The memmap path is what a substituted map hits; a NaN row must not survive it."""
    header = (b"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n"
              b"COUNT 1 1 1\nWIDTH 3\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS 3\n"
              b"DATA binary\n")
    rows = np.array([[1, 2, 3], [np.nan, 0, 0], [4, 5, 6]], dtype="<f4")
    path = tmp_path / "m.pcd"
    path.write_bytes(header + rows.tobytes())
    out = load_xyz_f32(str(path))
    assert out.shape == (2, 3)
    assert np.isfinite(out).all()


def test_cap_workers_preserves_explicit_single_and_bounds_the_rest():
    assert cap_workers(1, 40, 10 ** 18) == 1          # explicit single worker is preserved
    assert cap_workers(100, 4, 1) == 4                # never more workers than scenarios
    assert 1 <= cap_workers(10 ** 6, 40, 1 << 50) <= 40   # a huge estimate clamps, never to 0
