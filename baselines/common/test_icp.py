import numpy as np

from icp import (ICP_CROP_COND_TAU, adaptive_refine_pose, estimate_map_normals,
                 translational_conditioning)


def _plane(z, extent=20.0, step=0.25):
    xs = np.arange(-extent, extent + step, step)
    gx, gy = np.meshgrid(xs, xs)
    return np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1).astype(np.float32)


def _wall_x(x, y_extent=20.0, z_max=3.0, step=0.25):
    ys = np.arange(-y_extent, y_extent + step, step)
    zs = np.arange(0.0, z_max + step, step)
    gy, gz = np.meshgrid(ys, zs)
    return np.stack([np.full(gy.size, x), gy.ravel(), gz.ravel()], axis=1).astype(np.float32)


def _wall_y(y, x_extent=20.0, z_max=3.0, step=0.25):
    xs = np.arange(-x_extent, x_extent + step, step)
    zs = np.arange(0.0, z_max + step, step)
    gx, gz = np.meshgrid(xs, zs)
    return np.stack([gx.ravel(), np.full(gx.size, y), gz.ravel()], axis=1).astype(np.float32)


def test_conditioning_flat_floor_is_unconstrained():
    """A pure horizontal surface contributes only vertical normals, so the fit is free to slide
    in x and y -- conditioning must be 0, which is what forces the adaptive crop to grow."""
    normals = np.tile([0.0, 0.0, 1.0], (1000, 1))
    assert translational_conditioning(normals) == 0.0


def test_conditioning_parallel_walls_are_unconstrained():
    """Two parallel vertical walls only constrain the direction normal to them; the orthogonal
    horizontal direction is still free, so the smaller eigenvalue is 0."""
    normals = np.tile([1.0, 0.0, 0.0], (1000, 1))
    assert translational_conditioning(normals) == 0.0


def test_conditioning_two_families_is_maximal():
    """Balanced orthogonal vertical families pin both horizontal axes: lambda_min/trace = 0.5."""
    normals = np.concatenate([np.tile([1.0, 0.0, 0.0], (500, 1)),
                              np.tile([0.0, 1.0, 0.0], (500, 1))])
    np.testing.assert_allclose(translational_conditioning(normals), 0.5, atol=1e-12)


def test_conditioning_empty_is_zero():
    assert translational_conditioning(np.zeros((0, 3))) == 0.0


def test_estimate_map_normals_are_unit_and_vertical_on_a_plane():
    plane = _plane(z=0.0)
    normals = estimate_map_normals(plane)
    assert normals.shape == (plane.shape[0], 3)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(np.abs(normals[:, 2]), 1.0, atol=1e-6)


def test_adaptive_crop_uses_first_rung_when_two_walls_are_close():
    """Two non-parallel walls inside 10 m already constrain the fit, so no expansion is needed."""
    map_points = np.concatenate([_plane(0.0), _wall_x(8.0), _wall_y(9.0)], axis=0).astype(np.float32)
    scan = map_points[:200]
    x, y, yaw, fitness, radius, cond = adaptive_refine_pose(
        scan, map_points, 0.0, 0.0, 0.0, init_z=1.0)
    assert radius == 10.0
    assert cond >= ICP_CROP_COND_TAU


def test_adaptive_crop_grows_until_a_second_wall_family_enters():
    """Outside 10 m there is only floor; the first perpendicular wall family enters at 15 m, so
    the chosen radius must be 15 m rather than the fixed 10 m."""
    map_points = np.concatenate([_plane(0.0), _wall_x(12.0), _wall_y(-13.0)], axis=0).astype(np.float32)
    scan = map_points[:200]
    x, y, yaw, fitness, radius, cond = adaptive_refine_pose(
        scan, map_points, 0.0, 0.0, 0.0, init_z=1.0)
    assert radius == 15.0
    assert cond >= ICP_CROP_COND_TAU


def test_adaptive_crop_passes_through_when_too_few_points():
    """A crop below the point floor is skipped; with no usable rung the hypothesis is returned
    unchanged with radius None, so the caller never sees a bogus ICP result."""
    map_points = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    scan = np.zeros((10, 3), dtype=np.float32)
    x, y, yaw, fitness, radius, cond = adaptive_refine_pose(
        scan, map_points, 3.0, 4.0, 0.5, init_z=1.0)
    assert (x, y, yaw) == (3.0, 4.0, 0.5)
    assert fitness == 0.0
    assert radius is None
