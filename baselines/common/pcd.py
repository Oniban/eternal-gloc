"""Low-peak PCD xyz loader.

`o3d.io.read_point_cloud` parses the whole file into Open3D's own containers before
handing back a numpy view. For the 202 MB prior map (8.8 M points, 6 float32 fields)
that transient costs ~800 MB of resident memory per process, which in a spawn-based
pool is paid once per worker. This loader memmaps the raw payload instead, so the
mapped pages are shared page cache across workers and only the returned xyz block is
private. It is also materially faster to read.

The returned array is always float32, which is the only precision the pipeline needs
(see the module notes in bev.py): the coarsest spatial quantity is the 0.25 m BEV grid,
six orders of magnitude above float32's ~9.5 um resolution at this map's extent.
"""

import numpy as np


def sanitize_xyz(xyz: np.ndarray) -> np.ndarray:
    """Drop non-finite x/y/z rows and return a contiguous float32 (N, 3) array.

    A substituted real-world PCD can carry NaN/Inf returns (missing returns, specular
    surfaces). They poison the map bbox -- ``int(np.ceil(nan))`` raises -- and the orientation
    histogram, and an Open3D scan can carry them too, so they are removed at the file boundary
    rather than guarded at every consumer. A clean cloud is returned without a copy.
    """
    xyz = np.asarray(xyz)
    if xyz.size == 0:
        return xyz.reshape(0, 3).astype(np.float32, copy=False)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"expected an (N, 3) point array, got {xyz.shape}")
    finite = np.isfinite(xyz).all(axis=1)
    if finite.all():
        return xyz.astype(np.float32, copy=False)
    return np.ascontiguousarray(xyz[finite], dtype=np.float32)


def unusable_reason(xyz: np.ndarray):
    """A human-readable reason a cloud cannot be localized against, or None if it is usable.

    The map is the one input substituted between runs, so a map that loads but has no usable
    geometry (empty, or collapsed in XY) is reported in the caller's own words instead of
    surfacing as a reduction error deep in the pipeline.
    """
    if xyz.shape[0] < 3:
        return f"only {xyz.shape[0]} finite point(s)"
    extent = np.ptp(xyz, axis=0)
    if not np.all(np.isfinite(extent)) or extent[0] <= 0 or extent[1] <= 0:
        return f"degenerate XY extent {[round(float(v), 3) for v in extent[:2]]} m"
    return None


def load_xyz_f32(path: str) -> np.ndarray:
    """Read a PCD file's x/y/z as a contiguous (N, 3) float32 array via memmap.

    Falls back to Open3D for formats this reader does not handle (ascii payloads,
    non-xyz field sets), so callers can use it without special-casing the input.
    Non-finite returns are dropped (see ``sanitize_xyz``).
    """
    with open(path, "rb") as f:
        fields, sizes, types = [], [], []
        n_points, data_off, data_fmt = None, None, None
        while True:
            line = f.readline()
            if not line:
                break
            tok = line.split()
            if not tok:
                continue
            key = tok[0]
            if key == b"FIELDS":
                fields = [t.decode() for t in tok[1:]]
            elif key == b"SIZE":
                sizes = [int(t) for t in tok[1:]]
            elif key == b"TYPE":
                types = [t.decode() for t in tok[1:]]
            elif key == b"POINTS":
                n_points = int(tok[1])
            elif key == b"DATA":
                data_fmt = tok[1].decode()
                data_off = f.tell()
                break

    if not n_points:
        return np.empty((0, 3), dtype=np.float32)

    if (data_fmt == "binary" and n_points and len(fields) == len(sizes) == len(types)
            and all(f in fields for f in ("x", "y", "z"))):
        np_types = {"F": {4: "<f4", 8: "<f8"}, "U": {1: "u1", 2: "<u2", 4: "<u4"},
                    "I": {1: "i1", 2: "<i2", 4: "<i4"}}
        try:
            dtype = np.dtype([(name, np_types[t][s])
                              for name, t, s in zip(fields, types, sizes)])
        except KeyError:
            dtype = None
        if dtype is not None:
            records = np.memmap(path, dtype=dtype, mode="r", offset=data_off,
                                shape=(n_points,))
            xyz = np.empty((n_points, 3), dtype=np.float32)
            for j, axis in enumerate(("x", "y", "z")):
                xyz[:, j] = records[axis]
            return sanitize_xyz(xyz)

    import open3d as o3d
    return sanitize_xyz(np.asarray(o3d.io.read_point_cloud(path).points))
