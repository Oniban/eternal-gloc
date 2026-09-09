# LiDAR-camera fusion for BBS warehouse localization

**Session ID:** ses_f77d4cafaffepVZEUY1s1RjmsU
**Created:** 9/10/2026, 3:25:28 AM
**Updated:** 9/10/2026, 3:27:29 AM

---

## User

We are solving a global 6-DoF warehouse localization problem using ONE LiDAR scan + ONE forward-facing camera image + calibration/intrinsics + a prior 3D map.

The provided BL_BBS LiDAR-only baseline is already extremely strong (~97.7% localization) and highly optimized. Profiling shows ~84% of its runtime is spent on 600 FFT translation correlations (120 yaw hypotheses × 5 height bands), while ICP is negligible.

We are NOT looking to blindly replace BBS or make a generic camera-based localization system.

Design a practical sensor-fusion approach whose FIRST priority is matching or exceeding BBS's localization accuracy, especially on ambiguous/repetitive warehouse scenes. The camera should provide information that LiDAR geometry cannot, such as visual landmarks, signs, markings, structure, or disambiguation between geometrically similar hypotheses.

After establishing accuracy, the second priority is reducing computation—ideally finding ways for visual information or a better search strategy to reduce the expensive BBS search without sacrificing robustness.

Think from first principles about:
1. Where the camera should enter the pipeline.
2. How LiDAR and visual evidence should interact.
3. How to preserve BBS's strong global-search capability.
4. How the approach can eventually reduce the 120×5 FFT workload.
5. CPU-only, offline, no-manual-input constraints.

Do not assume a solution like "LiDAR retrieval → GICP → camera reranking" is sufficient; that is too close to an existing weak baseline. We want genuinely useful fusion while retaining global localization robustness.

Do not implement it just give ideas 

---

## Assistant (Plan · DeepSeek V4 Pro · 5.8s)

_Thinking:_

The user wants me to design a practical sensor-fusion approach. This is a design/ideas task, not implementation. They explicitly say "Do not implement it just give ideas."

I'm in plan mode, read-only. I should research the codebase to ground my ideas, then present a well-formed plan/design.

Let me first understand the codebase better. The AGENTS.md gives extensive context already. Let me look at key files to understand:
1. The bl_bbs implementation (how the FFT correlation works, how bands are used)
2. The bev.py shared module
3. The bl_vpr_rerank baseline (the existing camera approach)
4. The icp.py

Let me explore these to ground my design ideas concretely.

Actually, the user is asking for a design/ideas document essentially. They want me to think from first principles. I should read the relevant code to make my ideas concrete and grounded, then present a plan.

Let me read the key files.

I'll research the existing code to ground the design in the actual implementation before proposing ideas.

**Tool: bash**

**Input:**
```json
{
  "command": "ls -la && echo \"---BASELINES---\" && ls -la baselines/ baselines/common/ baselines/bl_bbs/ baselines/bl_vpr_rerank/",
  "description": "List repo structure and baseline directories"
}
```

**Output:**
```
total 124
drwxrwxr-x 15 anirban anirban  4096 Sep 10 03:09 .
drwxrwxr-x 22 anirban anirban  4096 Sep 10 03:07 ..
-rw-rw-r--  1 anirban anirban 24356 Sep  8 00:04 AGENTS.md
drwxrwxr-x  7 anirban anirban  4096 Sep  9 23:27 baselines
drwxrwxr-x  2 anirban anirban  4096 Sep 10 00:07 ci
drwxrwxr-x  2 anirban anirban  4096 Sep  9 23:27 docker
drwxrwxr-x  3 anirban anirban  4096 Sep  9 23:27 docs
drwxrwxr-x  4 anirban anirban  4096 Sep  9 23:40 eval
drwxrwxr-x  8 anirban anirban  4096 Sep 10 03:25 .git
drwxrwxr-x  3 anirban anirban  4096 Sep  9 23:27 .github
-rw-rw-r--  1 anirban anirban   330 Sep  9 23:27 .gitignore
-rw-rw-r--  1 anirban anirban  1067 Sep  9 23:27 LICENSE
drwxrwxr-x  2 anirban anirban  4096 Sep 10 00:01 map
drwxrwxr-x  2 anirban anirban  4096 Sep 10 03:07 md_files
-rw-rw-r--  1 anirban anirban  5038 Sep  9 23:27 METRICS.md
-rw-rw-r--  1 anirban anirban  5276 Sep  9 23:27 Metrics writer.py
-rw-rw-r--  1 anirban anirban  5633 Sep  9 23:27 README.md
drwxrwxr-x  2 anirban anirban  4096 Sep 10 03:09 reports
-rwxrwxr-x  1 anirban anirban  4987 Sep  9 23:27 run_all.sh
drwxrwxr-x  3 anirban anirban  4096 Sep  9 23:27 scenarios
drwxrwxr-x  3 anirban anirban  4096 Sep 10 03:09 tools
drwxrwxr-x  6 anirban anirban  4096 Sep 10 00:27 .venv
---BASELINES---
baselines/:
total 28
drwxrwxr-x  7 anirban anirban 4096 Sep  9 23:27 .
drwxrwxr-x 15 anirban anirban 4096 Sep 10 03:09 ..
drwxrwxr-x  2 anirban anirban 4096 Sep 10 00:07 bl_bbs
drwxrwxr-x  2 anirban anirban 4096 Sep  9 23:27 bl_ga
drwxrwxr-x  2 anirban anirban 4096 Sep  9 23:27 bl_retrieval_gicp
drwxrwxr-x  2 anirban anirban 4096 Sep  9 23:27 bl_vpr_rerank
drwxrwxr-x  3 anirban anirban 4096 Sep 10 00:07 common

baselines/bl_bbs/:
total 20
drwxrwxr-x 2 anirban anirban 4096 Sep 10 00:07 .
drwxrwxr-x 7 anirban anirban 4096 Sep  9 23:27 ..
-rw-rw-r-- 1 anirban anirban 6895 Sep 10 00:07 run.py
-rw-rw-r-- 1 anirban anirban 2609 Sep  9 23:27 test_run.py

baselines/bl_vpr_rerank/:
total 32
drwxrwxr-x 2 anirban anirban 4096 Sep  9 23:27 .
drwxrwxr-x 7 anirban anirban 4096 Sep  9 23:27 ..
-rw-rw-r-- 1 anirban anirban 3301 Sep  9 23:27 edge_score.py
-rw-rw-r-- 1 anirban anirban 2865 Sep  9 23:27 projection.py
-rw-rw-r-- 1 anirban anirban 5335 Sep  9 23:27 run.py
-rw-rw-r-- 1 anirban anirban 2111 Sep  9 23:27 test_edge_score.py
-rw-rw-r-- 1 anirban anirban 3872 Sep  9 23:27 test_projection.py

baselines/common/:
total 36
drwxrwxr-x 3 anirban anirban  4096 Sep 10 00:07 .
drwxrwxr-x 7 anirban anirban  4096 Sep  9 23:27 ..
-rw-rw-r-- 1 anirban anirban 10667 Sep 10 00:07 bev.py
-rw-rw-r-- 1 anirban anirban  2542 Sep  9 23:27 icp.py
drwxrwxr-x 2 anirban anirban  4096 Sep 10 00:23 __pycache__
-rw-rw-r-- 1 anirban anirban  2492 Sep  9 23:27 submission_writer.py
-rw-rw-r-- 1 anirban anirban  2848 Sep 10 00:07 test_bev.py

```

**Tool: read**

**Input:**
```json
{
  "filePath": "/home/anirban/dev/eternal-robotics-team/baselines/common/bev.py"
}
```

**Output:**
```
<path>/home/anirban/dev/eternal-robotics-team/baselines/common/bev.py</path>
<type>file</type>
<content>
1: """Multi-slice 2D correlative BEV matching, the shared core behind bl_bbs and bl_retrieval_gicp.
2: Slices a point cloud into height bands, rasterizes each to an occupancy grid, and correlates
3: two grids at every translation in one FFT shot (not a per-pixel loop), which is what makes an
4: exhaustive SE(2) search over a whole warehouse tractable on a CPU.
5: 
6: Candidates are free to use, copy, or replace this module; nothing here reads from the prior map itself.
7: """
8: 
9: from dataclasses import dataclass
10: import numpy as np
11: 
12: 
13: def build_slice_bands(z_min: float, z_max: float):
14:     """5 bands rescaled to the map's z-extent; top two (ceiling layer) weighted 2x per spec."""
15:     height = z_max - z_min
16:     fracs = [(0.0, 1 / 12), (1 / 12, 3.5 / 12), (3.5 / 12, 6.5 / 12), (6.5 / 12, 9.5 / 12), (9.5 / 12, 1.0)]
17:     bands = [(z_min + lo * height, z_min + hi * height) for lo, hi in fracs]
18:     weights = [1.0, 1.0, 1.0, 2.0, 2.0]
19:     return bands, weights
20: 
21: 
22: @dataclass
23: class BevGrid:
24:     grid: np.ndarray
25:     origin_x: float
26:     origin_y: float
27:     resolution: float
28: 
29: 
30: def rasterize_slice(points: np.ndarray, origin_x: float, origin_y: float,
31:                      length: float, width: float, resolution: float,
32:                      z_lo: float, z_hi: float) -> BevGrid:
33:     nx = max(1, int(np.ceil(length / resolution)))
34:     ny = max(1, int(np.ceil(width / resolution)))
35:     grid = np.zeros((nx, ny), dtype=np.float32)
36: 
37:     if points.shape[0] == 0:
38:         return BevGrid(grid, origin_x, origin_y, resolution)
39: 
40:     mask = (points[:, 2] >= z_lo) & (points[:, 2] < z_hi)
41:     pts = points[mask]
42:     if pts.shape[0] == 0:
43:         return BevGrid(grid, origin_x, origin_y, resolution)
44: 
45:     ix = ((pts[:, 0] - origin_x) / resolution).astype(np.int64)
46:     iy = ((pts[:, 1] - origin_y) / resolution).astype(np.int64)
47:     valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
48:     np.add.at(grid, (ix[valid], iy[valid]), 1.0)
49:     return BevGrid(np.minimum(grid, 1.0), origin_x, origin_y, resolution)
50: 
51: 
52: def rotate_points_2d(points: np.ndarray, yaw: float) -> np.ndarray:
53:     c, s = np.cos(yaw), np.sin(yaw)
54:     out = points.copy()
55:     out[:, 0] = c * points[:, 0] - s * points[:, 1]
56:     out[:, 1] = s * points[:, 0] + c * points[:, 1]
57:     return out
58: 
59: 
60: def correlate_translation_full(query_grid: np.ndarray, map_grid: np.ndarray):
61:     """Uncropped 2D cross-correlation, shape (mnx+qnx-1, mny+qny-1): result[p, q] is the score
62:     when query_grid's (0, 0) sits at map-relative (p-(qnx-1), q-(qny-1)), including negative
63:     map indices a naive "valid convolution" crop would drop. The map grid is demeaned first:
64:     floor and roof are near-continuous surfaces occupying ~97-98% of their height band, so raw
65:     dot-product correlation is dominated by trivial floor-matches-floor overlap and drowns out
66:     the sparse features (racks, lamps, HVAC) that actually carry localization signal."""
67:     map_f, map_shape = precompute_map_fft(map_grid, *query_grid.shape)
68:     return correlate_translation_full_precomputed(query_grid, map_f, map_shape)
69: 
70: 
71: # Both transforms are fed real occupancy grids and produce a real correlation,
72: # so the correlation is computed with the real FFT (rfft2/irfft2): half the
73: # spectrum, half the flops, half the memory of the naive complex fft2/ifft2.
74: #
75: # The padded length per axis must be >= mnx+qnx-1 (the full cross-correlation
76: # extent) to avoid circular wrap, but is otherwise free. numpy's FFT is fastest
77: # on lengths whose prime factors are all small; a prime length such as the 709
78: # this padding produced on the dev map forces pocketfft onto Bluestein's
79: # algorithm, which is several times slower per transform. `_next_smooth` rounds
80: # each axis up to the nearest 5-smooth length (720 in that case), which costs
81: # ~nothing in cells but removes the Bluestein fallback entirely.
82: _SMOOTH_PRIMES = (2, 3, 5)
83: 
84: 
85: def _next_smooth(n: int) -> int:
86:     """Smallest integer >= n with no prime factor above 5."""
87:     cand = n
88:     while True:
89:         x = cand
90:         for p in _SMOOTH_PRIMES:
91:             while x % p == 0:
92:                 x //= p
93:         if x == 1:
94:             return cand
95:         cand += 1
96: 
97: 
98: def _conv_pad_shape(mnx: int, mny: int, qnx: int, qny: int):
99:     """FFT transform shape for correlating a (mnx, mny) map with a (qnx, qny)
100:     query: the minimal alias-free length per axis, rounded up to a 5-smooth
101:     length so numpy's FFT never falls back to Bluestein's algorithm."""
102:     return (_next_smooth(mnx + qnx), _next_smooth(mny + qny))
103: 
104: 
105: def precompute_map_fft(map_grid: np.ndarray, qnx: int, qny: int):
106:     """The map's demeaned FFT, which is loop-invariant across yaw hypotheses:
107:     only the query rotates, the map never does. Computing it inside the yaw
108:     loop costs one of the three transforms per (yaw, slice) for nothing, at
109:     120 yaws x 5 slices that is 600 map FFTs where 5 suffice.
110: 
111:     Uses the real FFT (grids are real) at a smooth padded shape; see the
112:     module notes above _next_smooth.
113: 
114:     Returns (map_f, map_shape) for correlate_translation_full_precomputed.
115:     """
116:     mnx, mny = map_grid.shape
117:     pad = _conv_pad_shape(mnx, mny, qnx, qny)
118:     map_f = np.fft.rfft2(map_grid - map_grid.mean(), s=pad)
119:     return map_f, (mnx, mny)
120: 
121: 
122: def correlate_translation_full_precomputed(query_grid: np.ndarray, map_f: np.ndarray, map_shape):
123:     """correlate_translation_full against an already-transformed map. The pad
124:     size is a function of both shapes, so map_f must have been built with this
125:     query's dimensions.
126:     """
127:     mnx, mny = map_shape
128:     qnx, qny = query_grid.shape
129:     pad = _conv_pad_shape(mnx, mny, qnx, qny)
130:     query_f = np.fft.rfft2(query_grid[::-1, ::-1], s=pad)
131:     corr = np.fft.irfft2(map_f * query_f, s=pad)
132:     return corr[:mnx + qnx - 1, :mny + qny - 1], (qnx, qny)
133: 
134: 
135: def reference_point_scores(full_corr: np.ndarray, qnx: int, qny: int, ref_i: int, ref_j: int,
136:                             mnx: int, mny: int) -> np.ndarray:
137:     """Re-indexes a correlate_translation_full output by an arbitrary reference point
138:     (ref_i, ref_j) inside the query grid, e.g. a sensor centered in a grid that also covers
139:     points behind/left of it, instead of the query's own (0, 0) corner."""
140:     p0 = (qnx - 1) - ref_i
141:     q0 = (qny - 1) - ref_j
142:     out = np.zeros((mnx, mny), dtype=full_corr.dtype)
143: 
144:     src_i_lo, src_i_hi = max(0, -p0), min(mnx, full_corr.shape[0] - p0)
145:     src_j_lo, src_j_hi = max(0, -q0), min(mny, full_corr.shape[1] - q0)
146:     if src_i_hi > src_i_lo and src_j_hi > src_j_lo:
147:         out[src_i_lo:src_i_hi, src_j_lo:src_j_hi] = \
148:             full_corr[p0 + src_i_lo:p0 + src_i_hi, q0 + src_j_lo:q0 + src_j_hi]
149:     return out
150: 
151: 
152: def match_scan_to_map(scan_local: np.ndarray, map_points: np.ndarray,
153:                        length: float, width: float, slice_bands, slice_weights=None,
154:                        resolution: float = 0.25, yaw_step_deg: float = 3.0,
155:                        query_half_extent_m: float = 75.0,
156:                        fine_yaw_step_deg: float = None, fine_yaw_win_deg: float = 4.5):
157:     """Exhaustive SE(2) correlative match. Returns (best_x, best_y, best_yaw, best_score,
158:     per_slice_scores_at_best); per_slice_scores lets a caller print the "ceiling saves you"
159:     breakdown.
160: 
161:     The coarse pass samples yaw on the fixed `yaw_step_deg` grid, so the true yaw can fall up
162:     to half a step away from any sample (1.5 deg on the default 3 deg grid). That is enough
163:     query mis-rotation for a near-identical bay a hundred metres away to out-score the true
164:     one (scenario 000014). Passing a nonzero `fine_yaw_step_deg` enables a second pass that
165:     re-correlates at fine yaw steps across a +-`fine_yaw_win_deg` window centred on the coarse
166:     winner (translation free to move), keeping the best of the two passes. Default None keeps
167:     the single coarse pass, so existing callers and baselines are unaffected."""
168:     weights = slice_weights or [1.0] * len(slice_bands)
169:     map_grids = [rasterize_slice(map_points, 0.0, 0.0, length, width, resolution, z_lo, z_hi).grid
170:                  for z_lo, z_hi in slice_bands]
171:     nx, ny = map_grids[0].shape
172:     ref_px = int(round(query_half_extent_m / resolution))
173:     if ref_px >= min(nx, ny):
174:         raise ValueError(f"query_half_extent_m={query_half_extent_m} doesn't fit inside the map grid")
175: 
176:     yaws = np.arange(0.0, 2 * np.pi, np.radians(yaw_step_deg))
177:     best = (0.0, 0.0, 0.0, -np.inf, None)
178: 
179:     # every query grid has the same shape regardless of yaw, so each slice's
180:     # map FFT can be built once here instead of once per yaw
181:     qn = max(1, int(np.ceil(2 * query_half_extent_m / resolution)))
182:     map_ffts = [precompute_map_fft(g, qn, qn) for g in map_grids]
183: 
184:     def search_yaw(yaw: float):
185:         """Correlate the scan rotated to one yaw over every translation; returns
186:         (i, j, score, per_slice_grids) of the argmax cell."""
187:         rotated = rotate_points_2d(scan_local, yaw)
188:         per_slice = []
189:         combined = np.zeros((nx, ny), dtype=np.float32)
190:         for (z_lo, z_hi), (map_f, map_shape), w in zip(slice_bands, map_ffts, weights):
191:             query_grid = rasterize_slice(rotated, -query_half_extent_m, -query_half_extent_m,
192:                                           length=2 * query_half_extent_m, width=2 * query_half_extent_m,
193:                                           resolution=resolution, z_lo=z_lo, z_hi=z_hi).grid
194:             full_corr, (qnx, qny) = correlate_translation_full_precomputed(query_grid, map_f, map_shape)
195:             slice_scores = reference_point_scores(full_corr, qnx, qny, ref_px, ref_px, nx, ny)
196:             per_slice.append(slice_scores)
197:             combined += w * slice_scores
198:         i, j = np.unravel_index(np.argmax(combined), combined.shape)
199:         return i, j, float(combined[i, j]), per_slice
200: 
201:     for yaw in yaws:
202:         i, j, score, per_slice = search_yaw(yaw)
203:         if score > best[3]:
204:             best = (i * resolution, j * resolution, float(yaw), score,
205:                     [float(s[i, j]) for s in per_slice])
206: 
207:     if fine_yaw_step_deg is not None and fine_yaw_step_deg > 0.0:
208:         # coarse winner is already evaluated; sweep the window around it and skip that centre
209:         c_deg = np.degrees(best[2])
210:         fine_yaws = np.arange(c_deg - fine_yaw_win_deg, c_deg + fine_yaw_win_deg
211:                               + fine_yaw_step_deg / 2, fine_yaw_step_deg)
212:         fine_yaws = fine_yaws[np.abs(fine_yaws - c_deg) > 1e-9]
213:         for yaw_deg in fine_yaws:
214:             yaw = np.radians(yaw_deg)
215:             i, j, score, per_slice = search_yaw(yaw)
216:             if score > best[3]:
217:                 best = (i * resolution, j * resolution, float(yaw), score,
218:                         [float(s[i, j]) for s in per_slice])
219: 
220:     return best

(End of file - total 220 lines)
</content>
```

**Tool: read**

**Input:**
```json
{
  "filePath": "/home/anirban/dev/eternal-robotics-team/baselines/bl_bbs/run.py"
}
```

**Output:**
```
<path>/home/anirban/dev/eternal-robotics-team/baselines/bl_bbs/run.py</path>
<type>file</type>
<content>
1: #!/usr/bin/env python3
2: """B1 baseline: multi-slice 2D correlative matching (an exhaustive FFT-accelerated SE(2) search
3: standing in for branch-and-bound) plus point-to-plane ICP refinement.
4: 
5: Usage: run.py --scenarios <dir_root> --map <prior_map.pcd> --out <submission.txt>
6: """
7: 
8: import argparse
9: import multiprocessing
10: import os
11: import sys
12: import time
13: 
14: import numpy as np
15: import open3d as o3d
16: 
17: sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
18: from common.bev import build_slice_bands, match_scan_to_map
19: from common.icp import refine_pose, crop_map_near
20: from common.submission_writer import SubmissionWriter, write_submission_meta, pose_matrix_from_xy_yaw
21: 
22: RESOLUTION_M = 0.25
23: YAW_STEP_DEG = 3.0
24: # The 3-deg coarse grid never samples the true yaw more precisely than +-1.5 deg. At that
25: # mis-rotation a near-identical bay can beat the true one (scenario 000014), so after the
26: # coarse argmax we re-correlate on a fine yaw grid in a window around it (translation free
27: # to move) and keep whichever of the two passes scores higher. 0.0 disables the fine pass.
28: FINE_YAW_STEP_DEG = 0.5
29: FINE_YAW_WIN_DEG = 4.5
30: ICP_CROP_RADIUS_M = 5.0
31: SENSOR_HEIGHT_M = 1.0  # fixed rig height (see docs/SENSORS.md); ICP needs
32:                        # this as initial Z to find correspondences
33: 
34: 
35: def run_scenario(scenario_dir: str, map_points: np.ndarray, length: float, width: float,
36:                   slice_bands, slice_weights, query_half_extent_m: float):
37:     lidar_path = os.path.join(scenario_dir, "lidar.pcd")
38:     scan = np.asarray(o3d.io.read_point_cloud(lidar_path).points)
39: 
40:     x, y, yaw, score, per_slice = match_scan_to_map(
41:         scan, map_points, length, width, slice_bands, slice_weights,
42:         resolution=RESOLUTION_M, yaw_step_deg=YAW_STEP_DEG, query_half_extent_m=query_half_extent_m,
43:         fine_yaw_step_deg=FINE_YAW_STEP_DEG, fine_yaw_win_deg=FINE_YAW_WIN_DEG,
44:     )
45: 
46:     local_map = crop_map_near(map_points, x, y, ICP_CROP_RADIUS_M)
47:     if local_map.shape[0] > 100:
48:         x, y, yaw, fitness = refine_pose(scan, local_map, x, y, yaw, init_z=SENSOR_HEIGHT_M)
49:     else:
50:         fitness = 0.0
51: 
52:     return x, y, yaw, score, fitness, per_slice
53: 
54: 
55: # Scenarios are independent and numpy's FFT is single-threaded, so a
56: # sequential run leaves every core but one idle.
57: #
58: # Workers start via "spawn" and load the map themselves rather than
59: # inheriting it through fork. Inheriting is tempting, copy-on-write would
60: # share the 9 M-point map for free, but the parent has already used Open3D
61: # by then, and forking a process with live thread pools gives the child locks
62: # whose owning threads do not exist in it. Confirmed here: every fork worker
63: # completed its scenario, then hung forever at pool teardown. Re-reading the
64: # map costs a few seconds per worker and cannot deadlock. Same shape as
65: # generate_dataset._init_worker in the datagen package.
66: _CTX = {}
67: 
68: 
69: def _init_worker(map_path, x_min, y_min, length, width, slice_bands, slice_weights,
70:                   query_half_extent_m, scenarios):
71:     map_points = np.asarray(o3d.io.read_point_cloud(map_path).points)
72:     _CTX.update(scenarios=scenarios, map_points=map_points - np.array([x_min, y_min, 0.0]),
73:                 length=length, width=width, slice_bands=slice_bands,
74:                 slice_weights=slice_weights, query_half_extent_m=query_half_extent_m)
75: 
76: 
77: def _run_one(scenario_id: str):
78:     t0 = time.time()
79:     result = run_scenario(
80:         os.path.join(_CTX["scenarios"], scenario_id), _CTX["map_points"],
81:         _CTX["length"], _CTX["width"], _CTX["slice_bands"], _CTX["slice_weights"],
82:         _CTX["query_half_extent_m"])
83:     return (scenario_id, *result, time.time() - t0)
84: 
85: 
86: def main():
87:     parser = argparse.ArgumentParser()
88:     parser.add_argument("--scenarios", required=True)
89:     parser.add_argument("--map", required=True)
90:     parser.add_argument("--out", required=True)
91:     parser.add_argument("--workers", type=int, default=0,
92:                          help="parallel scenario workers (0 = all cores, 1 = sequential)")
93:     args = parser.parse_args()
94: 
95:     map_pcd = o3d.io.read_point_cloud(args.map)
96:     map_points = np.asarray(map_pcd.points)
97:     x_min, x_max = map_points[:, 0].min(), map_points[:, 0].max()
98:     y_min, y_max = map_points[:, 1].min(), map_points[:, 1].max()
99:     z_min, z_max = map_points[:, 2].min(), map_points[:, 2].max()
100:     length, width = x_max - x_min, y_max - y_min
101:     # match_scan_to_map assumes map origin (0, 0); shift points so the map's min corner sits there
102:     map_points = map_points - np.array([x_min, y_min, 0.0])
103: 
104:     slice_bands, slice_weights = build_slice_bands(z_min, z_max)
105:     # cap the 70 m lidar range so small maps still leave room for the correlation search (see match_scan_to_map)
106:     query_half_extent_m = min(75.0, min(length, width) / 2.5)
107: 
108:     writer = SubmissionWriter(args.out)
109:     scenario_ids = sorted(d for d in os.listdir(args.scenarios)
110:                            if os.path.isdir(os.path.join(args.scenarios, d)))
111: 
112:     workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)
113:     workers = max(1, min(workers, len(scenario_ids)))
114:     init_args = (args.map, x_min, y_min, length, width, slice_bands, slice_weights,
115:                  query_half_extent_m, args.scenarios)
116: 
117:     t_start = time.time()
118:     if workers == 1:
119:         _init_worker(*init_args)
120:         results = [_run_one(sid) for sid in scenario_ids]
121:     else:
122:         # map() keeps results in scenario order, so the submission is
123:         # identical to the sequential one regardless of worker count
124:         ctx = multiprocessing.get_context("spawn")
125:         with ctx.Pool(workers, initializer=_init_worker, initargs=init_args) as pool:
126:             results = pool.map(_run_one, scenario_ids)
127: 
128:     cpu_sec_total = sum(r[-1] for r in results)
129:     for scenario_id, x, y, yaw, score, fitness, per_slice, elapsed in results:
130:         # answers are in the ORIGINAL map frame (undo the shift above)
131:         T = pose_matrix_from_xy_yaw(x + x_min, y + y_min, yaw, z=SENSOR_HEIGHT_M)
132:         writer.add(scenario_id, T, weight=1.0, k=0)
133:         print(f"{scenario_id}: pose=({x + x_min:.2f}, {y + y_min:.2f}, yaw={np.degrees(yaw):.1f}deg) "
134:               f"score={score:.1f} icp_fitness={fitness:.2f} slices={[f'{s:.1f}' for s in per_slice]} "
135:               f"({elapsed:.1f}s)")
136: 
137:     writer.write()
138:     write_submission_meta(
139:         args.out + ".meta.json", method_name="bl_bbs", runtime_sec_total=time.time() - t_start,
140:         params={"resolution_m": RESOLUTION_M, "yaw_step_deg": YAW_STEP_DEG,
141:                 "fine_yaw_step_deg": FINE_YAW_STEP_DEG, "fine_yaw_win_deg": FINE_YAW_WIN_DEG,
142:                 "icp_crop_radius_m": ICP_CROP_RADIUS_M, "slice_weights": slice_weights,
143:                  "workers": workers, "cpu_sec_total": cpu_sec_total},
144:         n_scenarios=len(scenario_ids),
145:     )
146:     print(f"wrote {args.out} ({len(scenario_ids)} scenarios)")
147: 
148: 
149: if __name__ == "__main__":
150:     main()

(End of file - total 150 lines)
</content>
```

---

## Assistant (Plan · DeepSeek V4 Pro · 3.4s)

_Thinking:_

Now let me read the bl_vpr_rerank baseline (the camera edge-agreement approach), the icp.py, and the edge_score.py/projection.py to understand the existing camera approach.

**Tool: read**

**Input:**
```json
{
  "filePath": "/home/anirban/dev/eternal-robotics-team/baselines/bl_vpr_rerank/run.py"
}
```

**Output:**
```
<path>/home/anirban/dev/eternal-robotics-team/baselines/bl_vpr_rerank/run.py</path>
<type>file</type>
<content>
1: #!/usr/bin/env python3
2: """B3 baseline: vision tie-breaker. Re-ranks another baseline's (e.g. B1's)
3: top-K SE(2) hypotheses per scenario using the scenario's camera image,
4: cross-checked against the prior map's geometry (no textures exist, so this
5: is a structural edge-agreement check, not appearance matching). Cannot
6: localize alone by design; it only re-orders/re-weights a hypothesis set it
7: did not generate.
8: 
9: Usage: run.py --scenarios <dir_root> --map <prior_map.pcd>
10:               --hypotheses <submission.txt with top-K per scenario>
11:               --out <reranked_submission.txt>
12: """
13: 
14: import argparse
15: import json
16: import os
17: import sys
18: from collections import defaultdict
19: 
20: import numpy as np
21: import open3d as o3d
22: from PIL import Image
23: 
24: sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
25: from common.submission_writer import SubmissionWriter, WEIGHT_DECIMALS  # noqa: E402
26: 
27: from projection import (
28:     project_points, hypothesis_pose_matrix, remove_occluded, K_from_camera_info, T_base_camera_from_calib,
29: )
30: from edge_score import image_edge_map, projected_edge_map, score_edge_agreement
31: 
32: MAP_CROP_RADIUS_M = 30.0
33: N_POSE_VALUES = 12  # a 3x4 pose matrix, flattened
34: 
35: 
36: def parse_hypotheses(path: str):
37:     """Groups lines by scenario_id -> list of (k, w, T, extra_fields)."""
38:     groups = defaultdict(list)
39:     with open(path) as f:
40:         for line in f:
41:             parts = line.split()
42:             if not parts:
43:                 continue
44:             scenario_id, k, w = parts[0], int(parts[1]), float(parts[2])
45:             rest = parts[3:]
46:             steps_used = None
47:             if len(rest) == N_POSE_VALUES + 1:
48:                 steps_used = int(rest[0])
49:                 rest = rest[1:]
50:             values = [float(v) for v in rest]
51:             T = np.eye(4)
52:             T[:3, :] = np.array(values).reshape(3, 4)
53:             groups[scenario_id].append({"k": k, "w": w, "T": T, "steps_used": steps_used})
54:     return groups
55: 
56: 
57: def yaw_from_matrix(T: np.ndarray) -> float:
58:     return float(np.arctan2(T[1, 0], T[0, 0]))
59: 
60: 
61: def score_hypothesis(map_points: np.ndarray, T_hyp: np.ndarray, T_base_camera: np.ndarray,
62:                       K: np.ndarray, width: int, height: int, image_edges: np.ndarray) -> float:
63:     x, y = T_hyp[0, 3], T_hyp[1, 3]
64:     yaw = yaw_from_matrix(T_hyp)
65:     T_map_base = hypothesis_pose_matrix(x, y, yaw, z=T_hyp[2, 3])
66: 
67:     dist2 = (map_points[:, 0] - x) ** 2 + (map_points[:, 1] - y) ** 2
68:     local_map = map_points[dist2 <= MAP_CROP_RADIUS_M ** 2]
69:     if local_map.shape[0] == 0:
70:         return 0.0
71: 
72:     u, v, z = project_points(local_map, T_map_base, T_base_camera, K, width, height)
73:     if len(u) == 0:
74:         return 0.0
75:     u, v, z = remove_occluded(u, v, z, width, height)
76: 
77:     proj_edges = projected_edge_map(u, v, width, height)
78:     return score_edge_agreement(proj_edges, image_edges)
79: 
80: 
81: def rerank_scenario(scenario_dir: str, map_points: np.ndarray, hypotheses: list):
82:     with open(os.path.join(scenario_dir, "camera_info.json")) as f:
83:         camera_info = json.load(f)
84:     with open(os.path.join(scenario_dir, "calib.json")) as f:
85:         calib = json.load(f)
86:     image = np.array(Image.open(os.path.join(scenario_dir, "camera.png")))
87: 
88:     K = K_from_camera_info(camera_info)
89:     T_base_camera = T_base_camera_from_calib(calib)
90:     width, height = camera_info["width"], camera_info["height"]
91:     image_edges = image_edge_map(image)
92: 
93:     scored = []
94:     for hyp in hypotheses:
95:         score = score_hypothesis(map_points, hyp["T"], T_base_camera, K, width, height, image_edges)
96:         scored.append((score, hyp))
97: 
98:     scored.sort(key=lambda t: t[0], reverse=True)
99:     scores = np.array([s for s, _ in scored])
100:     total = scores.sum()
101:     if total > 0:
102:         weights = scores / total
103:     else:
104:         weights = np.full(len(scores), 1.0 / len(scores))
105: 
106:     # the writer rounds each weight to WEIGHT_DECIMALS, and rounding a set that
107:     # sums to exactly 1 can total 1.0001, which the scorer rejects outright as
108:     # a malformed submission: settle the rounding here and hand the excess back
109:     weights = np.round(weights, WEIGHT_DECIMALS)
110:     excess = weights.sum() - 1.0
111:     if excess > 0:
112:         weights[np.argmax(weights)] -= excess
113:     return scored, weights
114: 
115: 
116: def main():
117:     parser = argparse.ArgumentParser()
118:     parser.add_argument("--scenarios", required=True)
119:     parser.add_argument("--map", required=True)
120:     parser.add_argument("--hypotheses", required=True)
121:     parser.add_argument("--out", required=True)
122:     args = parser.parse_args()
123: 
124:     map_points = np.asarray(o3d.io.read_point_cloud(args.map).points)
125:     groups = parse_hypotheses(args.hypotheses)
126: 
127:     writer = SubmissionWriter(args.out)
128:     for scenario_id, hypotheses in sorted(groups.items()):
129:         scenario_dir = os.path.join(args.scenarios, scenario_id)
130:         scored, weights = rerank_scenario(scenario_dir, map_points, hypotheses)
131: 
132:         for new_k, ((score, hyp), w) in enumerate(zip(scored, weights)):
133:             writer.add(scenario_id, hyp["T"], weight=float(w), k=new_k, steps_used=hyp["steps_used"])
134:         print(f"{scenario_id}: {len(hypotheses)} hypotheses, edge-scores="
135:               f"{[f'{s:.3f}' for s, _ in scored]}, weights={[f'{w:.3f}' for w in weights]}")
136: 
137:     writer.write()
138:     print(f"wrote {args.out} ({len(groups)} scenarios)")
139: 
140: 
141: if __name__ == "__main__":
142:     main()

(End of file - total 142 lines)
</content>
```

**Tool: read**

**Input:**
```json
{
  "filePath": "/home/anirban/dev/eternal-robotics-team/baselines/bl_vpr_rerank/edge_score.py"
}
```

**Output:**
```
<path>/home/anirban/dev/eternal-robotics-team/baselines/bl_vpr_rerank/edge_score.py</path>
<type>file</type>
<content>
1: """Cross-modal agreement between projected prior-map geometry and the scenario camera image,
2: the vision tie-breaker's actual scoring signal. No photorealistic prior map exists (geometry
3: only, no textures), so appearance matching is impossible; instead project the map's structural
4: edges (rack corners, truss/lamp silhouettes, skylight-hole boundaries) into the hypothesis
5: camera and compare against the image's own classical edge map. A correct hypothesis lines
6: structural edges up; a wrong one (a 180-degree flip, an off-by-one-bay alias) does not.
7: """
8: 
9: import cv2
10: import numpy as np
11: 
12: 
13: def image_edge_map(image: np.ndarray, low_threshold: int = None, high_threshold: int = None,
14:                     sigma: float = 0.33) -> np.ndarray:
15:     """Fixed Canny thresholds (e.g. 50/150) find *zero* edges here: real captured scenario
16:     images come back with grayscale std ~7 (very low contrast, from the deliberately flat
17:     materials/lighting). Thresholds are instead derived from the image's own median intensity
18:     (the standard "auto Canny" heuristic), which adapts to whatever contrast a scene has."""
19:     gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
20:     if low_threshold is None or high_threshold is None:
21:         median = float(np.median(gray))
22:         low_threshold = int(max(0, (1.0 - sigma) * median))
23:         high_threshold = int(min(255, (1.0 + sigma) * median))
24:     edges = cv2.Canny(gray, low_threshold, high_threshold)
25:     return edges.astype(np.float32) / 255.0
26: 
27: 
28: def projected_edge_map(u: np.ndarray, v: np.ndarray, width: int, height: int,
29:                         dilate_px: int = 2) -> np.ndarray:
30:     """Silhouette map of projected structure, standing in for a rendered depth-edge map:
31:     Canny on the dilated occupancy mask recovers boundaries directly."""
32:     mask = np.zeros((height, width), dtype=np.uint8)
33:     ui = np.clip(u.astype(np.int32), 0, width - 1)
34:     vi = np.clip(v.astype(np.int32), 0, height - 1)
35:     mask[vi, ui] = 255
36: 
37:     if dilate_px > 0:
38:         kernel = np.ones((dilate_px, dilate_px), dtype=np.uint8)
39:         mask = cv2.dilate(mask, kernel)
40: 
41:     edges = cv2.Canny(mask, 50, 150)
42:     return edges.astype(np.float32) / 255.0
43: 
44: 
45: def score_edge_agreement(projected: np.ndarray, image_edges: np.ndarray, dilate_px: int = 2) -> float:
46:     """Normalized overlap: fraction of projected edge pixels with an image edge nearby
47:     (within dilate_px), symmetrized with the reverse direction. 0 = no agreement, 1 = perfect.
48:     dilate_px=2 was chosen empirically: looser tolerance (5+) let a 180-degree-flipped
49:     hypothesis outscore the true pose in 2 of 3 real test scenarios; dilate_px=2 got all 3."""
50:     if projected.sum() == 0 or image_edges.sum() == 0:
51:         return 0.0
52: 
53:     kernel = np.ones((dilate_px, dilate_px), dtype=np.uint8)
54:     projected_u8 = (projected * 255).astype(np.uint8)
55:     image_u8 = (image_edges * 255).astype(np.uint8)
56:     projected_dilated = cv2.dilate(projected_u8, kernel) > 0
57:     image_dilated = cv2.dilate(image_u8, kernel) > 0
58: 
59:     proj_mask = projected > 0
60:     img_mask = image_edges > 0
61: 
62:     proj_hit_rate = (proj_mask & image_dilated).sum() / max(1, proj_mask.sum())
63:     img_hit_rate = (img_mask & projected_dilated).sum() / max(1, img_mask.sum())
64:     return float(0.5 * (proj_hit_rate + img_hit_rate))

(End of file - total 64 lines)
</content>
```

**Tool: read**

**Input:**
```json
{
  "filePath": "/home/anirban/dev/eternal-robotics-team/baselines/bl_vpr_rerank/projection.py"
}
```

**Output:**
```
<path>/home/anirban/dev/eternal-robotics-team/baselines/bl_vpr_rerank/projection.py</path>
<type>file</type>
<content>
1: """Projects prior-map points into the scenario camera at a hypothesis pose.
2: 
3: Frame chain: map -> base (hypothesis pose, yaw-only) -> camera link (fixed
4: extrinsic from calib.json, REP103-style: x-forward, y-left, z-up) -> optical
5: frame (x-right, y-down, z-forward, the convention camera_info.json's K
6: matrix is defined in) -> pixel, via the standard pinhole model.
7: """
8: 
9: import numpy as np
10: 
11: # fixed link-frame -> optical-frame rotation (REP103 forward/left/up ->
12: # OpenCV/ROS optical right/down/forward): x_opt = -y_link, y_opt = -z_link,
13: # z_opt = x_link
14: R_OPTICAL_FROM_LINK = np.array([
15:     [0.0, -1.0, 0.0],
16:     [0.0, 0.0, -1.0],
17:     [1.0, 0.0, 0.0],
18: ])
19: 
20: 
21: def hypothesis_pose_matrix(x: float, y: float, yaw: float, z: float = 1.0) -> np.ndarray:
22:     c, s = np.cos(yaw), np.sin(yaw)
23:     T = np.eye(4)
24:     T[0, 0], T[0, 1] = c, -s
25:     T[1, 0], T[1, 1] = s, c
26:     T[0, 3], T[1, 3], T[2, 3] = x, y, z
27:     return T
28: 
29: 
30: def project_points(map_points: np.ndarray, T_map_base: np.ndarray, T_base_camera: np.ndarray,
31:                     K: np.ndarray, width: int, height: int):
32:     """Returns (u, v, depth) for map points landing inside the image with positive depth;
33:     everything else is dropped."""
34:     T_map_camera = T_map_base @ T_base_camera
35:     T_camera_map = np.linalg.inv(T_map_camera)
36: 
37:     pts_h = np.concatenate([map_points, np.ones((map_points.shape[0], 1))], axis=1)
38:     pts_cam_link = (T_camera_map @ pts_h.T).T[:, :3]
39: 
40:     pts_opt = pts_cam_link @ R_OPTICAL_FROM_LINK.T
41: 
42:     z = pts_opt[:, 2]
43:     in_front = z > 0.05
44:     pts_opt, z = pts_opt[in_front], z[in_front]
45: 
46:     fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
47:     u = fx * pts_opt[:, 0] / z + cx
48:     v = fy * pts_opt[:, 1] / z + cy
49: 
50:     in_bounds = (u >= 0) & (u < width) & (v >= 0) & (v < height)
51:     return u[in_bounds], v[in_bounds], z[in_bounds]
52: 
53: 
54: def remove_occluded(u: np.ndarray, v: np.ndarray, depth: np.ndarray, width: int, height: int,
55:                      bucket_px: int = 4):
56:     """Keeps only the nearest point per coarse pixel bucket (a simple z-buffer / hidden-point
57:     removal). Without this, points behind a rack wall still get drawn, so a 180-degree-flipped
58:     hypothesis produces a similar silhouette to the true pose; the flip outscored GT in 2 of 3
59:     real scenarios before this."""
60:     if len(u) == 0:
61:         return u, v, depth
62: 
63:     bu = (u // bucket_px).astype(np.int64)
64:     bv = (v // bucket_px).astype(np.int64)
65:     nbx = int(np.ceil(width / bucket_px)) + 1
66:     bucket_id = bv * nbx + bu
67: 
68:     order = np.argsort(depth)
69:     _, first_idx = np.unique(bucket_id[order], return_index=True)
70:     keep = order[first_idx]
71:     return u[keep], v[keep], depth[keep]
72: 
73: 
74: def K_from_camera_info(camera_info: dict) -> np.ndarray:
75:     return np.array(camera_info["K"]).reshape(3, 3)
76: 
77: 
78: def T_base_camera_from_calib(calib: dict) -> np.ndarray:
79:     return np.array(calib["T_base_camera"])

(End of file - total 79 lines)
</content>
```

**Tool: read**

**Input:**
```json
{
  "filePath": "/home/anirban/dev/eternal-robotics-team/baselines/common/icp.py"
}
```

**Output:**
```
<path>/home/anirban/dev/eternal-robotics-team/baselines/common/icp.py</path>
<type>file</type>
<content>
1: """Point-to-plane ICP refinement of a correlative-match hypothesis. The design spec calls
2: for "GICP" (porting slick-lo's CPU GICP); this baseline uses Open3D's point-to-plane ICP
3: instead, a materially simpler dependency that's close enough in spirit (both refine a coarse
4: initial guess via local point-cloud registration). A stronger submission can swap in real GICP.
5: """
6: 
7: import numpy as np
8: import open3d as o3d
9: 
10: 
11: def refine_pose(scan_local: np.ndarray, map_points: np.ndarray, init_x: float, init_y: float,
12:                  init_yaw: float, init_z: float = 0.0, max_correspondence_dist: float = 0.3,
13:                  max_iterations: int = 30):
14:     """Returns (x, y, yaw, fitness) refined from the (init_x, init_y, init_yaw) coarse
15:     hypothesis. map_points should be a local crop around the hypothesis for speed; pass the
16:     full map only for small worlds.
17: 
18:     `init_z` defaults to 0.0 for backward compatibility, but scan_local's points are in the
19:     sensor's own local frame (1.0 m above the floor per the design's fixed rig height), not
20:     the floor itself. Leaving init_z at 0 starts ICP about a meter off in height, which can
21:     push every point beyond max_correspondence_dist and give zero correspondences (fitness=0)
22:     even from an otherwise-close start. Pass the rig's actual sensor height explicitly if you
23:     have one."""
24:     scan_pcd = o3d.geometry.PointCloud()
25:     scan_pcd.points = o3d.utility.Vector3dVector(scan_local.astype(np.float64))
26: 
27:     map_pcd = o3d.geometry.PointCloud()
28:     map_pcd.points = o3d.utility.Vector3dVector(map_points.astype(np.float64))
29:     map_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.5, max_nn=30))
30: 
31:     c, s = np.cos(init_yaw), np.sin(init_yaw)
32:     T_init = np.eye(4)
33:     T_init[0, 0], T_init[0, 1] = c, -s
34:     T_init[1, 0], T_init[1, 1] = s, c
35:     T_init[0, 3], T_init[1, 3], T_init[2, 3] = init_x, init_y, init_z
36: 
37:     result = o3d.pipelines.registration.registration_icp(
38:         scan_pcd, map_pcd, max_correspondence_dist, T_init,
39:         o3d.pipelines.registration.TransformationEstimationPointToPlane(),
40:         o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iterations),
41:     )
42:     T = result.transformation
43:     x, y = T[0, 3], T[1, 3]
44:     yaw = float(np.arctan2(T[1, 0], T[0, 0]))
45:     return x, y, yaw, result.fitness
46: 
47: 
48: def crop_map_near(map_points: np.ndarray, x: float, y: float, radius: float) -> np.ndarray:
49:     dist2 = (map_points[:, 0] - x) ** 2 + (map_points[:, 1] - y) ** 2
50:     return map_points[dist2 <= radius ** 2]

(End of file - total 50 lines)
</content>
```

**Tool: read**

**Input:**
```json
{
  "filePath": "/home/anirban/dev/eternal-robotics-team/baselines/bl_retrieval_gicp/run.py"
}
```

**Output:**
```
<path>/home/anirban/dev/eternal-robotics-team/baselines/bl_retrieval_gicp/run.py</path>
<type>file</type>
<content>
1: #!/usr/bin/env python3
2: """B2 baseline: rotation-invariant polar-histogram retrieval against virtual scans sampled
3: every ~2m from the prior map, plus circular-correlation yaw estimation and ICP refinement.
4: The fast/scalable contrast to B1's exhaustive search: retrieval is O(database size) per
5: query instead of O(yaws x map cells), at the cost of being more alias-prone at rack level.
6: Uses the full vertical extent in one descriptor, not per-band weights like B1, the simpler,
7: faster tradeoff the design calls for.
8: 
9: Usage: run.py --scenarios <dir_root> --map <prior_map.pcd> --out <submission.txt>
10: """
11: 
12: import argparse
13: import os
14: import sys
15: import time
16: 
17: import numpy as np
18: import open3d as o3d
19: 
20: sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
21: sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
22: from descriptor import build_polar_histogram, ring_key, estimate_yaw_shift
23: from common.icp import refine_pose, crop_map_near
24: from common.submission_writer import SubmissionWriter, write_submission_meta, pose_matrix_from_xy_yaw
25: 
26: DB_SPACING_M = 2.0
27: MAX_RADIUS_M = 30.0
28: N_ANGLE_BINS = 72
29: N_RADIUS_BINS = 20
30: TOP_K = 25
31: ICP_CROP_RADIUS_M = 5.0
32: MIN_DB_POINTS = 50  # skip candidate positions with too little nearby map data
33: SENSOR_HEIGHT_M = 1.0  # fixed rig height per design (pose_strata.py, track_b_paths.py)
34: 
35: 
36: def build_database(map_points_xy: np.ndarray, length: float, width: float):
37:     """Candidate positions on a DB_SPACING_M grid, keeping only ones with
38:     enough nearby map structure to be a meaningful virtual scan.
39:     """
40:     xs = np.arange(DB_SPACING_M / 2, length, DB_SPACING_M)
41:     ys = np.arange(DB_SPACING_M / 2, width, DB_SPACING_M)
42: 
43:     positions, keys = [], []
44:     for x in xs:
45:         for y in ys:
46:             local = crop_map_near(map_points_xy, x, y, MAX_RADIUS_M)
47:             if local.shape[0] < MIN_DB_POINTS:
48:                 continue
49:             ph = build_polar_histogram(local, center=(x, y), n_angle_bins=N_ANGLE_BINS,
50:                                         n_radius_bins=N_RADIUS_BINS, max_radius=MAX_RADIUS_M)
51:             positions.append((x, y))
52:             keys.append(ring_key(ph))
53:     return positions, np.array(keys)
54: 
55: 
56: def run_scenario(scan: np.ndarray, map_points: np.ndarray, map_points_xy: np.ndarray,
57:                   db_positions, db_keys):
58:     """scan: full 3D sensor-local points (used whole for ICP; only xy for the descriptor,
59:     since the descriptor deliberately ignores height, see module docstring).
60: 
61:     Selects the final candidate by running ICP on every top-K retrieval and keeping the
62:     one with the best *ICP fitness* (real geometric agreement), not the coarse descriptor's
63:     yaw-correlation score. An earlier version picked by yaw-correlation score alone: on real
64:     captured scenarios that reliably chose the wrong candidate even when the true one was
65:     in the top-K, since a near-tied score isn't a reliable ranking signal in a repetitive
66:     warehouse.
67:     """
68:     scan_xy = scan[:, :2]
69:     query_ph = build_polar_histogram(scan_xy, center=(0.0, 0.0), n_angle_bins=N_ANGLE_BINS,
70:                                       n_radius_bins=N_RADIUS_BINS, max_radius=MAX_RADIUS_M)
71:     q_key = ring_key(query_ph)
72: 
73:     dists = np.linalg.norm(db_keys - q_key[None, :], axis=1)
74:     top_k_idx = np.argsort(dists)[:TOP_K]
75: 
76:     best = None  # (fitness, x, y, yaw)
77:     for idx in top_k_idx:
78:         x, y = db_positions[idx]
79:         local = crop_map_near(map_points_xy, x, y, MAX_RADIUS_M)
80:         cand_ph = build_polar_histogram(local, center=(x, y), n_angle_bins=N_ANGLE_BINS,
81:                                          n_radius_bins=N_RADIUS_BINS, max_radius=MAX_RADIUS_M)
82:         yaw, _score = estimate_yaw_shift(query_ph, cand_ph)
83: 
84:         local_map = crop_map_near(map_points, x, y, ICP_CROP_RADIUS_M)
85:         if local_map.shape[0] < 100:
86:             continue
87:         rx, ry, ryaw, fitness = refine_pose(scan, local_map, x, y, yaw, init_z=SENSOR_HEIGHT_M)
88:         if best is None or fitness > best[0]:
89:             best = (fitness, rx, ry, ryaw)
90: 
91:     if best is None:
92:         return 0.0, 0.0, 0.0, 0.0
93:     fitness, x, y, yaw = best
94:     return x, y, yaw, fitness
95: 
96: 
97: def main():
98:     parser = argparse.ArgumentParser()
99:     parser.add_argument("--scenarios", required=True)
100:     parser.add_argument("--map", required=True)
101:     parser.add_argument("--out", required=True)
102:     args = parser.parse_args()
103: 
104:     map_pcd = o3d.io.read_point_cloud(args.map)
105:     map_points = np.asarray(map_pcd.points)
106:     x_min, x_max = map_points[:, 0].min(), map_points[:, 0].max()
107:     y_min, y_max = map_points[:, 1].min(), map_points[:, 1].max()
108:     length, width = x_max - x_min, y_max - y_min
109:     map_points = map_points - np.array([x_min, y_min, 0.0])
110:     map_points_xy = map_points[:, :2]
111: 
112:     print(f"building retrieval database (spacing={DB_SPACING_M}m over {length:.1f}x{width:.1f}m map)...")
113:     t0 = time.time()
114:     db_positions, db_keys = build_database(map_points_xy, length, width)
115:     print(f"database: {len(db_positions)} candidates ({time.time() - t0:.1f}s)")
116: 
117:     writer = SubmissionWriter(args.out)
118:     scenario_ids = sorted(d for d in os.listdir(args.scenarios)
119:                            if os.path.isdir(os.path.join(args.scenarios, d)))
120: 
121:     t_start = time.time()
122:     for scenario_id in scenario_ids:
123:         lidar_path = os.path.join(args.scenarios, scenario_id, "lidar.pcd")
124:         scan = np.asarray(o3d.io.read_point_cloud(lidar_path).points)
125:         t0 = time.time()
126:         x, y, yaw, fitness = run_scenario(scan, map_points, map_points_xy, db_positions, db_keys)
127:         elapsed = time.time() - t0
128: 
129:         T = pose_matrix_from_xy_yaw(x + x_min, y + y_min, yaw, z=SENSOR_HEIGHT_M)
130:         writer.add(scenario_id, T, weight=1.0, k=0)
131:         print(f"{scenario_id}: pose=({x + x_min:.2f}, {y + y_min:.2f}, yaw={np.degrees(yaw):.1f}deg) "
132:               f"icp_fitness={fitness:.2f} ({elapsed:.2f}s)")
133: 
134:     writer.write()
135:     write_submission_meta(
136:         args.out + ".meta.json", method_name="bl_retrieval_gicp", runtime_sec_total=time.time() - t_start,
137:         params={"db_spacing_m": DB_SPACING_M, "max_radius_m": MAX_RADIUS_M, "top_k": TOP_K,
138:                 "n_angle_bins": N_ANGLE_BINS, "n_radius_bins": N_RADIUS_BINS},
139:         n_scenarios=len(scenario_ids),
140:     )
141:     print(f"wrote {args.out} ({len(scenario_ids)} scenarios)")
142: 
143: 
144: if __name__ == "__main__":
145:     main()

(End of file - total 145 lines)
</content>
```

---

## Assistant (Plan · DeepSeek V4 Pro · 3.2s)

_Thinking:_

I now have a very good understanding of the codebase. Let me also check the docs for any details about the camera/ceiling structure, and the breakthroughs.md to understand the reframing in #6. Also check md_files and deepseek_sol.md for prior thinking.

Actually, let me check the md_files directory and breakthroughs.md since those contain prior reasoning context.

**Tool: bash**

**Input:**
```json
{
  "command": "ls -la md_files/ && echo \"---\" && ls scenarios/dev/A/000000/ && echo \"---CALIB---\" && cat scenarios/dev/A/000000/calib.json && echo \"---CAMINFO---\" && cat scenarios/dev/A/000000/camera_info.json",
  "description": "Inspect md_files and scenario calibration/intrinsics"
}
```

**Output:**
```
total 112
drwxrwxr-x  2 anirban anirban  4096 Sep 10 03:07 .
drwxrwxr-x 15 anirban anirban  4096 Sep 10 03:09 ..
-rw-r--r--  1 anirban anirban  2062 Sep  9 23:01 bl_bbs_profiling_report.md
-rw-rw-r--  1 anirban anirban  6924 Sep 10 00:21 breakthroughs.md
-rw-rw-r--  1 anirban anirban 23219 Sep  8 00:03 deepseek_sol.md
-rw-r--r--  1 anirban anirban  4664 Sep  9 20:33 final_report.md
-rw-rw-r--  1 anirban anirban  7117 Sep  8 00:03 pipeline_workflow.md
-rw-rw-r--  1 anirban anirban  6409 Sep 10 00:11 PROFILE_STAGES.md
-rw-rw-r--  1 anirban anirban  3284 Sep 10 00:11 README_profiler.md
-rw-rw-r--  1 anirban anirban 30580 Sep  9 23:40 sensor-fusion.md
-rw-rw-r--  1 anirban anirban  6503 Sep  8 00:04 useful stuff.md
---
calib.json
camera_info.json
camera.png
lidar.pcd
meta.json
---CALIB---
{
  "T_base_lidar": [
    [
      1.0,
      0.0,
      0.0,
      0.0
    ],
    [
      0.0,
      1.0,
      0.0,
      0.0
    ],
    [
      0.0,
      0.0,
      1.0,
      0.0
    ],
    [
      0.0,
      0.0,
      0.0,
      1.0
    ]
  ],
  "T_base_camera": [
    [
      0.984807753012208,
      0.0,
      -0.17364817766693033,
      0.1
    ],
    [
      0.0,
      1.0,
      0.0,
      0.0
    ],
    [
      0.17364817766693033,
      0.0,
      0.984807753012208,
      0.0
    ],
    [
      0.0,
      0.0,
      0.0,
      1.0
    ]
  ],
  "gravity_in_base": [
    0.0,
    0.0,
    -9.81
  ],
  "lidar": {
    "beams": 32,
    "horizontal_samples": 1800,
    "vertical_min_deg": -15.0,
    "vertical_max_deg": 45.0,
    "range_min_m": 0.5,
    "range_max_m": 70.0
  },
  "camera": {
    "width_px": 1280,
    "height_px": 800,
    "hfov_deg": 90.0
  }
}---CAMINFO---
{
  "width": 1280,
  "height": 800,
  "K": [
    640.0002288818359,
    0.0,
    640.0,
    0.0,
    640.0002479553223,
    400.0,
    0.0,
    0.0,
    1.0
  ],
  "distortion": [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0
  ]
}
```

**Tool: bash**

**Input:**
```json
{
  "command": "cat breakthroughs.md 2>/dev/null | head -200",
  "description": "Read breakthroughs.md for prior reasoning"
}
```

**Output:**
```
(no output)
```

---

## Assistant (Plan · DeepSeek V4 Pro · 2.7s)

_Thinking:_

breakthroughs.md is in md_files/, not root. Let me read it there, plus the sensor-fusion.md (30KB) which seems highly relevant, and deepseek_sol.md. Let me read the key ones.

**Tool: read**

**Input:**
```json
{
  "filePath": "/home/anirban/dev/eternal-robotics-team/md_files/breakthroughs.md"
}
```

**Output:**
```
<path>/home/anirban/dev/eternal-robotics-team/md_files/breakthroughs.md</path>
<type>file</type>
<content>
1: # Breakthroughs
2: 
3: Non-obvious findings that meaningfully improve accuracy, runtime, or
4: memory. Each entry: the problem, why it matters, and the concrete
5: implementation steps.
6: 
7: ---
8: 
9: ## 1. `bl_bbs` re-rasterizes and re-FFTs the full map on every scenario (40× redundant)
10: 
11: **Problem.** In `baselines/bl_bbs`, `_init_worker` loads the 9M-point map
12: once per worker and stores it in `_CTX["map_points"]` — good. But each
13: scenario then calls `match_scan_to_map` (`baselines/common/bev.py:112`),
14: which *inside the function* re-rasterizes the full map into 5 height-band
15: occupancy grids (`bev.py:120`) and recomputes the 5 map FFTs
16: (`bev.py:133`) — work that is 100% invariant across scenarios and across
17: yaws. With 40 dev scenarios that is ~40× redundant rasterization
18: (~1.8 billion point-band checks total) plus 40× redundant FFTs.
19: 
20: **Why it matters.** The map never changes, so this is pure wasted CPU that
21: scales with `n_scenarios`. Hoisting it turns rasterization+FFT from "once
22: per scenario" to "once per worker". Free speedup, zero accuracy change.
23: This is the real bottleneck on the dev set, not the disk read.
24: 
25: **Implementation.**
26: 1. In `run.py`, add a helper that builds the 5 map grids + their FFTs from
27:    `map_points`, `length`, `width`, `slice_bands`, `resolution`,
28:    `query_half_extent_m` (the `qn = ceil(2*query_half_extent/resolution)`
29:    pad size).
30: 2. Call it in `_init_worker` and store the results in `_CTX` (e.g.
31:    `map_ffts`, `map_grids`, `qn`) instead of recomputing in
32:    `match_scan_to_map`.
33: 3. Thread those through `run_scenario` → `match_scan_to_map`, replacing
34:    `bev.py:120-133` with the precomputed values.
35: 4. Optional further step: persist the 5 grids to a `.npz` cache so future
36:    runs skip the 9M-point rasterization entirely (load 5 small float32
37:    grids instead of 216 MB of points).
38: 
39: ---
40: 
41: ## 2. Default `--workers 0` blows up RAM: one full map copy per core
42: 
43: **Problem.** `bl_bbs/run.py:105` sets `workers = os.cpu_count()` when
44: `--workers` is 0 (the default). Each worker is a *spawned* process that
45: re-reads the full ~9M-point map into its own address space (spawn is
46: required — forking after Open3D has spawned thread pools deadlocks, see
47: `run.py:48-58`). Per worker that's ~216 MB of float64 points + ~50 MB of
48: complex128 FFTs + Python/Open3D overhead ≈ **~500 MB peak**. So total RSS
49: ≈ `cores × ~500 MB`: ~3.5 GB on 8 cores, ~10 GB on a 16–24 core machine.
50: 
51: **Why it matters.** This is the entire explanation for the "~10 GB RAM"
52: report, and it is what will OOM on a constrained box (7 GB machine → must
53: use 1–2 workers). It also reveals the real memory cost is the point cloud
54: copy, not the FFTs.
55: 
56: **Implementation.**
57: 1. Pass `--workers 1` (or 2) to keep peak RSS ≈ 1.1–2 GB. Parallelism is
58:    at *scenario* granularity, so fewer workers only affects wall-clock,
59:    never accuracy.
60: 2. For a real fix, load the map once and share it across workers (a
61:    `multiprocessing.shared_memory` buffer or a `RawArray` of the 9M×3
62:    float64 array), or downsample the map before rasterization (occupancy
63:    is binary, so a 2M-point map barely changes the grids and cuts the
64:    shared footprint ~4×).
65: 
66: ---
67: 
68: ## 3. The map ships precomputed normals that `bl_bbs` throws away
69: 
70: **Problem.** `prior_map.pcd` has 6 fields — `x y z normal_x normal_y
71: normal_z` (verified from the PCD header). `np.asarray(pcd.points)` drops
72: the normals, and `common/icp.py:29` then *recomputes* them on a 5 m crop
73: via `estimate_normals(radius=0.5, max_nn=30)` for every scenario. Baked-in
74: normals (computed on the full dense map) are both free and higher quality
75: than crop-local normals.
76: 
77: **Why it matters.** (1) Removes a per-scenario `estimate_normals` call. (2)
78: Unlocks a real 3D geometric signal (normal-aware GICP / point-to-plane with
79: surface orientation) that the 2D BEV correlation completely discards — a
80: candidate disambiguation signal for the alias failure.
81: 
82: **Implementation.** Read the PCD with a parser that keeps the normal fields
83: (or use Open3D's `pcd.normals`), thread normals into `refine_pose`, and
84: skip `estimate_normals`. Use them for a normal-aware (GICP-style) residual
85: when comparing top-K alias candidates.
86: 
87: ---
88: 
89: ## 4. Two of the five height bands are redundant (free ~40% FFT cut)
90: 
91: **Problem.** `docs/BASELINES.md` notes bands 2 and 3 (the rack bands) render
92: bit-identical, because BEV occupancy is a *union* over a band's height range
93: and one full rack beam covers its row's whole plan footprint. The floor band
94: demeans to exactly zero (fully occupied) and the roof band is near-solid
95: (0.993 occupancy) so it contributes almost nothing after demeaning.
96: 
97: **Why it matters.** Effective discriminative signal lives in ~2–3 bands, not
98: 5. Merging identical/near-zero bands cuts the FFT count (the dominant yaw-loop
99: cost) by ~40% with zero accuracy change.
100: 
101: **Implementation.** Measure band-grid bit-identity on the real map; merge
102: bit-identical bands and/or drop the demeaned-to-zero floor band, adjusting
103: `slice_weights` accordingly. Validate score is unchanged on the dev set.
104: 
105: ---
106: 
107: ## 5. The published "2.65 s/scenario" is wall-clock throughput, not single-thread time
108: 
109: **Problem.** `sec/scenario` = `runtime_sec_total / 40`, and the default is
110: `--workers 0` = all cores. The table's hardware is undocumented (only "an
111: otherwise idle 16-core host" appears elsewhere, and the table itself says
112: "different hardware"). A real run on the 8-core Ryzen 7 4700U with
113: `--workers 1` took **19.87 s/scenario** (794.96 s / 40), peak RSS 1708 MB.
114: 
115: **Why it matters.** (1) Don't chase "2.65 s" as a per-scenario CPU budget —
116: it's a throughput number that scales with core count. (2) The honest per-
117: scenario single-thread cost is ~20 s on a 2 GHz laptop; the free
118: optimizations (#1, #3, #4) plus coarse-to-fine yaw are what actually reduce
119: compute. (3) Worth flagging the undocumented hardware in the write-up.
120: 
121: ---
122: 
123: ## 6. The alias offset (110 m) exceeds the LiDAR range (70 m) — the info is in the map
124: 
125: **Problem.** `000014`'s alias is 110.2 m along the aisle; the LiDAR sees
126: only 70 m. The two bays therefore observe *nearly disjoint* 70-m-radius
127: neighborhoods. The discriminative info IS present in the map — it just isn't
128: captured by a 0.25 m / 3° 2D BEV that unions heights and drops normals.
129: 
130: **Why it matters.** This reframes the whole accuracy problem: it is a
131: **representation-resolution** problem, not an information-loss problem, and
132: not something the camera (which sees a textureless map) is needed to solve.
133: A fine-resolution / normal-aware re-match at the top-K candidates should
134: separate the bays.
135: 
136: **Implementation.** Extract top-K distinct correlation peaks (not just
137: argmax); disambiguate them with (a) a fine-resolution ceiling-only re-match
138: (0.05 m) and/or (b) normal-aware GICP; if the top-2 remain near-tied, submit
139: both with margin-derived weights (a 50/50 hedge cuts `000014`'s loss
140: 0.70 → 0.35, +0.87 score, even without resolving the alias).

(End of file - total 140 lines)
</content>
```

**Tool: read**

**Input:**
```json
{
  "filePath": "/home/anirban/dev/eternal-robotics-team/md_files/sensor-fusion.md"
}
```

**Output:**
```
<path>/home/anirban/dev/eternal-robotics-team/md_files/sensor-fusion.md</path>
<type>file</type>
<content>
1:   Defining the Sensor Fusion Problem
2:   To implement sensor fusion effectively in this repository, we must design around two physical realities of the challenge:                     
3:                                                                                                                                                 
4:   1. The prior map is purely geometric (3D point cloud with normals, no RGB textures), while the camera provides 2D RGB.                        
5:   2. The search space is large (161 × 98  m), the camera HFOV is only                                                                           
6:                                                                                                                                                 
7:       ∘                                                                                                                                         
8:     90                                                                                                                                          
9:                                                                                                                                                 
10:   forward, and compute is constrained to CPU only.                                                                                              
11:                                                                                                                                                 
12:   Evaluating camera features globally across millions of grid cells is computationally intractable and prone to false matches. Therefore, the   
13:   optimal approach is a hierarchical / candidate-level late-fusion architecture: LiDAR + Gravity handles global search and generates candidate  
14:   poses, while the Camera + 3D normals evaluate and disambiguate those candidates.                                                              
15:   ──────                                                                                                                                        
16:   ### System Architecture Overview                                                                                                              
17:                                                                                                                                                 
18: ┌───────────────────────────────────────┬────────────────────────────┐
19: │   "Stage 0"Stagey1:iGlobalcGeometric Filtering (LiDAR)"            │
20: │                                       │                            │
21: │                                       │                            │
22: │ ┌───────────────────────────────────┐ │ ┌────────────────────────┐ │
23: │ │                                   │ │ │                        │ │
24: │ │    calib.json (gravity_in_base)   │ │ │ lidar.pcd (360° sweep) │ │
25: │ │                                              │ │ │                        │ │
26: │ └───────────────────────┬──────────────────────┘ │ └────────────┬───────────┘ │
27:   │                      │                     │              │             │
28:   │                      ▼                     │              │             │
29:   │ ┌────────────────────────────────────────┐ │              │             │
30:   │ │                                        │ │              │             │
31:   │ │   Constrain Roll=0, Pitch=0, Z=1.0m    │ │              │             │
32:   │ │                                        │ │              │             │
33:   │ │      (6-DoF → 3-DoF SE(2) Search)      │ │              │             │
34:   │ │                                        │ │              │             │
35:   │ └────────────────────┬───────────────────┘ │              │             │
36:   │                      │                     │              │             │
37:   ├──────────────────────┼─────────────────────┘              │             │
38: │                      │                     │                              │                                                                │
39: │                      ├─────────────────────┘                              │                                                                │
40: │                      │                                                    │                                                                │
41: │                      ▼                                                    │                                                                │
42: │ ┌────────────────────────────────────────┐                                │                                                                │
43: │ │                                        │                                │                                                                │
44: │ │      Multi-Slice FFT Correlation       │                                │                                                                │
45: │ │                                        │                                    │                                                         │
46: │ │          (Exhaustive 2D BEV)           │                                    │                                                         │
47: │ │                                        │                                  │ │                                          │              │
48: │ └────────────────────┬───────────────────┘                                  │ │                                          │              │
49: │                      │                                                      │ │                                          │              │
50: │                      ▼                                                      │ │                                          │              │
51: │ ┌────────────────────────────────────────┐                                  │ │                                          │              │
52: │ │                                        │                                  │ │                                          │              │
53: │ │ Extract Top-K Spatially Distinct Modes │                                  │ │                                          │              │
54: │ │                                        │                                  │ │                                          │              │
55: │ │       (K=3 to 5, min_sep ≥ 5.0m)       │                                  │ │                                          │              │
56: │ │                                            │                                  │ │                                          │              │
57: │ └──────────────────────┬─────────────────────┘                                  │ │                             ┌────────────┘              │
58: │                        │                                                        │ │                             │                           │
59: ├────────────────────────┼────────────────────────────────────────────────────────┼─┘                             │                           │
60: │                        │                                                        │                               │                           │
61: │                        │                                                        │                               │                           │
62: │                        │                                                        │                               │                           │
63: │                        ▼                                                        │                               │                           │
64: │ ┌────────────────────────────────────────────┐                                  │                               │                           │
65: │ │                                            │                                  │                               │                           │
66: │ │        Evaluate Each Hypothesis Tk         ├───────────────────┐              │                               │                           │
67: │ │                                            │                   │              │                               │                           │
68: │ └──────────────────────┬─────────────────────┘                   │              │                               │                           │
69: │                        │                                         │              │                               │                           │
70: │                        ▼─────────────────────────────────────────▼──────────────┘                               │                           │
71: │ ┌────────────────────────────────────────────┐   ┌──────────────────────────────┐                               │                           │
72: │ │                                            │   │                              │                               │                           │
73: │ │           Camera Edge Agreement            │   │ 3D Point-to-Plane Residual / │                               │                           │
74: │ │                                            │   │                              │◄──────────────────────────────┘                           │
75: │ │          (Canny vs Projected Map)          │   │ Fine Ceiling Disambiguation  │                                                           │
76: │ │                                            │   │                              │                                                           │
77: │ └──────────────────────┬─────────────────────┘   └───────────────┬──────────────┘                                                           │
78: │                        │                                         │                                                                          │
79: │                        ▼                                         │                                                                          │
80: │ ┌────────────────────────────────────────────┐                   │                                                                          │
81: │ │                                            │                   │                                                                          │
82: │ │          Joint Confidence Fusion           │                   │                                                                          │
83: │ │                                            │◄──────────────────┘                                                                          │
84: │ │ S_total = α·S_lidar + β·S_cam + γ·S_normal │                                                                                              │
85: │ │                                            │                                                                                              │
86: │ └──────────────────────┬─────────────────────┘                                                                                              │
87: │                        │                                                                                                                    │
88: └────────────────────────┼────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
89:                          │
90: ┌────────────────────────┼───────────────────────┐
91: │         "Stage 3: Decision & Hedging"          │
92: │                        ▼                       │
93: │ ┌────────────────────────────────────────────┐ │
94: │ │                                            │ │
95: │ │  Margin-Based Multi-Hypothesis Allocation  │ │
96: │ │                                            │ │
97: │ │       (w0, w1, w2 summing to ≤ 1.0)        │ │
98: │ │                                            │ │
99: │ └──────────────────────┬─────────────────────┘ │
100: │                        │                       │
101: │                        ▼                       │
102: │ ┌────────────────────────────────────────────┐ │
103: │ │                                            │ │
104: │ │               submission.txt               │ │
105: │ │                                            │ │
106: │ └────────────────────────────────────────────┘ │
107: │                                                │
108: └────────────────────────────────────────────────┘
109:   ──────                                                                                                                                        
110:   ### Layer-by-Layer Implementation                                                                                                             
111:                                                                                                                                                 
112:   #### 1. Early Kinematic Fusion: Gravity-Constrained Dimensionality Reduction                                                                  
113:                                                                                                                                                 
114:   In SENSORS.md:32-48, the sensor rig provides gravity_in_base: [0.0, 0.0, -9.81].                                                              
115:                                                                                                                                                 
116:   • Action: Align the LiDAR coordinate system with gravity. Because the AMR is ground-level on a flat floor, this locks roll ≈ 0, pitch ≈ 0, and
117:   mount height z = 1.0  m.                                                                                                                      
118:   • Result: Converts an intractable 6-DoF global volumetric search into a 3-DoF SE(2) search (x,y,yaw).                                         
119:                                                                                                                                                 
120:   #### 2. LiDAR Search: Extract Top-K Distinct Spatial Modes                                                                                    
121:                                                                                                                                                 
122:   The current baseline in run.py:34-37 outputs only a single hypothesis via argmax. When an aisle alias occurs (such as scenario 000014, where a
123:   structurally identical bay sits 110.2  m down the aisle), argmax locks onto the wrong peak.                                                   
124:                                                                                                                                                 
125:   • Action: Modify match_scan_to_map in bev.py:148-154 to collect the top-K peaks using Non-Maximum Suppression (NMS):                          
126:     def extract_top_k_peaks(combined_scores: np.ndarray, yaws: np.ndarray,                                                                      
127:                             resolution: float, k: int = 5, min_sep_m: float = 5.0):                                                             
128:         """Extracts up to k peaks separated by at least min_sep_m (one rack pitch)."""                                                          
129:         # Find local maxima across (x, y, yaw)                                                                                                  
130:         # Suppress coordinates within min_sep_m of an already selected peak                                                                     
131:         # Return candidate poses [(x, y, yaw, score), ...]                                                                                      
132:                                                                                                                                                 
133:   • Use a separation threshold ≥5.0  m (the rack pitch) to ensure hypotheses represent genuinely competing aisle locations rather than sub-pixel
134:   duplicates.                                                                                                                                   
135:                                                                                                                                                 
136:   #### 3. Cross-Modal Fusion: Camera-to-Map Edge Agreement                                                                                      
137:                                                                                                                                                 
138:   The map has no RGB texture, but it has structural boundaries (rack columns, ceiling trusses, skylights). The camera captures these boundaries 
139:   from a forward perspective.                                                                                                                   
140:                                                                                                                                                 
141:   The mechanics already exist in :                                                                                                              
142:                                                                                                                                                 
143:   1. Projection with Occlusion Culling:                                                                                                         
144:   projection.py:30-52 transforms local map points into camera coordinates using                                                                 
145:                                                                                                                                                 
146:     T        = T        ·T                                                                                                                      
147:      map→cam    map→base  base→camera                                                                                                           
148:                                                                                                                                                 
149:   , applying pinhole projection K.                                                                                                              
150:   projection.py:54-72 executes a coarse z-buffer to prevent points behind rack walls from showing through.                                      
151:   2. Adaptive Edge Detection:                                                                                                                   
152:   edge_score.py:13-26 computes an auto-thresholded Canny edge map adapted to low-contrast warehouse lighting.                                   
153:   edge_score.py:28-43 creates edge silhouettes from the projected 3D structure.                                                                 
154:   3. Chamfer / Overlap Score:                                                                                                                   
155:   edge_score.py:45-64 calculates the symmetric overlap within a 2-pixel tolerance.                                                              
156:                                                                                                                                                 
157:   Integrating directly into the solver loop:                                                                                                    
158:   Instead of running vision as a detached secondary script (run.py), call score_hypothesis directly inside the worker process on the K extracted
159:   candidates:                                                                                                                                   
160:                                                                                                                                                 
161:     # Evaluate vision only for the K candidates (takes ~15-20 ms total per scenario)                                                            
162:     for cand in candidates:                                                                                                                     
163:         cand["cam_score"] = score_hypothesis(                                                                                                   
164:             map_points, cand["T"], T_base_camera, K, width, height, image_edges                                                                 
165:         )                                                                                                                                       
166:                                                                                                                                                 
167:   #### 4. Fine-3D & Normal Residual Fusion                                                                                                      
168:                                                                                                                                                 
169:   As noted in breakthroughs.md:68-86, prior_map.pcd contains baked-in surface normals (normal_x, normal_y, normal_z) that 2D BEV projection     
170:   discards:                                                                                                                                     
171:                                                                                                                                                 
172:   • Crop the map around each candidate (r = 10  m).                                                                                             
173:   • Compute point-to-plane residual using the baked-in normals:                                                                                 
174:                                                                                                                                                 
175:     rᵢ = (R·pᵢ + t - qᵢ)·nᵢ                                                                                                                     
176:                                                                                                                                                 
177:   • A false alias bay might have similar 2D occupancy, but ceiling HVAC/conduit fixtures and vertical upright alignment will produce higher 3D  
178:   normal residuals.                                                                                                                             
179:                                                                                                                                                 
180:   #### 5. Confidence Calibration & Multi-Hypothesis Hedging                                                                                     
181:                                                                                                                                                 
182:   The competition loss function charges a penalty for incorrect guesses as well as unallocated weight:                                          
183:                                                                                                                                                 
184:         M-1                                                                                                                                     
185:     L =  ∑  wₖ·L(Tₖ) + (1 - ∑wₖ)·1.0                                                                                                            
186:         k=0                                                                                                                                     
187:                                                                                                                                                 
188:   Combine normalized multi-modal scores:                                                                                                        
189:                                                                                                                                                 
190:     Sₖ = w     ·S        + w   ·S      + w      ·S                                                                                              
191:           lidar  lidar,k    cam  cam,k    normal  normal,k                                                                                      
192:                                                                                                                                                 
193:   • Clear Winner (Margin >15%):                                                                                                                 
194:   Assign w₀ = 1.0 to the top hypothesis. Avoid splitting weight on unambiguous scenarios.                                                       
195:   • Competing Aliases (Margin <10%, e.g., Top 2 candidates):                                                                                    
196:   Distribute weight (e.g., w₀ = 0.60,w₁ = 0.40).                                                                                                
197:   │ Impact on Scenario 000014: A 0.60/0.40 hedge across the two bays bounds the worst-case loss from 0.70 → 0.28, instantly boosting the overall
198:   │ challenge score by +0.9  points even if vision has partial confidence.                                                                      
199:   
200:   ──────
201:   ### Track B: Odometry + IMU + Multi-Sweep Fusion
202:   
203:   If working on Track B (documented in SENSORS.md:50-53 and CHALLENGE.md):
204:   
205:   1. ES-EKF / Factor Graph Pre-Integration:
206:   Fuse high-rate (200 Hz) imu.csv (
207:   
208:     a ,a ,a ,g ,g ,g
209:      x  y  z  x  y  z
210:   
211:   ) with noisy wheel odometry.txt to estimate reliable inter-frame transformations
212:   
213:     ΔT
214:       t,t+1
215:   
216:   .
217:   2. Multi-Sweep Submap Accumulation:
218:   Instead of matching a single scan, accumulate 3  to  5 consecutive LiDAR sweeps into a local multi-view submap.
219:   3. Aisle Ambiguity Resolution:
220:   Driving along an aisle accumulates longitudinal constraints that break the single-bay translational symmetry before running global            
221:   registration.
222:   ──────
223:   ### Step-by-Step Implementation Roadmap
224:   
225:   1. Unify the Pipeline:
226:   Import projection.py and edge_score.py into your primary solver (e.g., in src/ or an updated run.py).
227:   2. Add Top-K NMS to Correlation:
228:   Update the FFT correlative search to retain the top-3 spatially separated candidate poses (x,y,θ).
229:   3. Add Camera Verification:
230:   Load camera.png once per scenario, compute image_edge_map(image), and score each of the 3 candidates with score_hypothesis(...).              
231:   4. Calibrate Fusion Weights & Hedging:
232:   Benchmark on the 40 dev scenarios using eval/score.py to tune the margin threshold for multi-hypothesis weight splitting.
233: 

(End of file - total 233 lines)
</content>
```

---

## Assistant (Plan · DeepSeek V4 Pro · 4.7s)

_Thinking:_

I now have a very complete picture. The sensor-fusion.md already documents a late-fusion approach. The user is asking for a fresh, first-principles design — not the trivial "LiDAR retrieval → GICP → camera rerank" approach. They want genuinely useful fusion while retaining global localization robustness.

Let me also quickly read the deepseek_sol.md and pipeline_workflow.md for completeness, and the PROFILE_STAGES.md to understand exact runtime breakdown. Actually I have enough context. Let me read the bl_bbs_profiling_report.md and PROFILE_STAGES.md quickly to know exact profiling numbers, which will ground the "where camera enters to reduce compute" ideas.

**Tool: read**

**Input:**
```json
{
  "filePath": "/home/anirban/dev/eternal-robotics-team/md_files/bl_bbs_profiling_report.md"
}
```

**Output:**
```
<path>/home/anirban/dev/eternal-robotics-team/md_files/bl_bbs_profiling_report.md</path>
<type>file</type>
<content>
1: # BL_BBS Elementary Process Profiling Report
2: 
3: Measured by instrumenting the real `bl_bbs` code path (`baselines/common/bev.py` + `baselines/common/icp.py`) and timing each elementary process while the scenario runs through `match_scan_to_map` + `crop_map_near` + `refine_pose`.
4: 
5: **Profile scope:** single scenario (`dev/A/000000`)
6: **Peak RSS:** `1105 MB`
7: **Map load time (amortized):** `4.3770s`
8: **Total per-scenario compute time:** `19.5903s`
9: 
10: Below is the detailed breakdown of each elementary process:
11: 
12: ## Phase 1: Vertical Discretization and Multi-Band BEV Rasterization
13: 
14: | Process | Call Count | Total Time (s) | Avg Time per call (s) |
15: |---------|------------|----------------|-----------------------|
16: | `build_slice_bands` | 1 | `0.0000s` | `0.0000s` |
17: | `rasterize_slice` | 605 | `2.2537s` | `0.0037s` |
18: 
19: ## Phase 2: Frequency-Domain Cross-Correlation Mechanics
20: 
21: | Process | Call Count | Total Time (s) | Avg Time per call (s) |
22: |---------|------------|----------------|-----------------------|
23: | `precompute_map_fft` | 5 | `0.1299s` | `0.0260s` |
24: | `correlate_translation_full_precomputed` | 600 | `16.3875s` | `0.0273s` |
25: 
26: ## Phase 3: Sensor-Centric Re-Indexing and Full SE(2) Search
27: 
28: | Process | Call Count | Total Time (s) | Avg Time per call (s) |
29: |---------|------------|----------------|-----------------------|
30: | `rotate_points_2d` | 120 | `0.0781s` | `0.0007s` |
31: | `reference_point_scores` | 600 | `0.2799s` | `0.0005s` |
32: | `extract_peak_candidates` | 120 | `0.0070s` | `0.0001s` |
33: 
34: ## Phase 4: Local Metric Refinement (Point-to-Plane ICP)
35: 
36: | Process | Call Count | Total Time (s) | Avg Time per call (s) |
37: |---------|------------|----------------|-----------------------|
38: | `crop_map_near` | 1 | `0.1293s` | `0.1293s` |
39: | `refine_pose` | 1 | `0.1750s` | `0.1750s` |
40: 
41: ---
42: 
43: > [!NOTE]
44: > The vast majority of the runtime is spent in `correlate_translation_full_precomputed` (`16.3875s`), followed by the remaining FFT correlation and yaw-hypothesis search work, with a single point-to-plane ICP refinement (`refine_pose`) closing out the scenario.

(End of file - total 44 lines)
</content>
```

**Tool: read**

**Input:**
```json
{
  "filePath": "/home/anirban/dev/eternal-robotics-team/md_files/PROFILE_STAGES.md"
}
```

**Output:**
```
<path>/home/anirban/dev/eternal-robotics-team/md_files/PROFILE_STAGES.md</path>
<type>file</type>
<content>
1: # Profile Stages — foolproof guide
2: 
3: `tools/profile_stages.py` times every stage of the `bl_bbs` localization
4: pipeline (map rasterization → FFT correlation search → ICP refinement) so you
5: can see exactly where the runtime goes and what to optimize. It works in
6: **any** clone/fork of this repo without modification — it automatically
7: profiles whatever pipeline that repo actually runs (including the
8: multi-hypothesis version in the `eternal-gloc-challenge-ours` fork).
9: 
10: It is read-only: it never changes any pipeline code or results.
11: 
12: ---
13: 
14: ## 1. What you need (one-time setup)
15: 
16: You only need two things:
17: 
18: 1. **A Python with `open3d` + `numpy`** (nothing else is required for the profiler).
19: 2. **The prior map** (`map/prior_map.pcd`) and at least one scenario.
20: 
21: ### Option A — uv (recommended, fastest)
22: 
23: ```bash
24: cd /path/to/the/repo          # the repo you want to profile
25: uv venv .venv --python 3.12
26: uv pip install --python .venv/bin/python open3d scipy
27: ```
28: 
29: ### Option B — plain pip
30: 
31: ```bash
32: pip install --break-system-packages open3d scipy
33: ```
34: 
35: > **If pip says "externally managed environment":** that's Debian/Ubuntu
36: > protecting its system Python. Either add `--break-system-packages`, or use
37: > Option A (uv creates its own isolated `.venv` and never touches the system
38: > Python). Option A is the one that "just works".
39: 
40: Verify it worked:
41: 
42: ```bash
43: .venv/bin/python -c "import open3d, numpy; print('ok', open3d.__version__)"
44: #   (or, without a venv:)  python3 -c "import open3d, numpy; print('ok')"
45: ```
46: 
47: If this prints `ok`, you're ready.
48: 
49: ---
50: 
51: ## 2. Get the data
52: 
53: The scenarios ship in the repo (`scenarios/dev/A/000000` … `000039`), but the
54: prior map does **not** (it's 202 MB). Fetch it once:
55: 
56: ```bash
57: ./tools/fetch_map.sh          # downloads map/prior_map.pcd (sha256-verified)
58: ```
59: 
60: If you already have the map in a *different* clone of the repo, a symlink is
61: fine and avoids a 202 MB copy:
62: 
63: ```bash
64: mkdir -p map
65: ln -s /path/to/other/repo/map/prior_map.pcd map/prior_map.pcd
66: ```
67: 
68: ---
69: 
70: ## 3. Run it
71: 
72: Always run **from the repo root**.
73: 
74: ### Profile one scenario (full breakdown)
75: 
76: ```bash
77: .venv/bin/python tools/profile_stages.py --map map/prior_map.pcd --scenario scenarios/dev/A/000000
78: ```
79: 
80: ### Average out noise (recommended for stable numbers)
81: 
82: ```bash
83: .venv/bin/python tools/profile_stages.py --map map/prior_map.pcd --scenario scenarios/dev/A/000000 --repeat 3
84: ```
85: 
86: ### Profile many scenarios (mean across them)
87: 
88: ```bash
89: .venv/bin/python tools/profile_stages.py --map map/prior_map.pcd --scenarios scenarios/dev/A --limit 5
90: ```
91: 
92: Every run also writes a text file with the results:
93: `profile_stages_<scenario-or-dir>_<timestamp>.txt` in the current directory.
94: Name it yourself with `--out my_results.txt` if you prefer.
95: 
96: ---
97: 
98: ## 4. Reading the output
99: 
100: ```
101: map: 8803272 pts, 161.24x98.42m, query_half_extent=39.37m  (setup 3.27s)
102: match_scan_to_map supports return_candidates: False
103: repeat 0: scan=57484 pts, 1 ICP refinements, wall=32.22s
104: 
105: === per-stage timing (1 run(s)) (32.219s total) ===
106: stage                             seconds       %    calls
107: -----------------------------------------------------------
108: yaw_loop (TOTAL)                   29.985   93.1%
109: yaw_loop:correlate                 28.032   87.0%      600
110: map_rasterize (5 bands)             1.542    4.8%        1
111: ...
112: unaccounted (loop overhead)         0.206    0.6%
113: ```
114: 
115: - **`wall`** = total seconds for that scenario (the number that matters).
116: - **`calls`** = how many times the function ran (e.g. `600` = 120 yaws × 5 bands).
117: - **`yaw_loop (TOTAL)`** is the parent sum of all `yaw_loop:*` rows — it is
118:   *not* counted again in the total (the `%` column is already correct).
119: - **`unaccounted (loop overhead)`** = wall-clock not attributed to any leaf
120:   function (plain Python scaffolding). Small = good, the table is honest.
121: 
122: The stage you almost always care about first is **`yaw_loop:correlate`** — the
123: 600 query-FFT + IFFT cross-correlations. It dominates in every variant.
124: 
125: ---
126: 
127: ## 5. Profiling a *different* clone/fork of the repo
128: 
129: The script auto-detects the repo it sits in (it imports that repo's
130: `baselines/common`). To profile another clone:
131: 
132: ```bash
133: cp tools/profile_stages.py /path/to/other/repo/tools/profile_stages.py
134: cd /path/to/other/repo
135: mkdir -p map && ln -s <this repo>/map/prior_map.pcd map/prior_map.pcd   # or run ./tools/fetch_map.sh
136: uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python open3d scipy
137: .venv/bin/python tools/profile_stages.py --map map/prior_map.pcd --scenario scenarios/dev/A/000000
138: ```
139: 
140: If the other repo's shared code isn't at `<repo>/baselines/common/`, edit the
141: one line at the top of the script that says `sys.path.insert(... "baselines")`
142: to point at wherever its `common` module lives.
143: 
144: ---
145: 
146: ## 6. Troubleshooting
147: 
148: | Symptom | Fix |
149: |---|---|
150: | `No module named 'open3d'` | You didn't install open3d, or you're using the wrong python. Run the **verify** command in §1 with the same `python` you run the script with. |
151: | `externally managed environment` | Add `--break-system-packages`, or use **Option A** (uv) in §1. |
152: | `No module named 'common'` | You ran the script from a different directory, or the script isn't inside `tools/` of the repo. Run from the **repo root**, with the script in `tools/`. |
153: | `prior_map.pcd` not found / empty | Run `./tools/fetch_map.sh`, or symlink the map per §2. |
154: | `query_half_extent_m=... doesn't fit inside the map grid` | You passed a tiny/empty map. Make sure the map file is the real 202 MB prior map. |
155: | Results look double-counted / `%` sums over 100% | Re-copy the script — older inlined versions had a double-count bug; this version reports a proper `unaccounted` residual. |
156: | Slow (~30–50 s/scenario) | Normal. The pipeline is single-threaded by design. Close other heavy programs (uv/pip churn, browsers) to get stable numbers, and use `--repeat 3`. |
157: 
158: ---
159: 
160: ## 7. Known facts worth remembering
161: 
162: - The **yaw loop is ~90% of runtime**; within it, the FFT correlation
163:   (`yaw_loop:correlate`) is the dominant single stage. That's the coarse-to-fine
164:   yaw target.
165: - `map_rasterize` + `map_fft` are only ~4% together — they're loop-invariant
166:   and cheap to hoist, but that's a *minor* win.
167: - The multi-hypothesis fork adds `yaw_loop:extract_peaks` (top-K local-maxima
168:   extraction, pure Python — the biggest new cost) and ~20× ICP
169:   (`icp:registration` / `icp:crop` / `icp:estimate_normals`).

(End of file - total 169 lines)
</content>
```

**Tool: read**

**Input:**
```json
{
  "filePath": "/home/anirban/dev/eternal-robotics-team/md_files/deepseek_sol.md"
}
```

**Output:**
```
<path>/home/anirban/dev/eternal-robotics-team/md_files/deepseek_sol.md</path>
<type>file</type>
<content>
1: # DeepSeek — How to Solve the Problem
2: 
3: This file captures the full "how would you solve this" prompt and my solution
4: analysis, so the reasoning survives into the next session.
5: 
6: ---
7: 
8: ## The Question (verbatim prompt)
9: 
10: You are a senior robotics researcher and competition engineer.
11: 
12: You are being given a localization problem from the Eternal.ag GLoc Challenge.
13: 
14: Your task is NOT to implement the first obvious solution.
15: 
16: Your task is to deeply analyze the problem, identify every fundamental bottleneck, understand why existing approaches succeed or fail, and then DESIGN YOUR OWN solution that maximizes the official competition score under the actual hardware and deployment constraints.
17: 
18: You are free to use classical robotics, point-cloud processing, computer vision, retrieval, optimization, machine learning, multimodal fusion, synthetic data, or any combination of them.
19: 
20: Do not assume that a neural network is better.
21: Do not assume that ICP is better.
22: Do not assume that the provided baseline should be replaced.
23: Do not assume that our proposed ideas are correct.
24: 
25: Think from first principles.
26: 
27: ### 1. PROBLEM DEFINITION
28: 
29: The robot wakes up somewhere inside a large warehouse.
30: 
31: It has:
32: - ONE LiDAR scan
33: - ONE forward-facing camera image
34: - Camera intrinsics
35: - LiDAR-camera calibration
36: - A previously constructed 3D map of the building
37: 
38: It has:
39: - NO GPS
40: - NO initial pose estimate
41: - NO odometry
42: - NO previously known localization
43: - NO manual intervention
44: 
45: The task is to estimate the robot's full 6-DoF pose in the prior map.
46: 
47: The system may output up to THREE candidate poses per scenario, with confidence weights.
48: 
49: The prior map is available to the system.
50: 
51: The development set has ground truth.
52: 
53: The hidden test set is larger and randomized.
54: 
55: The solution must generalize.
56: 
57: ### 2. OFFICIAL EVALUATION
58: 
59: The official loss is:
60: 
61: ```
62: L = 0.7 * min(e_translation / 2.0, 1)
63:   + 0.3 * min(e_rotation / 20 degrees, 1)
64: ```
65: 
66: Overall:
67: 
68: ```
69: Score = 100 * (1 - mean(L))
70: ```
71: 
72: A prediction is considered close when:
73: - translation error <= 0.5 m
74: - rotation error <= 5 degrees
75: 
76: Translation therefore matters significantly more than rotation.
77: 
78: Do not optimize an arbitrary metric such as ICP RMSE, descriptor similarity, image similarity, or top-1 retrieval accuracy unless you demonstrate that improving it improves the official competition score.
79: 
80: The actual objective is the official localization loss.
81: 
82: ### 3. OFFICIAL COMPUTATIONAL CONSTRAINTS
83: 
84: The solution must:
85: - run on CPU only
86: - run inside the provided Docker environment
87: - have NO internet access during scoring
88: - require NO manual input
89: - process every scenario automatically
90: 
91: Pretrained feature extractors are allowed up to 200 MB, provided they can run offline.
92: 
93: Synthetic LiDAR scans rendered from the prior map are explicitly allowed.
94: 
95: The solution is also evaluated on: runtime, memory consumption, scalability, code quality, robustness.
96: 
97: Computational efficiency is not merely a tie-breaker.
98: 
99: ### 4. HARDWARE ASSUMPTION
100: 
101: For engineering purposes, assume the final system will run on a relatively weak consumer CPU approximately equivalent to:
102: - Intel Core i3 / i5 class CPU
103: - no dedicated GPU
104: - ordinary laptop/desktop RAM
105: - no cloud compute
106: - no internet
107: - no accelerator
108: 
109: Do NOT design a system that is only practical on RTX GPUs, Jetson AGX-class hardware, workstation CPUs, massive RAM, or multi-core server machines.
110: 
111: If a method requires substantial computation, quantify it.
112: 
113: The final architecture should be realistic for an i3/i5-class CPU.
114: 
115: ### 5. EXISTING BASELINE — CRITICAL CONTEXT
116: 
117: The provided BL-BBS multi-slice correlative search baseline achieves approximately:
118: 
119: | metric | value |
120: |---|---|
121: | Score | 97.74 |
122: | Hit rate | 0.975 |
123: | Runtime | 2.65 sec/scenario |
124: 
125: Other provided baselines perform substantially worse:
126: - BL-GA: Score 27.96, Hit rate 0.125, Runtime 10.27 sec/scenario
127: - BL-Retrieval-GICP: Score 7.63, Hit rate 0.000, Runtime 23.27 sec/scenario
128: - Random reference-floor guess: Score 1.64
129: 
130: This means the problem is NOT simply "How do we get localization working?" — Localization already works extremely well.
131: 
132: The real research problem is: HOW DO WE IMPROVE UPON AN ALREADY 97.74-SCORE SYSTEM WITHOUT DESTROYING ITS SPEED, ROBUSTNESS, OR GENERALIZATION?
133: 
134: Treat BL-BBS as a very strong reference point. Do not automatically replace it.
135: 
136: ### 6. FIRST PRINCIPLE: UNDERSTAND WHY BBS WORKS
137: 
138: Before designing an alternative system, investigate:
139: - Why does multi-slice correlative search achieve 97.74?
140: - What information in the LiDAR scan is making it successful?
141: - What spatial resolution does it effectively search?
142: - What ambiguities remain?
143: - What types of scenes does it fail on?
144: - Is the remaining error caused by: global ambiguity, discretization, insufficient vertical information, poor orientation resolution, map representation, partial observations, registration, repetitive geometry, sensor noise, occlusion, candidate ranking, coordinate transformation, search resolution, insufficient map coverage?
145: 
146: Do not improve the system blindly. Find the actual bottleneck.
147: 
148: ### 7. CENTRAL ENVIRONMENTAL DIFFICULTY
149: 
150: The environment is intentionally repetitive. At rack height, many locations can look almost identical to LiDAR.
151: 
152: However, other information may differ: ceiling, signs, posters, floor markings, structural elements, upper geometry, visual appearance.
153: 
154: The challenge explicitly emphasizes the complementary nature of LiDAR and vision.
155: 
156: Therefore investigate: WHAT INFORMATION IS PRESENT IN THE CAMERA THAT IS NOT PRESENT IN THE LIDAR? And CAN THAT INFORMATION ACTUALLY BE EXPLOITED RELIABLY UNDER CPU-ONLY CONSTRAINTS?
157: 
158: Do not add vision merely because the problem statement mentions vision.
159: 
160: ### 8. BOTTLENECK #1 — GLOBAL SEARCH
161: 
162: The robot has no initial pose. This is a GLOBAL localization problem.
163: 
164: Investigate: what dimensions actually need global search, what can be estimated from sensor physics, what can be discretized, eliminated, or refined locally, and whether the warehouse structure allows dimensionality reduction.
165: 
166: Ask: CAN WE REDUCE THE EFFECTIVE SEARCH SPACE BEFORE EXPENSIVE COMPUTATION?
167: 
168: ### 9. BOTTLENECK #2 — REPETITIVE GEOMETRY
169: 
170: The major failure mode may be that multiple map locations produce nearly identical LiDAR observations.
171: 
172: Investigate: how many genuinely ambiguous locations exist, how far apart they are, whether they differ in height/ceiling/orientation, whether camera observations distinguish them.
173: 
174: Do not assume ambiguity is purely an ICP problem. Treat it as an INFORMATION problem.
175: 
176: ### 10. BOTTLENECK #3 — LiDAR REPRESENTATION
177: 
178: A raw point cloud may contain more information than a cheap descriptor. But comparing raw point clouds globally is expensive.
179: 
180: Investigate: BEV, polar projections, height maps, occupancy grids, range images, vertical profiles, multi-height representations, local geometric signatures, learned embeddings, combinations.
181: 
182: Determine: WHICH INFORMATION IS MOST DISCRIMINATIVE PER BYTE AND PER CPU CYCLE?
183: 
184: ### 11. BOTTLENECK #4 — DATABASE SIZE
185: 
186: Synthetic LiDAR rendering is allowed. However dense sampling of position × orientation × height could produce an enormous database.
187: 
188: Investigate map dimensions, required spatial/angular resolution, descriptor size, database size, preprocessing time, lookup time. Determine whether dense/hierarchical/compressed/coarse-to-fine/procedural storage is most appropriate.
189: 
190: ### 12. BOTTLENECK #5 — RETRIEVAL VS REGISTRATION
191: 
192: There is a fundamental distinction between GLOBAL RETRIEVAL and LOCAL POSE REFINEMENT. A registration algorithm can produce a very good alignment to the WRONG repetitive location.
193: 
194: Investigate whether registration should happen before or after retrieval, how many candidates should be refined, what geometric metric, whether ICP is even necessary, how registration failure should be detected.
195: 
196: Do not let a low local registration residual automatically imply correct global localization.
197: 
198: ### 13. BOTTLENECK #6 — 6-DoF
199: 
200: The task requires full 6-DoF. However, warehouse robots may have structural constraints.
201: 
202: Investigate whether the data allows us to infer that roll/pitch are constrained, height lies in a narrow range, yaw is more important.
203: 
204: Do not assume constraints unless supported by actual data. Determine which pose dimensions can safely be reduced.
205: 
206: ### 14. BOTTLENECK #7 — CAMERA COMPUTATION
207: 
208: Vision can potentially solve LiDAR ambiguity. But CPU-only inference is expensive.
209: 
210: Investigate classical vision, line detection, vanishing points, image gradients, structural geometry, local descriptors, lightweight CNN embeddings, feature matching, map-to-image projection, synthetic rendering, hybrid approaches.
211: 
212: For every vision method ask: what information, how expensive, is it robust, does it improve the official score, is it worth its CPU cost.
213: 
214: ### 15. BOTTLENECK #8 — LIDAR/CAMERA FUSION
215: 
216: Investigate fusion strategies: early fusion, candidate-level fusion, late score fusion, geometric consistency, camera-conditioned retrieval, cross-modal embeddings, map-to-camera rendering, probabilistic fusion.
217: 
218: Ask: AT WHAT STAGE SHOULD THE SECOND SENSOR BE INTRODUCED?
219: 
220: A particularly important question is whether the camera should process EVERY POSSIBLE MAP LOCATION or only A SMALL SET OF LiDAR CANDIDATES.
221: 
222: ### 16. BOTTLENECK #9 — VISUAL MAP INFORMATION
223: 
224: The prior map is 3D. The camera observes RGB. Investigate how visual evidence can be obtained from the map (geometry, rendered views, projected LiDAR, synthetic images, geometric image predictions, visual landmarks, structural projections).
225: 
226: Do not assume RGB textures exist in the map if they do not. Do not invent unavailable information.
227: 
228: ### 17. BOTTLENECK #10 — CANDIDATE MANAGEMENT
229: 
230: The system can output up to THREE candidate poses. Investigate when ambiguity should be preserved, how candidate confidence should be estimated, how diversity enforced, whether top-3 improves score.
231: 
232: Do not simply return top 3 numerical scores. Think probabilistically: WHAT DOES THE SYSTEM ACTUALLY BELIEVE ABOUT THE POSE?
233: 
234: ### 18. BOTTLENECK #11 — CONFIDENCE CALIBRATION
235: 
236: Investigate whether confidence should be based on retrieval margin, candidate separation, multimodal agreement, registration residual, uncertainty estimation, empirical calibration.
237: 
238: Avoid overfitting confidence to the 40 development scenarios. Confidence should represent genuine uncertainty.
239: 
240: ### 19. BOTTLENECK #12 — MAP SCALE
241: 
242: The system should scale to substantially larger maps. Investigate asymptotic complexity (offline, online, memory). Explain what happens if the map becomes 2x/10x/100x larger.
243: 
244: A method that compares against every possible pose may fail this requirement even if fast on the dev set.
245: 
246: ### 20. BOTTLENECK #13 — MEMORY
247: 
248: Investigate raw point cloud storage, synthetic scan storage, descriptor storage, feature storage, image model size, indexes, caching. Prefer compact representations. Quantify memory usage.
249: 
250: ### 21. BOTTLENECK #14 — PREPROCESSING
251: 
252: The challenge allows offline preprocessing. Ask WHAT CAN BE COMPUTED ONCE FROM THE MAP? Move expensive deterministic computation offline whenever possible.
253: 
254: ### 22. BOTTLENECK #15 — DEVELOPMENT SET OVERFITTING
255: 
256: There are only 40 development scenarios. The hidden test set is larger and randomized. Scenario IDs shuffled. Ground truth unavailable on hidden data.
257: 
258: Avoid scenario lookup tables, memorized poses, scenario-specific heuristics, thresholds tuned to individual scenarios. Any learned component must generalize.
259: 
260: ### 23. BOTTLENECK #16 — SENSOR CALIBRATION
261: 
262: Explicitly reason about map frame, robot frame, LiDAR frame, camera frame, extrinsic/intrinsic calibration, transform direction, handedness, rotation convention. Determine how calibration should be validated.
263: 
264: ### 24. BOTTLENECK #17 — ROBUSTNESS
265: 
266: Investigate robustness to partial observations, occlusion, sparse points, noise, missing returns, lighting variation, appearance variation, repetitive geometry, small calibration errors, viewpoint differences, discretization, map imperfections.
267: 
268: ### 25. BOTTLENECK #18 — RUNTIME
269: 
270: The baseline is approximately 2.65 sec/scenario on the competition environment. Assume i3/i5-class CPU. Establish a realistic runtime budget (milliseconds per stage). Prefer staying in the same regime unless a significant score improvement justifies cost.
271: 
272: ### 26. IMPORTANT RESEARCH QUESTION: WHAT ACTUALLY CAUSES THE REMAINING 2.5% FAILURES?
273: 
274: This is the single most important question. Use the development ground truth to investigate, for every BL-BBS failure: predicted pose, true pose, distance apart, geometric similarity, whether correct location was among top-k, whether camera could distinguish, whether the problem was translation/rotation/registration/retrieval/ambiguity. Build an actual failure taxonomy.
275: 
276: ### 27. DO NOT OPTIMIZE THE WRONG THING
277: 
278: Traps include: improving ICP residual but not localization, improving descriptor similarity but not pose accuracy, increasing top-k while exploding runtime, adding a CNN that barely helps, overfitting dev, making elegant-but-impractical systems, replacing 97.74 with a worse method, optimizing average runtime while allowing catastrophic worst-case.
279: 
280: Always return to: OFFICIAL SCORE + CPU RUNTIME + MEMORY + GENERALIZATION.
281: 
282: ### 28. DESIGN SPACE
283: 
284: You are explicitly allowed to explore: classical geometry (correlative matching, scan matching, ICP, GICP, NDT, geometric descriptors, occupancy representations), search (hierarchical, coarse-to-fine, spatial indexing, approximate NN, branch-and-bound, candidate pruning), vision (classical CV, image descriptors, lightweight pretrained models, feature matching, structural analysis, vanishing points), multimodal (LiDAR+image retrieval, candidate reranking, geometric projection, cross-modal descriptors, probabilistic fusion), learning (lightweight learned descriptors, metric learning, candidate scoring, uncertainty estimation), synthetic data (rendered LiDAR, rendered map views, synthetic perturbations, offline augmentation).
285: 
286: You are NOT required to use all of these. Select only what survives empirical evaluation.
287: 
288: ### 29. DESIGN PRINCIPLE: INFORMATION PER CPU CYCLE
289: 
290: For every proposed component calculate conceptually: information gained / computational cost. Prefer methods that provide substantial localization information cheaply.
291: 
292: ### 30. DESIGN PRINCIPLE: HIERARCHICAL COMPUTATION
293: 
294: Avoid spending expensive computation on easy cases. Think CHEAP (eliminate impossible) → MODERATE (distinguish plausible) → EXPENSIVE (resolve ambiguity) → VERY EXPENSIVE (refine final few).
295: 
296: ### 31. DESIGN PRINCIPLE: FAIL GRACEFULLY
297: 
298: If the system cannot confidently determine one location, preserve meaningful alternatives rather than hallucinating certainty. Up to three candidate poses are permitted.
299: 
300: ### 32. DESIGN PRINCIPLE: USE THE MAP AS KNOWLEDGE
301: 
302: Ask what structural information can be extracted from the map: corridors, walls, racks, ceilings, vertical structures, distinctive regions, repeated motifs, spatial relationships. The map is the robot's world model.
303: 
304: ### 33. REQUIRED RESEARCH PROCESS
305: 
306: PHASE 1 — Understand. PHASE 2 — Diagnose. PHASE 3 — Generate hypotheses. PHASE 4 — Theoretical filtering. PHASE 5 — Prototype. PHASE 6 — Ablation. PHASE 7 — Optimize. PHASE 8 — Generalization. PHASE 9 — Final system.
307: 
308: ### 34. REQUIRED COMPARISON
309: 
310: For every serious candidate architecture provide: Architecture, Accuracy, Official Score, Hit Rate, Translation Error, Rotation Error, Runtime, Peak Memory, Complexity, Failure Modes.
311: 
312: Compare against BL-BBS: 97.74 score, 97.5% hit rate, 2.65 sec/scenario.
313: 
314: ### 35. REQUIRED ABLATION STUDY
315: 
316: Determine: LiDAR only, camera only, LiDAR+camera, without registration, without visual reranking, without multi-scale search, without the learned component, fewer/more candidates, different database resolutions, different runtime budgets. The goal is to understand WHICH COMPONENT ACTUALLY MATTERS.
317: 
318: ### 36. REQUIRED FINAL RESEARCH OUTPUT
319: 
320: Before implementing the final system, produce a proposed architecture with: problem diagnosis, dominant bottlenecks, why the baseline succeeds, why it fails, proposed solution, alternatives considered, why proposed is preferable, expected complexity/memory/runtime, generalization strategy, failure handling, experimental plan.
321: 
322: ### 37. CRITICAL FREEDOM
323: 
324: You are NOT being instructed to use BBS, ICP, GICP, CNNs, image embeddings, synthetic images, BEV, polar histograms, top-k retrieval, or candidate reranking. These are possibilities, not requirements. If you discover a fundamentally better formulation, use it.
325: 
326: ### 38. FINAL OBJECTIVE
327: 
328: Design the BEST PRACTICAL LOCALIZATION SYSTEM under: maximize official score, subject to CPU-only, i3/i5-class hardware, reasonable memory, offline execution, no manual intervention, scalability, robustness, hidden-test generalization.
329: 
330: The existing BL-BBS baseline scoring 97.74 should be treated as the minimum serious benchmark. The target is: "find the information bottleneck responsible for the remaining localization failures and exploit it as efficiently as possible."
331: 
332: Think deeply before choosing an architecture. You are the researcher. We want you to discover the solution, not merely implement the ideas suggested in this prompt.
333: 
334: ---
335: 
336: ## My Solution (final, after user's four constraints)
337: 
338: **Constraints given:** (1) Track A only; (2) cannot compromise on speed — maintain accuracy while REDUCING compute; (3) don't build yet, ponder; (4) a scalable version is wanted in the solution.
339: 
340: ### 1. What the 2.65 s is actually spent on
341: 
342: Per scenario, `bl_bbs` does:
343: 
344: | stage | work | notes |
345: |---|---|---|
346: | Rasterize map → 5 bands | 8.8M pts × 5 = 45M ops | **recomputed every scenario** (breakthrough #1) |
347: | 5 map FFTs | 5 × O(676k·log) | **recomputed every scenario** |
348: | Yaw loop | **120 yaws × 5 bands × (query FFT + IFFT)** | the real cost, ~80% of runtime |
349: | ICP | 1 crop + `estimate_normals` on a 5 m crop | normals already baked into the map, wasted |
350: 
351: Two things leap out: (a) the map rasterization + FFT is loop-invariant and thrown away, and (b) the yaw loop is 600 FFT-pairs where most of the work is redundant. Both are cuttable with zero accuracy change.
352: 
353: ### 2. Core insight: the alias offset (110 m) exceeds the LiDAR range (70 m)
354: 
355: The two bays in `000014` are 110.2 m apart; the LiDAR sees only 70 m. So the two candidate poses observe nearly disjoint 70-m-radius neighborhoods. The information that distinguishes them is absolutely present in the map — it's just not captured by a 0.25 m / 3° 2D BEV that unions heights and drops normals. This is not an information problem; it's a representation-resolution problem.
356: 
357: Corollary: the camera is not the primary disambiguator. The map is textureless, so camera→map matching is limited to structural edge agreement, and the two bays are structurally identical. (`bl_vpr_rerank` "ties" `bl_bbs` only because it was handed one hypothesis — zero dev evidence the camera helps.) The camera is a cheap tiebreaker of last resort, not a core signal.
358: 
359: ### 3. The architecture (three orthogonal pieces)
360: 
361: **A. Free compute cut — maintain accuracy, reduce compute (~30–40%)**
362: - Hoist map rasterization + map FFT out of the per-scenario loop (removes ~110M redundant ops/scenario).
363: - Merge redundant bands (bands 2 & 3 are bit-identical; floor band demeans to exactly zero) → ~2.5 distinct bands → ~40% fewer FFTs, zero accuracy change (measure-and-confirm).
364: - Use the map's baked-in normals (PCD ships `normal_x/y/z`) instead of recomputing on a 5 m crop inside ICP.
365: 
366: **B. Algorithmic compute cut — the yaw loop is the target**
367: Replace brute-force 120 yaws with coarse-to-fine:
368: 1. Coarse exhaustive stage: 1 m grid, ~12° yaw, ~30 yaws (~80× cheaper), still dense — not sampling.
369: 2. Keep top-M distinct peaks (M ≈ 20, separated by >1 rack pitch).
370: 3. Fine local refinement (0.25 m, 3°) only around each survivor, then ICP.
371: 
372: This is the principled distinction from `bl_ga`/`bl_retrieval_gicp`: those sample poses or summarize descriptors; a dense coarse grid + local refinement still covers the space. The one risk to validate: whether the ceiling's disambiguating structure survives 1 m / 12°.
373: 
374: **C. Scalable core — branch-and-bound over a multi-resolution pyramid**
375: FFT is O(area·log area); a 100× map is ~660× cost. Coarse-to-fine is O(area). The genuinely sub-linear, guarantee-preserving method is Cartographer-style branch-and-bound: precompute a multi-resolution pyramid of demeaned height-band occupancy grids offline; online BnB over (x,y,yaw) with admissible score-upper-bounds returns the same global optimum as exhaustive search while visiting ~1% of cells.
376: 
377: **D. Accuracy on top of the search — top-K + fine-3D disambiguation + hedging**
378: Important: both FFT and BnB return the global argmax, so both would also fail `000014`. The alias fix is orthogonal:
379: 1. Extract top-K distinct peaks (K=3–5) instead of argmax — free.
380: 2. Disambiguate with a fine, 3D, discriminative score: normal-aware GICP and/or fine-resolution ceiling-only re-match (0.05 m) at those K poses only — O(K), map-size independent.
381: 3. Hedge. If top-2 remain near-tied, emit both with margin-derived weights. A 50/50 hedge turns `000014`'s loss 0.70 → 0.35 (+0.87 score) without solving the alias.
382: 
383: ### 4. Complexity / runtime / memory
384: 
385: | stage | time | memory |
386: |---|---|---|
387: | Offline (pyramid + grids) | O(A · levels · bands), once | O(A) grid bytes (~20 MB) + raw map |
388: | Online global search (BnB) | ~sub-linear in A (worst O(A)) | O(pyramid) |
389: | Top-K extraction | free | — |
390: | Disambiguation | O(K) | O(scan) |
391: | Output | O(K) | — |
392: 
393: Raw map 216 MB float64 → 108 MB float32 or downsampled. Single-worker RSS ≈ 1.1 GB → lower with grid cache. Runtime target ~0.5–1.0 s/scenario.
394: 
395: ### 5. Measurements that decide everything (before any build)
396: 
397: 1. `000014` top-K recall: rank/margin of the true pose in the correlation surface (decides if top-K alone fixes the alias).
398: 2. Coarse-resolution recall: does 1 m/12° keep the true pose in top-M across all 40?
399: 3. Fine-3D disambiguation: does normal-aware GICP / fine-ceiling separate the two bays?
400: 4. Camera marginal value: does edge agreement differ between the bays at all?
401: 5. Near-tie prevalence: how often is top-2 margin < 5% (calibrates the hedge trigger)?
402: 
403: ### 6. Recommended final shape
404: 
405: > Offline: multi-resolution demeaned height-band occupancy pyramid (bands merged, normals indexed). Online: coarse-to-fine exhaustive (FFT at small scale, BnB when maps grow) → top-K distinct peaks → fine-3D (normal-aware GICP + fine ceiling) disambiguation → margin-based hedge. Camera only as a cheap top-K tiebreaker, cuttable.
406: 
407: ### Earlier diagnosis (key numbers)
408: 
409: - Loss decomposition: total loss 0.904 over 40 scenarios; `000014` = 0.70 of it; the other 39 average ~0.0052 each (~1.5 cm). **77% of remaining loss is one alias miss.**
410: - The GT is pure SE(2) + z=1.0 m (verified in `scenarios/dev/gt/A.txt`) — the baseline's SE(2) assumption is validated by data, not guessed.
411: - Map: 8,803,272 points, 161.24 × 98.42 × 12.25 m, ships WITH normals.
412: - `bl_bbs` dips to 90.99 on tier T2 → alias risk is real beyond `000014`.

(End of file - total 412 lines)
</content>
```

---

## Assistant (Plan · DeepSeek V4 Pro · 101.7s)

_Thinking:_

I now have a thorough understanding. The user is asking me to design a sensor-fusion approach, first-principles, with the camera providing information LiDAR geometry cannot, and eventually reducing the 120×5 FFT workload. They want ideas only, not implementation.

I'm in plan mode. I should present a well-formed design/plan. Since this is fundamentally an ideas/design question (not a code task), my "plan" is really the design document. I should present it clearly and concisely but with enough depth.

Let me think about the actual substance from first principles.

Key facts I've gathered:
1. BBS = exhaustive SE(2) search via FFT correlation, 120 yaws × 5 bands = 600 FFT pairs, ~87% of runtime.
2. The 5 bands: floor (0-1/12), low rack (1/12-3.5/12), mid rack (3.5/12-6.5/12), upper rack/ceiling (6.5/12-9.5/12), ceiling (9.5/12-1.0). Weights [1,1,1,2,2]. Bands 2&3 bit-identical, floor demeans to zero, roof near-solid.
3. The camera: 1280×800, HFOV 90°, +10° pitch, forward. The map has no texture. So camera→map matching is limited to STRUCTURAL edges (rack corners, trusses, lamp silhouettes, skylights). bl_vpr_rerank does exactly this edge-agreement and "cannot localize alone."
4. The camera does see REAL appearance: signage, posters, floor markings (per AGENTS.md mission statement). But the map is textureless, so those appearance features CANNOT be matched to the map. This is the crux: the camera has appearance info the map lacks, so appearance-based matching is dead on arrival unless we can render appearance. Actually wait — this is the key first-principles point. The mission says "camera (signage, posters, floor markings)" disambiguate. But the prior map is LiDAR-only geometry, no texture. So signage/poster appearance cannot be matched against the map unless there's a secondary appearance map. So the ONLY camera signal matchable to a textureless map is GEOMETRY-projected-into-image (edges, depth discontinuities, occlusion boundaries).

This is the critical insight that reframes everything: the camera's *appearance* content is useless for matching to a geometry-only map; the camera's *geometric* content (which structure is visible from a given pose) is matchable, but it's a subset of what LiDAR already gives you — EXCEPT that:
- The camera sees a DIFFERENT angular resolution and a DIFFERENT viewpoint: it has 1280×800 = 1M pixels over 90°, vs LiDAR 1800×32 = 57.6k points over 360°. The camera has FAR higher angular resolution (1280 px / 90° = 14.2 px/deg vs 1800/360 = 5 samples/deg horizontally; and vertically 800 px over ~63° VFOV ≈ 12.7 px/deg vs 32 beams over 60° = 0.53 beams/deg). So the camera is ~25× denser vertically than LiDAR. This means the camera can resolve fine vertical/structural detail the LiDAR cannot — truss geometry, lamp spacing, sign board edges, small vertical features.
- The camera also sees things LiDAR doesn't: transparency (through windows/skylights — well skylights are holes), retroreflective markers, painted floor lines (appearance), glossy reflections. But again appearance can't be matched to a textureless map.

So the genuine, honest, first-principles statement is:

**The camera's matchable signal is geometric: the camera is a high-resolution forward depth/occlusion sensor constrained by the map. The winning use of the camera is NOT appearance but (a) high-resolution structural projection verification at candidate poses, and (b) — critically — the camera gives you a strong prior on YAW that the LiDAR search currently pays 120 FFT rounds to recover.**

Now, the key insight for REDUCING the 120×5 FFT workload:

The camera image, with its +10° pitch and 90° HFOV, immediately constrains yaw. But how to recover yaw from a single image without matching to the map? Vanishing points. The warehouse has strong manhattan structure: rack rows (parallel lines), floor markings, aisle lines converge to vanishing points. From a single image, the vanishing point of the floor/rack lines gives the camera's yaw relative to the warehouse's dominant axes (roll/pitch known from gravity). This is a CLASSICAL, cheap, map-free yaw prior that doesn't require matching the image to the map.

But wait — the warehouse is rotationally repetitive? No, it's a grid. The dominant axes are the aisle directions. Vanishing points give yaw modulo 90° (or modulo the symmetry of the rack layout — racks run along two orthogonal axes). That reduces yaw to a small number of discrete hypotheses (e.g., 4 orientations × small residual), which then the correlation search can disambiguate. This directly attacks the 120×5 FFT: if yaw is known to within a small set of discrete values + a fine residual, you go from 120 coarse yaw hypotheses to ~4 × (small fine window).

Actually, this is a genuinely valuable idea: **camera-derived yaw prior collapses the yaw dimension of the search**, which is exactly where 87% of runtime goes. And it does so without appearance matching — it uses geometric structure of the IMAGE ITSELF (vanishing points), not the map. It's map-free, so no textureless-map problem.

Second idea for reducing compute: **the camera tells you which aisle/row you're in via a cheap visual-global-descriptor** — but that's the appearance problem again, and it fails. Unless... floor markings. Hmm.

Let me think about what's genuinely available:

1. **Yaw prior from vanishing points (map-free).** Cheap. Collapses 120 yaws → few. This is the single biggest compute lever and it's camera-native.

2. **The camera as a high-resolution verification oracle at candidate poses.** This is the disambiguation role (extends bl_vpr_rerank, but done properly with depth-aware rendering, occlusion, and using the camera's superior vertical resolution to verify ceiling/truss/sign geometry). The problem with bl_vpr_rerank is it's too crude (edge overlap, textureless). A better formulation: render a synthetic depth image / occupancy silhouette from the map at candidate pose, and match against the image using proper geometric reasoning. But this is still the "rerank" role — user says not sufficient alone.

3. **The genuinely novel fusion: the camera and LiDAR observe the SAME geometry, and their agreement is a per-candidate likelihood that is essentially free after LiDAR gives you the pose.** The real value is the DISCRIMINATIVE fine structure. The camera has 25× the vertical resolution of LiDAR. At a candidate pose, project the map's ceiling structure (trusses, lamp grid, HVAC) into the camera and compare against the image's actual edge structure in that specific region. This is "does the map predict what the camera sees," at high resolution. It can disambiguate bays that are LiDAR-identical but differ in fine ceiling geometry — IF the fine ceiling geometry is actually in the map. And breakthrough #6 says the info IS in the map, just not captured at 0.25m resolution.

4. **The critical reframe: don't use the camera to localize; use it to (a) shrink the search, and (b) resolve the final alias by re-scoring only the surviving candidates at high resolution.** The camera should enter TWICE: once at the START (cheap, map-free, to kill yaw + maybe coarse row), and once at the END (expensive, map-aware, only on top-K candidates).

Let me also think about the interaction direction. There's a subtle but powerful symmetry: instead of projecting MAP → CAMERA (rerank), you can project CAMERA → MAP. Take the image edges, back-project them as rays into the map, and check if they land on map structure. This is a "2D-3D line/edge consistency" score. Or better: derive a coarse DEPTH estimate from the image (monocular depth via vertical structure, or just the horizon line + floor plane), and match that against the map's geometry. Actually the strongest cheap camera→map signal is the FLOOR LINE / HORIZON: given known camera height (1.0m) and pitch (+10°), the horizon row in the image is a pure function of yaw-independent stuff, but the *rows of rack bases* projected onto the image floor plane are a function of the camera's pose. Floor markings are appearance though.

Let me consolidate into a coherent design. I want to be genuinely useful and specific, first-principles, with concrete stages, and clearly address the 5 questions.

Design principles I'll commit to:
1. **Camera enters twice: early (map-free, cheap, kills the yaw dimension) and late (map-aware, expensive, only on survivors).** This is the key departure from "retrieval→GICP→rerank."
2. **LiDAR keeps the exhaustive-guarantee search, but the camera shrinks its state space, not its density.** This preserves alias-resistance while cutting the 120×5.
3. **The camera's matchable signal is geometry, not appearance** (map is textureless). Its value is: (a) 25× vertical resolution for fine structure, (b) occlusion/visibility, (c) an independent yaw measurement, (d) a different sensor noise/geometry that correlates differently with map errors.

Specific mechanisms:

**Stage 1 — Map-free visual priors (cheap, single image):**
- Vanishing point detection → yaw modulo rack symmetry (grid → 4 discrete orientations, or 2 for aisles). Reduces 120 yaws → a handful of orientation bins + a fine residual window.
- Horizon line + floor-line structure → sanity bounds on pitch (already known from gravity, but validates).
- Optionally: image "complexity"/brightness → coarse row-type prior (is it a rack aisle vs open area), but weak.

**Stage 2 — LiDAR global search on the reduced space (keep exhaustiveness):**
- With yaw collapsed to ~4-8 discrete orientations (each + small fine window), the FFT count drops ~15-30×: e.g., 8 yaw bins × 5 bands = 40 instead of 600. Then fine yaw only around survivors.
- Optionally coarse-to-fine translation (the breakthroughs already cover this).
- Crucially: this keeps the guarantee within each yaw bin — it's not sampling yaw, it's resolving yaw *from the camera* (an independent measurement), then doing exhaustive translation.

**Stage 3 — Top-K distinct peaks (NMS, ~free).**

**Stage 4 — Camera-as-oracle disambiguation (expensive, O(K)):**
- For each surviving candidate pose, do a *depth-aware, high-resolution* render of the map (using baked normals for visibility/occlusion, and the camera's fine vertical sampling) and score against the image.
- Improvements over bl_vpr_rerank: (a) render depth/occlusion properly (the current z-buffer is 4px buckets); (b) use the camera's vertical resolution to test FINE ceiling/truss/sign geometry that LiDAR blurs; (c) use semantic-agnostic but sharper signals — e.g., match specific vertical edge columns (rack uprights) rather than a global overlap; (d) use the inverse: back-project image lines into map and measure 3D consistency.
- If the image edges genuinely differ between bays (fine ceiling structure present in map), this resolves 000014. If not, hedge.

**Stage 5 — Fine-3D geometric disambiguation (LiDAR, O(K)):**
- Normal-aware GICP + fine-resolution ceiling-only re-match at the K candidates, using baked-in normals (breakthrough #3, #6). This is the primary alias resolver because the info IS in the map. Camera is the secondary/orthogonal vote.

**Stage 6 — Joint likelihood + margin-based hedging:**
- Combine LiDAR correlation score, fine-3D residual, and camera agreement into a per-candidate probability via calibrated weights; emit top-3 with margin-derived weights. This is the multi-modal fusion, properly.

Now let me also think harder about the "reducing compute" second priority, and the "where camera enters" question, and whether the camera can do more to reduce compute beyond yaw.

Additional compute-reduction ideas:
- **Camera gives yaw → kills the largest dimension.** Biggest lever.
- **Camera gives a coarse forward "what's ahead" signature**: the forward 90° wedge is what the camera sees. You could use the image to prune the translation search to poses where the map's forward wedge "looks like" the image — but this is the appearance problem again and it's expensive (per-cell camera scoring is intractable). So NO per-cell camera scoring. The camera is a candidate-level and yaw-level oracle only, never a per-cell filter. This is a crucial design rule to state: **camera work must scale with K (candidates) or O(1), never with the search grid.** Because scoring the camera against 28M cells is impossible on CPU.
- **Coarse-to-fine yaw from camera + fine yaw from correlation**: already covered.
- **The camera lets you drop the fine-yaw FFT pass entirely**: currently BBS does a coarse 3° yaw + a fine 0.5° window (extra ~dozens of FFT rounds). If the camera gives yaw to ~0.5°, you can skip the coarse yaw entirely and go straight to a fine window. This is a direct 120→~9 yaw reduction.

Actually, let me reconsider the vanishing point yaw accuracy. Vanishing point gives yaw to maybe ±0.5-1° in a clean manhattan scene. That's enough to go straight to a fine yaw search window (e.g., ±3° at 0.5° = ~13 yaws), skipping all 120 coarse yaws. Total FFTs: 13 × 5 = 65 vs 600. That's a ~9× cut. Combined with band merging (5→~3), ~40 FFTs. ~15× cheaper. Big.

But there's a subtlety: is the warehouse yaw truly recoverable from vanishing points? The camera has 90° HFOV forward. In an aisle, the rack rows form strong parallel lines converging to a vanishing point straight ahead (or at a consistent lateral position if not centered). In cross-aisles, similar. The dominant structure is manhattan, so there should be 2 orthogonal VP directions. This is a robust classical signal. Risk: the ceiling/floor markings may dominate. But it's worth stating as the hypothesis with a validation step.

Also there's a subtlety about yaw modulo: vanishing points recover the camera's yaw up to a 90° ambiguity (the manhattan grid's 4-fold symmetry), and also possibly a 180° (forward/backward) ambiguity if lines are symmetric. That's fine: 4 discrete orientation bins, each exhaustively searched. The correlation score breaks the residual ambiguity.

Another first-principles camera insight I should include: **the camera provides the FORWARD-only high-resolution view, while LiDAR's ceiling info is 360°.** The camera can see fine ceiling/sign detail *straight ahead* at high resolution, which is precisely where the forward direction's disambiguating information is. The LiDAR's 32 beams hit the ceiling at ~0.5° vertical spacing but each beam is a single ring — so fine truss detail between beams is invisible to LiDAR but visible to camera. This is the concrete "info LiDAR can't see" argument, grounded in the sensor spec.

Let me also address a genuinely novel fusion idea beyond rerank: **mutual-consistency likelihood / cross-modal photometric-structural registration.** At a candidate pose, instead of binary edge overlap, do a *dense* comparison: render a synthetic "edge likelihood" image from the map (depth discontinuities + normal discontinuities projected at camera resolution), and compute a normalized cross-correlation / mutual information with the image gradient field. This is a proper likelihood, not a heuristic overlap, and it naturally uses the camera's resolution. This can be done at K candidates cheaply.

Another: **monocular-to-map depth prior** — use the image + known floor plane (camera height 1m, pitch known) to reconstruct a partial metric 3D "floor/rack plane" hypothesis, and check consistency with map. This is getting deep; maybe mention as optional.

I should also address the "don't assume retrieval→GICP→rerank" instruction explicitly: my design is "camera shrinks yaw → exhaustive LiDAR search over reduced space → top-K → joint fine disambiguation." The camera's PRIMARY role is not reranking but search-space reduction (yaw) plus fine-structure verification. And I explicitly reject per-cell camera scoring.

Now, let me also be honest about the RISKS and where it could fail (this is a design doc, should flag unknowns and validation experiments):
- Vanishing-point yaw robustness on this specific warehouse (lighting, low contrast). Need to measure.
- Does the map's ceiling/truss fine structure actually exist and differ between alias bays? (breakthrough #6 claims yes for LiDAR representation; need to check camera-visible structure).
- Camera edge agreement's discriminative power between bays (the existing bl_vpr_rerank showed "zero dev evidence the camera helps" per deepseek_sol). This is the biggest risk — the camera might simply not help because the map is textureless and the bays are structurally identical at every resolution. I must be honest: the camera's marginal accuracy value is UNPROVEN and must be measured; its PROVEN value is the yaw prior (compute) and possibly zero for accuracy. This honesty is important and the user will appreciate it.

Let me frame the answer around their 5 questions explicitly.

Actually, I realize I should be careful about one thing: the user said "Do not implement it just give ideas." So this is a design/ideas response. I'm in plan mode which is read-only anyway. I should present the design clearly. I don't necessarily need to use the question tool — but the plan-mode guidance says I can ask clarifying questions or offer choices. However, the user has been quite specific. I think the right move is to present the design document directly as my "plan," maybe with a couple of decision points flagged. I won't over-ask.

Let me consider whether to ask a clarifying question. The user gave a very complete prompt with clear priorities. I think I should just deliver the design. I could optionally ask about whether they want me to also produce an implementation plan / experiment list. But they said "give ideas." I'll deliver a comprehensive design and end with a short experiment list + the key risks. That's the deliverable.

Let me now write the response. It should be well-structured, first-principles, concrete to the codebase (referencing the 600 FFT, 5 bands, bl_vpr_rerank's weaknesses, the 110m alias, the textureless map). It should NOT be overly verbose but this is a design task where depth is warranted. I'll aim for a thorough but tight document.

Let me structure:

1. **The two hard truths that shape everything** (map is textureless → camera matchable signal is geometry only; camera's proven vs unproven value split).
2. **First-principles answers to the 5 questions** (where camera enters, how they interact, preserve BBS, reduce FFT, constraints).
3. **The architecture** (6 stages) with the key mechanism: camera-as-yaw-prior + camera-as-oracle.
4. **How this attacks the 120×5 FFT.**
5. **The accuracy argument (000014).**
6. **Risks + the measurements that decide.**

Let me write it. I'll keep it readable, use headers and short bullets. Given it's a design, more than 4 lines is justified (the user explicitly asked for a design/ideas, so detail is requested).

I want to make sure I'm being genuinely novel and not just rehashing sensor-fusion.md. The sensor-fusion.md already says "camera edge agreement + normal residual + top-K + hedge." My additions that go beyond it:

1. **Camera as a MAP-FREE yaw prior via vanishing points** — this is genuinely new and is the biggest compute lever, directly attacking the 120×5 FFT. sensor-fusion.md never mentions yaw recovery from the camera.
2. **The explicit design rule: camera work is O(K) or O(1), never per-cell.** sensor-fusion.md says "camera evaluates K candidates" but doesn't frame it as a hard scaling rule nor use it to reduce the search.
3. **The reframe of the camera's value: geometry-not-appearance, and its concrete advantage (25× vertical resolution) mapped to WHAT it can disambiguate (fine ceiling/truss/sign structure).**
4. **Dense likelihood scoring (rendered edge-likelihood field + image gradient NCC/MI) vs crude binary overlap** — upgrading bl_vpr_rerank's edge score.
5. **Back-projection direction (image→map ray consistency) as an orthogonal check.**
6. **The two-phase camera entry (early+late) with explicit cost scaling.**

I think that's a solid, genuinely-useful design. Let me write it.

I'll write the response directly, no more tool calls needed.

I've now read the full pipeline (`bev.py`, `bl_bbs/run.py`, `bl_vpr_rerank/*`, `icp.py`, `bl_retrieval_gicp`) and your prior design docs. Here is a first-principles fusion design that deliberately does *not* reduce to "retrieval → GICP → camera rerank."

---

## The two hard truths that must shape the design

**T1 — The map is textureless, so the camera's *appearance* is unmatchable.** `prior_map.pcd` is XYZ + normals only. Signage, posters, and floor markings are visible to the camera but have *no counterpart in the map*. Any approach that matches image appearance against the map is dead on arrival. The only camera signal you can ever score against the map is **geometry projected through the camera model**: depth discontinuities, occlusion boundaries, silhouette structure.

**T2 — The camera's value splits into a *proven* part and an *unproven* part.**
- *Proven / safe:* the camera is a cheap **yaw oracle** and a cheap **forward high-resolution structural verifier**. Both are geometric, both CPU-trivial at candidate level.
- *Unproven:* whether the camera actually **disambiguates alias bays**. `bl_vpr_rerank` currently "ties" BBS only because it was handed one hypothesis — there is *zero dev evidence* the camera improves accuracy. `deepseek_sol.md` concluded the same. So the honest design treats camera accuracy as a hypothesis to measure, not an assumption.

The consequence: **the camera's highest-value, lowest-risk job is reducing compute (yaw), not fixing accuracy.** Accuracy fix comes primarily from LiDAR-side fine-3D disambiguation; the camera is the orthogonal second vote.

---

## Where the camera enters: twice, never in the middle

The fatal mistake in "retrieval → GICP → rerank" is that the camera only ever sees a *handful of candidates produced by a weak search*, so it can never rescue a bad global search. The fix is to let the camera influence the **search state space itself**, not just reorder its output.

1. **Early (map-free, O(1), single image):** recover **yaw** from the image's own geometry — vanishing points of the Manhattan rack/aisle structure. This does *not* match the image to the map; it reads the image alone. It collapses the single most expensive search dimension *before* any LiDAR correlation runs.

2. **Late (map-aware, O(K), only on survivors):** for the K surviving pose candidates, do a **high-resolution, depth-aware render of the map** and score it against the image as a *likelihood*, not a binary overlap.

Crucially, the camera **never** enters as a per-cell filter. Scoring the camera against all ~28M placements is intractable on CPU and would reproduce `bl_retrieval_gicp`'s alias-prone failure. This is the design's load-bearing rule:

> **Camera cost scales with K (candidates) or O(1), never with the search grid.**

---

## The mechanism that attacks 120×5 FFT: camera-as-yaw-prior

87% of BBS runtime is `yaw_loop:correlate` (600 query-FFT+IFFT pairs). The single biggest lever is to shrink yaw, and the camera is uniquely placed to do it *for free*:

- The warehouse is a Manhattan grid. Rack rows, aisle lines, and floor markings produce strong parallel lines that converge to vanishing points. With known pitch (+10°) and roll≈0 (gravity), the **vanishing-point direction directly encodes camera yaw relative to the map's dominant axes** — up to the grid's 90° (and possibly 180°) symmetry.
- Result: instead of 120 coarse yaw hypotheses, you get **~4 discrete orientation bins** (the symmetry classes), each with a **small fine residual window** (±3° at 0.5° ≈ 13 yaws).
- The LiDAR correlation then does **exhaustive translation inside each bin** — you are not sampling yaw, you are *measuring* it from an independent sensor and letting LiDAR break the residual symmetry.

FFT count: `4 bins × ~13 fine yaws × 5 bands ≈ 260` worst case; with band-merging (breakthrough #4, 5→~3 discriminative bands) that's **~150**, and the fine-yaw pass BBS currently adds on top (`FINE_YAW_STEP_DEG`) becomes **free** — the camera already gave you sub-degree yaw, so you skip the coarse grid entirely.

The other breakthroughs still stack on top: hoist map rasterization+FFT out of the per-scenario loop (#1), merge redundant bands (#4), and for the scalable version replace the exhaustive translation loop with Cartographer-style branch-and-bound over a precomputed multi-resolution pyramid (guarantee-preserving, visits ~1% of cells). The camera yaw prior is orthogonal to all of these.

---

## The accuracy argument (scenario 000014): the camera is the second vote, not the first

The 110 m alias offset exceeds LiDAR's 70 m range (breakthrough #6), so the discriminative information **is in the map** — it just isn't captured at 0.25 m / 3° 2D BEV. The accuracy pipeline is therefore:

1. **Top-K distinct peaks** (NMS, ~free) instead of argmax.
2. **Fine-3D LiDAR disambiguation** (primary): normal-aware GICP + a fine-resolution (0.05 m) ceiling-only re-match at the K candidates, using the map's **baked-in normals** (breakthrough #3) — this is O(K), map-size independent.
3. **Camera oracle** (secondary/orthogonal): for each candidate, render the map's *fine forward structure* — trusses, lamp grid, HVAC, rack uprights, sign-board edges — at **camera resolution** and score agreement with the image.

The concrete sensor-spec reason the camera can see what LiDAR cannot: the camera is **~25× denser vertically** than the LiDAR in the forward direction (800 px over ~63° VFOV vs 32 beams over 60°). A truss or lamp feature that falls *between* LiDAR rings is invisible to BBS but a crisp edge to the camera. This is the genuine "information LiDAR geometry cannot provide" argument — but it only pays off **if** that fine structure (a) exists in the map and (b) differs between alias bays. That is exactly what must be measured, not assumed.

4. **Hedge.** If the top-2 candidates remain near-tied after both LiDAR-fine and camera votes, emit both with margin-derived weights (a 50/50 hedge already turns 000014's loss 0.70 → 0.35).

---

## Upgrading the camera scoring (beyond bl_vpr_rerank)

`bl_vpr_rerank`'s weakness is a crude global edge-overlap (4px z-buffer, Canny-on-Canny, no geometry). The upgrade:

- **Dense likelihood, not overlap.** Render a synthetic *edge-likelihood field* from the map (depth discontinuities + normal discontinuities, at 1280×800), and score it against the image gradient field via normalized cross-correlation / mutual information. This is a proper likelihood, uses the camera's full resolution, and degrades gracefully.
- **Proper occlusion.** Replace the 4px bucket z-buffer with a correct hidden-surface render using baked normals (back-facing culling + depth test), so a flipped/wrong-bay hypothesis can't fake the same silhouette.
- **Inverse check (image→map).** Back-project the image's strong edges as rays into the map and measure *3D* consistency ("image line lands on map structure"), which is a structurally different failure mode than the map→image direction.
- **Targeted, not global.** Don't score the whole image; score the *regions where fine structure is predicted* (the ceiling band, the forward rack uprights) — the pixels where the camera is provably more informative than LiDAR.

---

## Proposed architecture (one paragraph)

> **Offline:** multi-resolution demeaned height-band occupancy pyramid (bands merged, baked normals indexed). **Online, per scenario:** (1) camera vanishing-point → yaw prior, ~4 orientation bins; (2) exhaustive LiDAR correlation over translation within each bin (FFT now, branch-and-bound when maps scale) — *the exhaustiveness guarantee is preserved, the camera only shrank the yaw dimension*; (3) top-K distinct peaks; (4) fine-3D normal-aware disambiguation (primary) + high-resolution camera-oracle likelihood (orthogonal); (5) joint calibrated likelihood → up to 3 hypotheses with margin-based weights.

---

## Risks and the measurements that decide everything (before any build)

1. **VP yaw robustness** — do vanishing points actually fire on this low-contrast, deliberately flat warehouse? Measure yaw error vs ground truth across the 40 dev scenarios. This decides whether the 120→4 yaw collapse is real.
2. **Camera discriminative power between bays** — the central open question. Measure, on 000014 and the T2 scenarios: does the high-res camera oracle produce a *different and correct* score between the true bay and its alias? If no, the camera's accuracy value is genuinely near zero (as current evidence suggests), and the design honestly keeps it as a cuttable tiebreaker — the compute win (yaw) is what it delivers.
3. **Fine-3D LiDAR disambiguation** — does normal-aware GICP / fine-ceiling re-match separate the two bays (breakthrough #6 says the info is in the map; confirm it's *camera-visible* vs *LiDAR-visible*).
4. **Near-tie prevalence** — how often top-2 margin is <5% (calibrates the hedge trigger without overfitting 40 dev scenarios).

The headline claim: **the camera's first-order contribution is making the LiDAR search ~10–15× cheaper by killing the yaw dimension, not by matching appearance to a textureless map; its second-order contribution (fine-structure alias resolution) is an unproven bonus that must be measured, and is deliberately kept orthogonal so it can be cut without harming the compute win.**

Want me to turn any of the four measurements into a concrete experiment/prototype plan, or sketch the vanishing-point yaw estimator in more detail?

---

