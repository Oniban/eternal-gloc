# Breakthroughs

Non-obvious findings that meaningfully improve accuracy, runtime, or
memory. Each entry: the problem, why it matters, and the concrete
implementation steps.

---

## 1. `bl_bbs` re-rasterizes and re-FFTs the full map on every scenario (40× redundant)

**Problem.** In `baselines/bl_bbs`, `_init_worker` loads the 9M-point map
once per worker and stores it in `_CTX["map_points"]` — good. But each
scenario then calls `match_scan_to_map` (`baselines/common/bev.py:112`),
which *inside the function* re-rasterizes the full map into 5 height-band
occupancy grids (`bev.py:120`) and recomputes the 5 map FFTs
(`bev.py:133`) — work that is 100% invariant across scenarios and across
yaws. With 40 dev scenarios that is ~40× redundant rasterization
(~1.8 billion point-band checks total) plus 40× redundant FFTs.

**Why it matters.** The map never changes, so this is pure wasted CPU that
scales with `n_scenarios`. Hoisting it turns rasterization+FFT from "once
per scenario" to "once per worker". Free speedup, zero accuracy change.
This is the real bottleneck on the dev set, not the disk read.

**Implementation.**
1. In `run.py`, add a helper that builds the 5 map grids + their FFTs from
   `map_points`, `length`, `width`, `slice_bands`, `resolution`,
   `query_half_extent_m` (the `qn = ceil(2*query_half_extent/resolution)`
   pad size).
2. Call it in `_init_worker` and store the results in `_CTX` (e.g.
   `map_ffts`, `map_grids`, `qn`) instead of recomputing in
   `match_scan_to_map`.
3. Thread those through `run_scenario` → `match_scan_to_map`, replacing
   `bev.py:120-133` with the precomputed values.
4. Optional further step: persist the 5 grids to a `.npz` cache so future
   runs skip the 9M-point rasterization entirely (load 5 small float32
   grids instead of 216 MB of points).

---

## 2. Default `--workers 0` blows up RAM: one full map copy per core

**Problem.** `bl_bbs/run.py:105` sets `workers = os.cpu_count()` when
`--workers` is 0 (the default). Each worker is a *spawned* process that
re-reads the full ~9M-point map into its own address space (spawn is
required — forking after Open3D has spawned thread pools deadlocks, see
`run.py:48-58`). Per worker that's ~216 MB of float64 points + ~50 MB of
complex128 FFTs + Python/Open3D overhead ≈ **~500 MB peak**. So total RSS
≈ `cores × ~500 MB`: ~3.5 GB on 8 cores, ~10 GB on a 16–24 core machine.

**Why it matters.** This is the entire explanation for the "~10 GB RAM"
report, and it is what will OOM on a constrained box (7 GB machine → must
use 1–2 workers). It also reveals the real memory cost is the point cloud
copy, not the FFTs.

**Implementation.**
1. Pass `--workers 1` (or 2) to keep peak RSS ≈ 1.1–2 GB. Parallelism is
   at *scenario* granularity, so fewer workers only affects wall-clock,
   never accuracy.
2. For a real fix, load the map once and share it across workers (a
   `multiprocessing.shared_memory` buffer or a `RawArray` of the 9M×3
   float64 array), or downsample the map before rasterization (occupancy
   is binary, so a 2M-point map barely changes the grids and cuts the
   shared footprint ~4×).

---

## 3. The map ships precomputed normals that `bl_bbs` throws away

**Problem.** `prior_map.pcd` has 6 fields — `x y z normal_x normal_y
normal_z` (verified from the PCD header). `np.asarray(pcd.points)` drops
the normals, and `common/icp.py:29` then *recomputes* them on a 5 m crop
via `estimate_normals(radius=0.5, max_nn=30)` for every scenario. Baked-in
normals (computed on the full dense map) are both free and higher quality
than crop-local normals.

**Why it matters.** (1) Removes a per-scenario `estimate_normals` call. (2)
Unlocks a real 3D geometric signal (normal-aware GICP / point-to-plane with
surface orientation) that the 2D BEV correlation completely discards — a
candidate disambiguation signal for the alias failure.

**Implementation.** Read the PCD with a parser that keeps the normal fields
(or use Open3D's `pcd.normals`), thread normals into `refine_pose`, and
skip `estimate_normals`. Use them for a normal-aware (GICP-style) residual
when comparing top-K alias candidates.

---

## 4. Two of the five height bands are redundant (free ~40% FFT cut)

**Problem.** `docs/BASELINES.md` notes bands 2 and 3 (the rack bands) render
bit-identical, because BEV occupancy is a *union* over a band's height range
and one full rack beam covers its row's whole plan footprint. The floor band
demeans to exactly zero (fully occupied) and the roof band is near-solid
(0.993 occupancy) so it contributes almost nothing after demeaning.

**Why it matters.** Effective discriminative signal lives in ~2–3 bands, not
5. Merging identical/near-zero bands cuts the FFT count (the dominant yaw-loop
cost) by ~40% with zero accuracy change.

**Implementation.** Measure band-grid bit-identity on the real map; merge
bit-identical bands and/or drop the demeaned-to-zero floor band, adjusting
`slice_weights` accordingly. Validate score is unchanged on the dev set.

---

## 5. The published "2.65 s/scenario" is wall-clock throughput, not single-thread time

**Problem.** `sec/scenario` = `runtime_sec_total / 40`, and the default is
`--workers 0` = all cores. The table's hardware is undocumented (only "an
otherwise idle 16-core host" appears elsewhere, and the table itself says
"different hardware"). A real run on the 8-core Ryzen 7 4700U with
`--workers 1` took **19.87 s/scenario** (794.96 s / 40), peak RSS 1708 MB.

**Why it matters.** (1) Don't chase "2.65 s" as a per-scenario CPU budget —
it's a throughput number that scales with core count. (2) The honest per-
scenario single-thread cost is ~20 s on a 2 GHz laptop; the free
optimizations (#1, #3, #4) plus coarse-to-fine yaw are what actually reduce
compute. (3) Worth flagging the undocumented hardware in the write-up.

---

## 6. The alias offset (110 m) exceeds the LiDAR range (70 m) — the info is in the map

**Problem.** `000014`'s alias is 110.2 m along the aisle; the LiDAR sees
only 70 m. The two bays therefore observe *nearly disjoint* 70-m-radius
neighborhoods. The discriminative info IS present in the map — it just isn't
captured by a 0.25 m / 3° 2D BEV that unions heights and drops normals.

**Why it matters.** This reframes the whole accuracy problem: it is a
**representation-resolution** problem, not an information-loss problem, and
not something the camera (which sees a textureless map) is needed to solve.
A fine-resolution / normal-aware re-match at the top-K candidates should
separate the bays.

**Implementation.** Extract top-K distinct correlation peaks (not just
argmax); disambiguate them with (a) a fine-resolution ceiling-only re-match
(0.05 m) and/or (b) normal-aware GICP; if the top-2 remain near-tied, submit
both with margin-derived weights (a 50/50 hedge cuts `000014`'s loss
0.70 → 0.35, +0.87 score, even without resolving the alias).

---

## 7. The map-load transient — not the point arrays — dominates peak RSS

**Problem.** The prior map is a 202 MB binary PCD (8.8 M points, six
float32 fields). `o3d.io.read_point_cloud` builds Open3D's own point and
normal containers before returning, peaking at **~1.10 GB RSS** in a fresh
process (`.astype(np.float32)` after the fact changes nothing — the spike is
already spent). With `--workers 3` every spawned worker pays it again, so
system memory scales with worker count even though the file is only 202 MB.
Float64→float32 on the arrays is correct but secondary: it only shrinks the
steady-state footprint, not this transient.

**Why it matters.** Peak RSS, not throughput, is what OOMs a larger eval set
or a bigger map at scale. A memmap-based loader drops the fresh-process load
peak **1102 MB → 328 MB (−70%)**, is **~12× faster** (0.26 s vs 3.15 s),
returns bit-identical xyz, and lets all workers share one page-cached
mapping instead of each holding a private 211 MB copy.

**Implementation.**
1. `baselines/common/pcd.py: load_xyz_f32` — parse the PCD header, then
   `np.memmap` the binary payload with a structured dtype and copy the x/y/z
   fields into a contiguous `(N, 3)` float32 array. Falls back to Open3D for
   ascii/unknown layouts.
2. In `run.py` / `run_camera.py`, load the map through it and shift with a
   float32 origin (`dtype=np.float32`); drop the now-unused `o3d` map handle.
  3. Measured on the 40 dev scenarios (Ryzen 7 4700U): workers=1 peak RSS
     **1722 → 738 MB**, workers=3 **1103 → 599 MB**; score unchanged
     (99.807, SR@fine 1.0), max per-scenario translation delta **5.4 µm**.

---

## 8. Observability-adaptive ICP crop: implemented, tested, but inert on dev (honest negative)

**Problem.** `ICP_CROP_RADIUS_M = 10.0` was chosen from a dev sweep (score is
monotone 5 m → 40 m, 99.510 → 99.857, at ≈ r² cost). A fixed constant is the
overfit hazard; the hypothesis was that the crop should grow only when its
geometry fails to constrain the fit.

**Implementation.** `baselines/common/icp.py` now has `adaptive_refine_pose`,
which walks a radius ladder `(10, 15, 20, 25) m`, estimates the crop's normals
once, and advances only while a scale-free **horizontal-translation
conditioning** `lambda_min/lambda_max` of `G = sum n_xy n_xy^T` is below
`ICP_CROP_COND_TAU = 0.05`. `run.py` gained `--no-adaptive-crop` and
`--icp-cond-tau`; the chosen radius per scenario is logged in `meta.json`.
`tools/diag_crop_conditioning.py` reports the conditioning of every dev crop at
every ladder radius, and `baselines/common/test_icp.py` (8 tests) pins the
degenerate-vs-structured behaviour on synthetic plane/wall geometry.

**Measured finding — the metric does not do what was hoped.**
1. Across all 40 dev scenarios the 10 m crop's conditioning is **0.172–0.471**
   (mean ~0.31): a warehouse crop always contains racks/walls at more than one
   orientation. The 0.05 gate therefore **never fires** — adaptive output is
   byte-identical to fixed-10 m (0/40 poses differ), score 99.807 both ways.
2. The known 5 m failure (`000036`, ICP slides 0.175 m) is **not** an
   orientation-deficiency: its 5 m crop conditioning is 0.313, *higher* than at
   10 m (0.190). It is a **coarse-init convergence** problem, which a static
   normal-conditioning measure cannot see. Confirmed by prototyping: ICP seeded
   at the ground-truth pose gives 0.0045 m even at 5 m, so the slide only happens
   from the coarse start.
3. Wide crops with a fixed **point budget** (voxel-downsampled 20/40 m) were
   tested as a cost-neutral way to get the wide-baseline benefit; they are
   **less** accurate (e.g. `000000` e_t 0.0020 → 0.0067 at 20 m voxel 0.15),
   because point density, not only angular diversity, drives point-to-plane
   precision.

**Consequence.** The adaptive machinery is kept as conservative insurance: it
only ever expands *from* 10 m (larger was never worse on dev) and only for a
crop that is essentially one flat surface, which does not occur in this
rack-filled warehouse. It changes nothing on dev and adds no risk there; its
value on unseen open-floor geometry is plausible but unproven. The shipped
refinement remains the fixed 10 m crop.

**`run_camera.py` cost (measured, dev, workers 3).** With the camera tie-breaker
inert on all 40 scenarios (every margin ≥ 2%, all output 1 hypothesis), the
multi-hypothesis path still costs **114.2 s / 2.85 s per scenario vs 84.6 s /
2.11 s** for `run.py` — **+35% wall, +~37% CPU-seconds** — and the second
(unshifted) map copy raises parent peak RSS from **634 MB → 752 MB**
(`meta.json`'s own `peak_rss_mb` reads 598 → 613 MB). This is the price of
top-K + two ICP refinements + `original_map` before the camera is ever
consulted.


---

## 9. Ceiling-alignment candidate re-ranking — the dev score was not the real score

**Problem.** A 300-scenario set generated from the prior map at arbitrary poses
(`latest_scenarios`, exact GT) scores **90.49 / SR@fine 0.893** with the shipped
pipeline, not 99.81. The 32 failures are not refinement error:
- **20 aisle aliases** — yaw correct, pose displaced purely along the aisle in
  **~5 m rack-row pitches** (3.8, 5.1 x14, 7.8, 10.2, 11.4, 15.3 m);
- **12 yaw flips** — 90 or 180 deg off.
A full 120-yaw sweep fixes only **2/32**, so these are genuine geometric
aliases, not an orientation-pruning artifact. The 40 dev poses simply never hit
them: dev was optimistic by ~9 points.

**Root cause.** The coarse search unions all heights into a **binary 0.25 m
grid**. Two rack rows 5 m apart (`d`), or a pose and its 180-deg counterpart,
produce nearly the same union, so the BEV argmax is a coin flip. The ceiling
(trusses/lamps/HVAC/skylights) is far less repetitive, but its 3D detail is
exactly what the binary union discards.

**Method (`baselines/common/ambiguity.py`).** Build a KD-tree of the map's
ceiling points (top height band, voxel-downsampled to 0.1 m, once per worker).
Score a candidate pose by the fraction of the scan's ceiling points landing
within **0.25 m** of a map ceiling point — a scan-to-map consistency measure,
not a learned/hand-tuned rule. On the 32 failures this ranks the true candidate
**#1 in 24/26** cases where it is among the deep coarse peaks (per-yaw 25,
top 80), vs **2/26** for the coarse score. A candidate is accepted only when its
alignment clears 0.90 **and** beats the incumbent by >= 0.05; the ICP step then
refines it. `run.py --no-ambiguity` restores the old behaviour; overrides are
logged in `meta.json`.

**Measured (300 generated scenarios, `--workers 4`).**
| branch | score | SR@fine | s/scenario | RSS |
|---|---|---|---|---|
| `ansh-tries-ansh+pranay` (no re-rank) | 90.49 | 0.893 | 1.46 | 598 MB |
| `pranay-ansh-tech` + ceiling re-rank | **94.36** | **0.943** | 2.16 | 598 MB |

21 scenarios fixed, 6 regressed, 17 still fail (all of them camera-shaped —
see below). Cost ~ +0.7 s/scenario for the re-rank (deep peak extraction + KD
queries), no RSS change.

**Why some still fail / camera.** The remaining 17 are cases where (a) the true
pose is not even a deep coarse peak (`000040`, `000178`, `000298`), or (b) the
ceiling itself repeats at the flipped/aliased pose so the LiDAR-only signal
prefers the wrong one. Both are what the camera's floor markings and signage are
for. But every `camera.png` in this generated set is **pure black** (std 0), so
the camera path cannot be evaluated on it — a non-black camera set is required.
