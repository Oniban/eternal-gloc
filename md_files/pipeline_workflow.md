# Pipeline Workflow — How `bl_bbs` Gets Its Runtime

Nitty-gritty breakdown of the current `bl_bbs` pipeline (the 97.74-score
baseline), with exact measured numbers, plus what we can and can't say about
the 2.65 s/scenario runtime and the hardware that produced it.

---

## 1. The full pipeline, stage by stage

### Setup — once per run (parent process)

`bl_bbs/run.py:88-99`:

1. **Load the map**: `prior_map.pcd` is 8,803,272 points, binary, 6 fields
   (`x y z normal_x normal_y normal_z`). `np.asarray(pcd.points)` drops the
   normals → a `float64` array of shape `(8803272, 3)` = **211 MB**.
2. **Measure extent** (exact parse of the shipped map): x ∈ [−0.017, 161.22],
   y ∈ [−0.39, 98.02], z ∈ [−0.06, 12.19] → **161.24 × 98.42 × 12.25 m**.
3. **Shift to origin**: `map_points -= [x_min, y_min, 0]` so the min corner is (0,0).
4. **Build 5 height bands** (`build_slice_bands`), z-fractions
   `[0,1/12],[1/12,3.5/12],[3.5/12,6.5/12],[6.5/12,9.5/12],[9.5/12,1]`,
   weights `[1,1,1,2,2]`. Measured point counts:

| band | z range | % of map | role |
|---|---|---|---|
| 0 | −0.06…0.96 m | 24.1% | floor slab |
| 1 | 0.96…3.51 m | 19.3% | lower rack |
| 2 | 3.51…6.57 m | 7.8% | upper rack |
| 3 | 6.57…9.63 m | **3.1%** | above-rack truss/lamp/HVAC ← the disambiguator, weight 2 |
| 4 | 9.63…12.19 m | 45.6% | roof deck, weight 2 (near-solid → demeans away) |

5. **Query half-extent**: `min(75, min(161.24,98.42)/2.5) = 39.37 m` — the scan
   only "sees" a 78.7 m square window centered on the sensor.

### Per-worker init (`_init_worker`, run.py:62-67)

Each worker **re-reads and re-shifts the map into its own address space**
(spawn context — forking after Open3D's thread pools deadlocks). This is the
RAM multiplier.

### Per scenario (`run_scenario` → `match_scan_to_map`)

1. **Read the scan**: 57,403 points (32 beams × 1800 azimuth samples, minus
   out-of-range returns).
2. **Rasterize the map into 5 occupancy grids** (`bev.py:120`): for each band,
   bucket points into a **645×394** cell grid at 0.25 m (`np.add.at`, clamp to
   1.0 = binary occupancy). **Re-run for every scenario** — 8.8M pts × 5 bands
   = 45M ops wasted per scenario.
3. **Precompute the 5 map FFTs** (`bev.py:133`): demean each grid
   (`grid − grid.mean()`), then `fft2(..., s=(645+315, 394+315))` = a
   **960×709 complex128** array. Also re-run every scenario.
4. **The yaw loop — 120 iterations** (`bev.py:135-153`), step 3°:
   - Rotate the 57k scan points by the yaw.
   - Per band: rasterize the rotated scan into a **315×315** query grid
     centered at the sensor; `fft2(query[::-1,::-1], s=(960,709))`;
     complex-multiply by the precomputed map FFT; `ifft2(...).real`;
     `reference_point_scores` re-indexes the result into the 645×394 map grid.
   - `combined = Σ w·slice_scores`; `argmax` → best (x,y) for this yaw; keep
     the global best.
5. **ICP refinement** (`icp.py:11-45`): crop map to 5 m around the best (x,y),
   **recompute normals on the crop** (radius 0.5, max_nn 30 — even though the
   map already ships normals), then Open3D point-to-plane ICP from `z=1.0`,
   0.3 m max correspondence, 30 iterations. Extracts `(x, y, yaw)` and
   **discards z/roll/pitch**.
6. **Output**: undo the shift (`x+x_min, y+y_min`), build `T_map_base` =
   SE(2) + z=1.0, write with weight 1.0.

## 2. The FFT trick — why it's so fast

Cross-correlating two grids at every translation is O(N²) placements naively.
The FFT computes **all translations at once** in O(N log N):
`corr = ifft2( fft2(map) · fft2(query_flipped) )`. One FFT prices the entire
645×394 translation grid (all 254k placements) in a single shot. That's why
120 yaws × 254k cells = ~30.5M placements are scored faster than `bl_ga`'s
12,300 sampled poses.

## 3. Demeaning — the accuracy secret

`map_grid − mean` before FFT means an **empty cell scores negative** and a
near-solid surface (floor 24%, roof 46%) cancels to ~zero. Without this,
floor-matches-floor would swamp the score. This is what lets the 3.1%
above-rack band actually drive the answer.

## 4. The workers, and the 2.65 s number

**Workers mechanics** (`run.py:105-119`): `--workers 0` = `os.cpu_count()`
(the default, and what the docs' reproduction command uses).
`pool.map(_run_one, scenario_ids)` splits the **40 scenarios** across W
processes — each worker does one scenario fully, sequentially, then grabs the
next. Parallelism is *across* scenarios only; a single scenario is
single-threaded (numpy pocketfft is single-threaded).

**What hardware produced 2.65 s/scenario? It is not documented.** The only
hardware anywhere in the repo is "an otherwise idle **16-core** host" (in the
`bl_ga` re-measurement note, `BASELINES.md:104`), and the table explicitly
says the 2.65 s came "from the original baseline run on **different
hardware** and is not re-measured here." So:

- **Certain**: default `--workers 0` (all cores); "sec/scenario" =
  `runtime_sec_total / 40`, i.e. **wall-clock throughput**, which scales with
  core count.
- **Strongly inferred**: run with all cores on a many-core (likely 16-core)
  machine.
- **Reproduced on our hardware**: `submission.txt.meta.json` (a run already
  done on the 8-core Ryzen 7 4700U) shows `--workers 1` took **794.96 s total
  = 19.87 s/scenario**, peak RSS **1708 MB**. The per-scenario work is
  genuinely single-threaded (`cpu_sec_total` 792 s ≈ wall-clock 795 s).

So 2.65 s is *not* reproducible on this laptop and its exact conditions
(clock, core count, numpy build) are undocumented — worth flagging in the
write-up. The gap between 19.87 s (our laptop, 1 worker) and 2.65 s (their
box, N workers) is dominated by **core count / throughput**, not by any
algorithmic difference.

## 5. Where the waste is (the levers we already found)

Per-scenario single-threaded budget:

| cost | per scenario | reducible? |
|---|---|---|
| 5 map rasterizations (8.8M pts × 5) | ~45M ops | **yes — hoist to worker init** (loop-invariant) |
| 5 map FFTs (960×709) | ~65M ops | **yes — hoist** |
| 120 yaws × 5 bands × (query FFT + IFFT + mul) | 1200 transforms of ~680k | **yes — coarse-to-fine yaw** |
| 120 rotations + 600 query rasterizations | ~ | yes |
| ICP normal recompute (5 m crop) | wasteful | **yes — use baked-in map normals** |

The first two are free wins (already logged in `breakthroughs.md`); the yaw
loop is the real target for both speed and the scalable version.

## 6. Key measured constants (for the next session)

```
map points      8,803,272  (float64, 6 fields: x y z + normals)
map extent      161.24 × 98.42 × 12.25 m
grid (0.25 m)   645 × 394 = 254,130 cells
yaw step        3° → 120 yaws
query half ext  39.37 m → query grid 315×315
FFT pad size    960 × 709 complex128 (per band)
total placements ~30.5M (645×394×120)
scan points     57,403 (32 beams × 1800 samples)
band weights    [1,1,1,2,2]
band point %    [24.1, 19.3, 7.8, 3.1, 45.6]
published       97.74 score / 0.975 SR / 2.65 s/scenario (undocumented HW)
our laptop      19.87 s/scenario @ --workers 1, 1708 MB peak RSS
```
