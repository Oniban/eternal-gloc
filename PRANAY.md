# PRANAY — Change log & design notes for beating `bl_bbs`

Author's summary of every change we made to the Eternal GLoc Challenge codebase, the
reasoning behind each one, the exact files touched, and the measured effect on the dev-split
score. Written on branch `pranays-bs-approach`, all changes committed.

---

## TL;DR

| Commit | Change | Dev headline score | SR@fine | Compute |
|---|---|---|---|---|
| — *(stock baseline)* | Original `bl_bbs` | 97.7411 | 39/40 (0.975) | 10.58 s/scenario |
| `3aaaef3` | Real-FFT + 5-smooth padding speedup | 97.7411 *(identical)* | 39/40 *(identical)* | **3.69 s/scenario (≈2.9× faster)** |
| `f5510de` | Coarse-to-fine yaw refinement | **99.5100** | **40/40 (1.000)** | 4.09 s/scenario (+11%) |
| `2bb2460` | Diagnostic tooling (3 scripts) | — *(no runtime effect)* | — | — |

Net effect on the dev split we can see: **97.74 → 99.51 (+1.77 points), SR@fine 39/40 → 40/40.**
The single remaining miss (scenario `000014`, a 110 m error worth 78% of all baseline loss) is
fixed. Only one scenario (`000036`, a rotation-only 2.43° error) now holds most of the remaining
0.49-point gap to a perfect 100.

> Grading note: under the external weighting we were told applies (≈60% score, 20% reports, 20%
> efficiency), change 1 raises the efficiency leg with zero score cost, and change 2 raises the
> score leg by +1.77 for an 11% efficiency tax — both net-positive trades.

---

## Background: how `bl_bbs` localizes a scan

So the jargon-heavy sections below land, here is the pipeline we are modifying (module
`baselines/common/bev.py`, runner `baselines/bl_bbs/run.py`). `bl_bbs` is **Track A**, single
hypothesis.

1. **Inputs.** A query LiDAR scan (`scenarios/<split>/<id>/lidar.pcd`, a 3-D point cloud) and a
   pre-built **prior map** (`map/prior_map.pcd`, ~8.8 M points covering the whole warehouse).
   The map is shifted so its min-corner sits at `(0,0)`; every pose is expressed in this shifted
   frame and translated back to world coordinates on output.

2. **Slicing / bands.** Points are split into 5 height **bands** (`build_slice_bands`), computed
   as fixed fractions of the map's z-extent: bottom → mid → upper-mid → near-ceiling → ceiling,
   with weights `[1, 1, 1, 2, 2]` (the top two bands, dominated by ceiling / HVAC / lamp
   structure, carry 2× the correlation weight because floor overlap is a near-useless signal).

3. **Rasterization.** Each band's points are binned into a 2-D **occupancy grid** at
   `RESOLUTION_M = 0.25` m — a BEV image where a cell is 1 if any point of that height band
   falls in it, else 0 (`rasterize_slice`).

4. **SE(2) search = yaw × translation exhaustive scan.** The rigid transform a floor robot can
   take is `(x, y, yaw)` — 2 translations and 1 rotation, i.e. the **SE(2)** group. `bl_bbs`
   searches it exhaustively: for each candidate **yaw** on a coarse grid every
   `YAW_STEP_DEG = 3.0`° (120 yaws over 360°), it rotates the scan by that yaw, rasterizes all 5
   bands, and correlates the 5 query grids against the 5 pre-rasterized map grids **at every
   translation in one FFT shot** (`correlate_translation_full_precomputed`). The 5 per-band
   correlation images are combined with the band weights into one score image; the argmax cell
   is the best `(x, y)` for that yaw. The best over all 120 yaws wins.

5. **Refinement.** The coarse winner is handed to **point-to-plane ICP** (`common/icp.py`,
   Open3D): the map is cropped to a 5 m radius around the candidate (`ICP_CROP_RADIUS_M`), and
   ICP aligns raw scan points to the map surface to recover sub-cell / sub-degree precision
   (≈30 iterations, `init_z = SENSOR_HEIGHT_M = 1.0`, the fixed rig height). Output
   `(x, y, yaw)` → submitted as a 3×4 pose with weight 1.0, rank `k=0`.

Everything below changes steps 2/4 (speed) or step 4 (accuracy) of this pipeline.

---

## Change 1 (`3aaaef3`): Real-FFT + 5-smooth padding speedup — "P1 + P2"

**File changed:** `baselines/common/bev.py` (43 insertions, 3 deletions) — the shared correlation
engine. No change to any accuracy parameter; the emitted submission is **byte-identical** to the
stock baseline.

### The problem
The exhaustive search is the whole runtime budget: `120 yaws × 5 slices` = 600 slice-correlations
per scenario, each costing 2 forward FFTs + 1 inverse FFT. At the naive implementation this was
**10.58 s/scenario** (the `140526` run).

### The logic — three independent wins

**P1 — the map FFT is loop-invariant (hoisting).**
Only the *query* rotates across yaw; the *map* never does. The stock code re-transformed each
map slice inside the yaw loop. We precompute each map slice's FFT **once** (5 transforms total,
not 600) with `precompute_map_fft`, then reuse it across every yaw. Cost per yaw drops from 3
transforms to 2.

**P2 — real FFT (`rfft2`/`irfft2`) instead of complex (`fft2`/`ifft2`).**
Both grids are real occupancy images, so their spectra are **conjugate-symmetric**: the negative
frequencies are redundant. `rfft2` stores only half the spectrum, which halves the flops and the
memory of the transforms. (The query is flipped `[::-1, ::-1]` before its FFT — a standard trick
that turns a *convolution* into a *cross-correlation*.)

**P3 — 5-smooth padding kills the Bluestein fallback.**
An FFT is fastest when the transform length factorizes into small primes. The alias-free
correlation length (`map + query − 1` per axis) came out prime-ish (e.g. 709). numpy's FFT then
silently falls back to **Bluestein's algorithm**, which is several times slower per transform.
`_next_smooth` rounds each padded axis up to the nearest **5-smooth** length — an integer with no
prime factor above `{2, 3, 5}` (709 → 720) — adding ~nothing in cells while removing the
Bluestein path entirely.

### Measured effect
| Run | Score | SR@fine | s/scenario |
|---|---|---|---|
| `..._140526` (before) | 97.7411 | 0.975 | 10.582 |
| `..._153458` (after) | 97.7411 | 0.975 | 3.907 |
| `..._165500` (after) | 97.7411 | 0.975 | 3.693 |

≈**2.9× faster** (10.58 → 3.69 s/scenario) at **identical output** (same 97.7411 score, same
39/40 — the diff between the two post runs is run-to-run noise). Because correlation is a
deterministic, *shape*-dependent arithmetic result — not a learned, data-dependent model — this
speedup **cannot overfit the 40 test scenarios**: it is reproducible on any input and changes no
answers.

---

## Change 2 (`f5510de`): Coarse-to-fine yaw refinement — the `000014` fix

**Files changed:**
- `baselines/common/bev.py` — `match_scan_to_map` gains two opt-in keyword params
  (`fine_yaw_step_deg`, `fine_yaw_win_deg`); **default is `None`/off**, so the shared module's
  behaviour is unchanged for every other baseline/caller.
- `baselines/bl_bbs/run.py` — wires the feature on: constants
  `FINE_YAW_STEP_DEG = 0.5`, `FINE_YAW_WIN_DEG = 4.5`, passed through `run_scenario`, and recorded
  in the submission `meta.json`.

### The symptom
Dev `000014` was the **only** miss (SR@fine 0.975). It reported a pose 110 m away from ground
truth in a scene containing two near-identical warehouse bays. Its loss `L = 0.7012` was **78% of
the entire baseline's dev loss** (ΣL over 40 scenarios = 0.9038), so it was the whole game.

### Root-cause hunt (why the fixes that *seem* obvious are wrong)
We ran three controlled ablations (scripts in Change 3) before committing to a fix. All of them
showed the failure is **not** a genuine correlation tie that the occupancy grid can't resolve:

- **Multi-hypothesis hedging** (submit top-K peaks with weights ≤ 1): the true bay is only
  *0.53%* below the wrong peak at coarse resolution, so hedging caps `000014`'s loss at ~half.
  But other scenarios (e.g. `000035`) are in the same near-tie regime and are currently *correct*;
  hedging them would add ~0.35 loss each. Net expectation on the dev split ≈ zero or negative.
  A threshold tuned to "only hedge the one that's actually wrong" is impossible without knowing
  the answer — that is definitionally **overfitting to the 40 scenarios**.
- **Ceiling-slice re-weighting**: give the ceiling band more weight because ceiling structure is
  distinctive. Census across all 40 scenarios: the ceiling band votes for the wrong bay in ~14 of
  them — unreliable.
- **ICP fitness re-ranking** (refine each top-K coarse peak with ICP, pick the max-fitness one):
  would fix `000014` (GT-bay fitness 0.446 vs wrong 0.369) but **flips 9 currently-correct
  scenarios** to wrong answers. Fatal collateral damage.

### The real cause: yaw is discretized coarsely
GT yaw for `000014` is **175.86°**. The 3° coarse grid only samples 177° → the query is
correlated mis-rotated by **1.14°**. At that rotation the *wrong* (110 m distant, near-identical)
bay scores 0.53% higher than the true bay. At fine yaws 175.5–176.0° the true bay scores **~2×**
higher than anything on the coarse grid. In other words: there was never a real ambiguity — the
search just never *sampled* the true yaw. This is a **yaw-sampling artifact** (we used "aliasing"
loosely for this), not a dead-heat.

### The logic — a cheap second search pass
After the coarse argmax, run a **fine pass**: re-correlate the scan (full translation freedom) at
fine yaw steps across a window around the coarse winner and keep whichever of the two passes
scores higher.

- Coarse winner: yaw = 177°, wrong bay. Fine window ±4.5° around it = 172.5°–181.5°, stepping
  0.5°. That window still **covers 175.5–176.0°**, where the true bay dominates → the fine pass
  finds the true pose.
- Translation is *not* locked to the coarse cell — each fine yaw re-correlates over all
  translations — so a yaw error on an already-correct scenario is also silently corrected.
- The coarse centre yaw is skipped in the fine sweep (already evaluated).
- Window `±win = ±(1.5·yaw_step)` and step `0.5°` were chosen so that any GT yaw falling up to
  half a coarse step (1.5°) from a sample is bracketed by a grid at ≤ 0.25° effective resolution.

The cost is `(2·4.5/0.5 − 1) = 17` extra yaws × 5 slices ≈ +15% correlation work, consistent with
the measured +11% wall-clock.

### Measured effect (official repo scorer, dev split, Track A)
| | Before (`f5510de` parent) | After |
|---|---|---|
| Headline score | 97.7411 | **99.5100** |
| Mean loss | 0.02259 | 0.00490 |
| SR@fine / SR@coarse | 0.975 / 0.975 | **1.000 / 1.000** |
| `000014` e_t | 110.2 m | **0.0025 m** |
| `000014` e_r | 0.08° | 0.003° |
| `000014` L | 0.7012 | **0.0009** |
| Compute | 3.69 s/scenario | 4.09 s/scenario (+11%) |

Regressions: **0**. Of the 40 scenarios, 17 shift by ≤ 1.6 cm / ≤ 0.1° (the fine pass correcting
a sub-half-step yaw residual before ICP), and only `000014` moves materially (110 m → 2.5 mm).

Remaining dev loss is now dominated by one scenario: `000036` (e_t 0.175 m, e_r **2.43°**,
`L 0.0978`) — a *passing* fine result whose loss is almost purely rotational. It accounts for
≈ half of the remaining 0.49-point gap to 100 (0.245 of the 0.49). The rest of the gap is spread
across many tiny rotational residuals.

---

## Change 3 (`2bb2460`): Diagnostic tooling

**Files added:** `tools/diag_aliasing.py`, `tools/diag_fine_yaw.py`, `tools/diag_icp_rerank.py`
(no runtime effect; analysis only). They share a faithful re-implementation of the `bl_bbs`
coarse search (`CoarseSearch`) that keeps the *top distinct peaks* (merged across yaws by
position) instead of just the argmax, plus `load_map_and_params` for one-click setup.

| Script | What it tests | Key finding |
|---|---|---|
| `diag_aliasing.py` | Per-scenario peak census + per-slice breakdown at each peak; ceiling-band "vote" at top-2 peaks | True bay is a runner-up peak (0.53% gap) for `000014`; ceiling re-weighting would break ~14 scenarios → rejected |
| `diag_icp_rerank.py` | "Refine top-K coarse peaks by ICP, pick max fitness" over every dev scenario | Fixes `000014` but flips 9 correct scenarios → rejected |
| `diag_fine_yaw.py` | Coarse argmax, then fine-yaw sweep (`argmax_at_yaw`: full re-correlation per fine yaw) | **Coarse-only 39/40; coarse+fine 40/40, 0 regressions** → validated the shipped fix |

---

## How results are measured (the repo's own scoring)

The "raw scoring the repo uses" is `eval/score.py` (formulas in `eval/metrics.py`), not any
external grader. Per scenario:

- **e_t** = norm of the 3-D translation of `T_gt⁻¹ @ T_hat` (metres)
- **e_r** = geodesic angle between the two rotations (degrees)
- **L** (bounded loss) = `0.7·min(e_t / 2 m, 1) + 0.3·min(e_r / 20°, 1)`
- **SR@fine** = `e_t ≤ 0.5 m` **and** `e_r ≤ 5°`; **SR@coarse** = `≤ 2 m` **and** `≤ 10°`
- **score** = `100·(1 − mean(L))` over the 40 scenarios
- Cross-checked against a uniform-random floor in the GT bbox (dev floor: 1.64 → margin +97.87)

`bl_bbs` submits a single hypothesis (weight 1.0, `k=0`); the multi-hypothesis machinery
(≤ 3 hypotheses, weights ≤ 1) exists but is unused by it.

### Reproduce
```bash
# 1. inference (40 scenarios, sequential worker to keep RAM flat)
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/workspace" -w /workspace eternal-gloc-runtime \
  python3.12 baselines/bl_bbs/run.py --scenarios scenarios/dev/A --map map/prior_map.pcd \
  --out submission_bl_bbs_fine.txt --workers 1

# 2. official scoring
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/workspace" -w /workspace eternal-gloc-runtime \
  python3.12 eval/score.py --submission submission_bl_bbs_fine.txt --gt scenarios/dev/gt/A.txt \
  --track A --out-dir results --split dev --method bl_bbs_fineyaw
```

Measured run artifacts live under `results/dev_bl_bbs_*` (pre-fix) and
`results/dev_bl_bbs_fineyaw_*` (post-fix); `submission_bl_bbs*.txt` at the repo root.

### Reproducibility / honesty caveats
- All scores above are on the **dev split**, which we can see. The held-out test split is what
  actually grades us, and we cannot observe it. Every parameter here (0.5° step, 4.5° window)
  was chosen against dev; the yaw-fix in particular is principled (it eliminates a quantization
  gap that exists for *any* scan), which gives us more confidence than a number tuned to `000014`
  alone.
- Compute is CPU-bound inside Docker (linux/amd64 under Rosetta). At `--workers 1` one host core
  is pegged (shows in `top`/btop as the `com.apple.Virtualization` process, ~100% on one core,
  host otherwise ~80% idle); peak RSS ≈ 1.8 GB/worker.

---

## Glossary (keywords / jargon used above)

| Term | Meaning in this project |
|---|---|
| **baseline** | A stock reference method shipped with the repo (here `bl_bbs`) that our changes are measured against |
| **BEV** | Bird's-eye view: a top-down 2-D image of a 3-D point cloud, made by binning points into grid cells |
| **occupancy grid / rasterize** | Turn raw 3-D points into a 2-D grid where a cell = 1 if a point lands there, 0 otherwise |
| **cell / resolution** | A grid square; `0.25` m resolution → each cell is 25 cm |
| **slice / band** | A height window of the point cloud (5 total); each band is rasterized separately |
| **slice weights** | Per-band correlation weighting, `[1,1,1,2,2]` — ceiling-ish bands weighted 2× |
| **ceiling band** | Top-most slice (lamps / HVAC / ceiling surfaces), the distinctive structure used to break ties |
| **SE(2)** | The group of 2-D rigid motions `(x, y, yaw)` a floor robot can take |
| **yaw** | Rotation about the vertical (z) axis, in degrees/radians; the only rotation a floor robot has |
| **pose / 3×4 matrix** | Position + orientation; stored as a 3×4 (or 4×4) homogeneous transform |
| **prior map** | The pre-scanned reference point cloud of the whole facility we localize inside |
| **query / scan** | The current LiDAR measurement we are trying to place on the map |
| **correlation** | Sliding a query image over a map image and summing overlap at every offset; high = good match |
| **convolution vs correlation** | Convolution flips the kernel; flipping the query first makes the FFT product a correlation |
| **FFT** | Fast Fourier Transform: converts a grid to frequency domain so all-offset correlation is one multiply |
| **rfft2 / irfft2** | Real-input 2-D FFT / inverse. Real images have redundant (conjugate-symmetric) spectra → store half → ~half the flops |
| **Bluestein's algorithm** | numpy's slow fallback FFT for awkward (large-prime-factor) lengths; avoided via smooth padding |
| **5-smooth** | An integer with no prime factor above 5 (e.g. 720 = 2⁴·3²·5); FFT-friendly length |
| **padded / padding** | Extra zero cells so the FFT doesn't wrap around (circular correlation); length ≥ map+query−1 |
| **hoisting** | Computing a loop-invariant quantity once, outside the loop (here: 5 map FFTs, not 600) |
| **argmax** | The cell / yaw with the maximum score |
| **SE(2) / exhaustive search** | Trying every yaw and (via FFT) every translation rather than a sparse hypothesis list |
| **coarse-to-fine** | A cheap wide first search, then a second finer search in a window around its winner |
| **coarse grid** | 3° yaw spacing (120 yaws) — cheap but quantizes yaw to ±1.5° |
| **fine pass / fine yaw sweep** | Re-correlating at 0.5° steps over ±4.5° around the coarse winner (the `000014` fix) |
| **yaw-sampling artifact / aliasing** | A miss caused by the yaw grid never sampling the true yaw — not a real score tie |
| **dead-heat** | Two different bays scoring almost equally at the coarse resolution |
| **multi-hypothesis hedging** | Emitting top-K peaks with weights ≤ 1 so the scorer takes a weighted average of losses |
| **weight (hypothesis)** | Confidence share in `[0,1]`; weights across hypotheses must sum to ≤ 1 |
| **primary hypothesis** | The highest-weight hypothesis — defines e_t/e_r and SR success |
| **ICP** | Iterative Closest Point: aligns two point sets by iterating nearest-neighbour + transform |
| **point-to-plane ICP** | ICP variant minimizing distance of points to local surface planes — precise for LiDAR |
| **fitness** | ICP's quality-of-alignment metric (higher = better); used only in the rejected rerank idea |
| **crop radius** | Map points within 5 m of the candidate given to ICP |
| **correspondence** | A matched query-point ↔ map-point pair during ICP |
| **refine** | The post-search ICP step recovering sub-cell / sub-degree precision |
| **map frame vs world frame** | Internally the map is shifted so its min-corner is `(0,0)`; poses add `(x_min, y_min)` back on output |
| **GT / ground truth** | The known correct pose (`scenarios/dev/gt/A.txt`) used to score |
| **e_t / e_r** | Translation error (m) / rotation error (°) of the submitted pose vs GT |
| **L (bounded loss)** | `0.7·min(e_t/2,1) + 0.3·min(e_r/20,1)` — the per-scenario number being minimized |
| **SR@fine / SR@coarse** | Success Rate: fraction passing fine (0.5 m, 5°) or coarse (2 m, 10°) thresholds |
| **score** | `100·(1 − mean L)`; the headline dev/test number |
| **dev split vs test split** | The visible development set (40 scenarios) vs the held-out set that actually grades us |
| **Track A** | The pose-only track (no step-budget term); Track B adds a compute-budget penalty |
| **overfit** | Tuning something to the 40 visible scenarios such that it won't generalize to test |
| **baseline / bl_bbs** | B1: multi-slice 2-D correlative BEV matching + point-to-plane ICP |
| **LiDAR / PCD** | Laser scanner point cloud; stored as `.pcd` files |
| **query_half_extent_m** | Half the side of the square query crop the scan is rasterized into (≤ 75 m, capped to fit small maps) |
| **RoCo / Docker / Rosetta** | The runtime: linux/amd64 container on Apple Silicon via the `com.apple.Virtualization` VM |
