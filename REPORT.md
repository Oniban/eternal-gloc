# GLoc Challenge — method write-up

We localise a kidnapped robot from one LiDAR sweep against a prior 3D map, with the camera as a
gated second signal. The submitted artefact is **runnable code**: the company substitutes its
own map and scenarios via `--map` / `--scenarios` and runs it.

Superseded development notes are in the git history of `pranay-ansh-tech`.

---

## 1. Method

A single scan is localised by an **exhaustive SE(2) correlative search** followed by ICP.
The map is gravity-aligned and the ground truth is pure SE(2) with a fixed 1.0 m rig height,
which is what licenses dropping roll/pitch.

**Multi-slice BEV correlation.** Points are split into 5 height bands by fixed fractions of
the *map's own* z-extent, rasterised at 0.25 m into binary occupancy grids, and each grid is
demeaned before transformation. The demean is what makes the method work: floor and roof are
near-continuous surfaces occupying ~97–98% of their band, so a raw dot-product correlation is
dominated by trivial floor-matches-floor overlap and drowns out the sparse structure that
actually carries signal. For each candidate yaw the 5 query grids are correlated against 5
precomputed map FFTs in one shot — the map never rotates, so its transform is loop-invariant
(5 transforms, not 600).

**Orientation-pruned yaw search.** A Manhattan building's walls fall into two orthogonal
families. Projecting mid-height points onto a direction and histogramming gives a wall-normal
estimate whose peakiness pins the scan's yaw to within a multiple of 90°, so the sweep needs
**4 yaw hypotheses instead of 120** — 600 → 20 correlations, 3.41× faster, byte-identical
output. Both the map and scan estimates are gated on measured contrast, and any gate failure
falls back to the full sweep, so the worst case costs only the estimate itself.

**Fine-yaw pass.** The 3° coarse grid can sample the true yaw up to 1.5° away, enough for a
near-identical bay 110 m down the aisle to out-score the true one. A second pass re-correlates
on a 0.5° grid in a ±4.5° window around the coarse winner, bracketing any ground truth to
≤0.25° effective resolution.

**Sub-cell translation refinement.** The argmax sits on the 0.25 m resolution lattice, so the
true pose can be half a cell away per axis. The top-2 distinct peaks of the winning yaw's score
grid are re-scored on a 0.1 m lattice within ±0.2 m, yaw fixed. Because the map grid is fixed,
the demeaned patch under the query is constant across offsets, so this is a rasterisation and a
dot product per offset — no second FFT.

**Gated 3D ceiling re-rank.** A binary BEV unions all heights, so two rack rows 5 m apart or a
90°/180° flip are near-identical in it. The ceiling (trusses, lamps, HVAC) is the least
repetitive structure in the map. We build a KD-tree of map ceiling points and score a candidate
by the fraction of the scan's ceiling points landing within 0.25 m of one. The re-rank is
expensive, so it runs only when the incumbent's own alignment is weak; the incumbent is
replaced only when the candidate is far away (>3 m), strongly aligned (≥0.85), and clearly
better (+0.05), so a confident answer is never disturbed.

**ICP.** Point-to-plane ICP refines the winner against a local map crop, initialized at the
1.0 m sensor height. The crop width matters: point-to-plane is only constrained where normals
span orientations, and a 5 m disc in a warehouse is mostly one flat floor, so the solution
slides. An adaptive ladder tests 10/15/20/25 m and takes the first crop whose normals constrain
horizontal translation; the 10 m rung already clears that check on every dev scenario, so it is
what the final system uses. A sweep over 5/7.5/10/15/20/25/30/40 m is monotone in score but cost
grows ≈ r²; **10 m is the knee** (+0.297 score for +2.7% runtime, versus +0.032 for +13% going
to 20 m).

**Camera.** `bl_bbs/run_camera.py` takes the top-2 *distinct* bays rather than the argmax and,
only when those two are near-tied, projects map points into the camera and scores edge
agreement to break the tie or hedge across both. On a confident LiDAR answer it returns exactly
what `run.py` returns.

---

## 2. Results

All numbers below are from the committed pipeline (`c39f104`) and use the official scorer in
`eval/score.py`, so they are reproducible from this repository.

| split | entrypoint | score | SR@fine | failures |
|---|---|---:|---:|---:|
| dev (40, tracked) | `run.py` | 99.80 | 1.000 | 0 |
| dev (40, tracked) | `run_camera.py` | 99.81 | 1.000 | 0 |
| 300, generated — correlative search, no refinement | `run.py` | 90.49 | 0.893 | 32 |
| 300, generated — + gated ceiling re-rank | `run.py` | 94.36 | 0.943 | 17 |
| 300, generated — + frame fix, sub-cell, pruning | `run.py` | **99.07** | **1.000** | **0** |

The shipped baseline scores 97.74 / 0.975 on the same 40 scenario split, so the dev number is
+2.06 over it. The gain is attributable to two changes: the fine-yaw pass lifts 97.74 → 99.51
by removing the 000014 alias miss (a 110 m error worth most of the stock baseline's dev loss),
and the wider ICP crop lifts 99.51 → 99.81 by removing the 000036 residual.

**Read the 40-scenario number with suspicion.** It is optimistic by roughly 9 points: the poses
it samples never land on the repetitive geometry the warehouse is built out of. That is why we
generated the 300-scenario split from the same map at arbitrary poses: the unrefined search
scores 90.49 / 0.893 with 20 aisle aliases displaced by ~5 m rack pitches and 12 cases with 90°
or 180° orientation flips. A full 120-yaw sweep fixes only 2 of those 32 cases, confirming the
failures are geometric ambiguity rather than orientation pruning. The gated ceiling re-rank
lifts the score to 94.36 / 0.943, and the frame fix, sub-cell refinement and orientation pruning
then take it to **99.07 / 1.000**. All 17 failures at the 94.36 stage are recovered, with **no
regressions** on the other 283, and every recovered scenario lands at 0.005–0.110 m.

The decisive change was not the one we expected. It was a **frame bug**: the height bands are
derived from the map's z-extent, but LiDAR returns arrive in the sensor's own frame (sensor at
z = 0, floor at ≈ −1 m). Every return was therefore banded ~1 m too low — the floor fell below
band 0 and was dropped, and the above-rack structure that disambiguates the repeating rows was
filled with the wrong physical returns. Fixed by handing the BEV match a map-frame copy of the
scan (92.56 → 97.34 on the 300 split). The 300-split numbers exist precisely because the
40-scenario split could not see this.

---

## 3. Runtime and memory

The coarse BEV FFT search is **≈41%** of per-scenario runtime, the fine-yaw pass **≈28%**,
sub-cell translation **≈11%**, and adaptive-crop point-to-plane ICP **≈19%** (map preparation is
one-time and amortized). Optimising anything but the search and refinement stages is not worth
the risk.

Already shipped:

- **Real FFT + smooth padding** — `rfft2`/`irfft2` halves the spectrum. The alias-free padding
  length came out prime (709), which silently forces numpy onto Bluestein's algorithm; rounding
  each axis to a 5-smooth length (720) removes that fallback. Together: **10.6 → 3.9 s/scenario**,
  byte-identical output.
- **Loop-invariant map FFTs** — 5 transforms per scenario instead of 600.
- **Orientation pruning** — 600 → 20 correlations (3.41× faster at the search level).
- **Memmap map loader** — Open3D's loader peaks at ~1.10 GB RSS in a fresh process; reading the
  PCD payload directly drops that to ~328 MB (−70%) and is ~12× faster. Per-worker peak is
  ~500 MB, so `--workers 0` on a 16-core box is 7–9 GB — this is the main memory lever.
- **float32** throughout, and the map is loaded once per worker rather than per scenario.

Single-threaded on an 8-core laptop CPU the production pipeline is **≈3.5 s/scenario at 771 MB
peak RSS**, falling to **1.30 s/scenario and 597 MB peak RSS** at 6 workers. Worker scaling is
sub-linear (FFTs are memory-bandwidth bound, so CPU-seconds *rise* with worker count) but poses
are identical at any worker count.

Two honest caveats. Worker count, not algorithm, dominated our wall-clock reporting — an early
laptop measurement of 19.87 s/scenario on 8 threads versus 1.30 s on our run machine is the same
code. And the published 2.65 s/scenario baseline figure is not reproducible from this repo; we
report ours with the worker count attached.

---

## 4. Failures and dead ends

Most of our effort went into things that did not work. These are the ones with evidence.

- **Band re-weighting — dead end.** Once selection is 40/40 on dev there is no selection
  headroom left, and four alternative weightings all landed within noise or worse.
- **Adaptive ICP cropping — honest negative.** We built a crop ladder that grows until the
  crop's normals constrain horizontal translation, and enabled it, but the growth gate never
  fires: across all 40 dev scenarios the 10 m rung's conditioning is 0.172–0.471, so the 10 m
  crop is used and no pose changes. Worse, the 5 m failure it was meant to fix is *not*
  orientation-deficiency — that scenario's 5 m conditioning is higher than its 10 m. It is a
  coarse-init convergence problem, and seeding ICP at ground truth converges to 4.5 mm even at
  5 m. It ships as insurance, but the 10 m crop is what the final system uses.
- **Multi-hypothesis hedging — rejected on arithmetic.** Hedging the known failure caps its loss
  at ~half, but each already-correct near-tie would add ~0.35 loss, so the dev expectation is
  zero or negative — and "hedge only the actually-wrong one" requires knowing the answer, i.e.
  overfitting.
- **ICP-fitness re-ranking — rejected.** It fixes the one failure but flips nine correct
  scenarios.
- **More ICP iterations, multi-start seeds, refining top-3 and picking best — no effect or
  worse.** The BEV score at the refined pose is not a reliable selector; the worst multi-start
  variant scored highest.
- **Ceiling-slice re-weighting — rejected.** The ceiling band votes for the wrong bay in ~14/40
  scenarios.
- **The camera is weakly informative, not decisive.** On the 36 dev pairs where exactly one of
  LiDAR's top-2 bays is correct, edge agreement picks right 64–72% of the time against a 50%
  chance baseline — real signal, but nothing like a solved subproblem. We made the score
  one-sided (a symmetric score charges the true pose for camera-only edges the map cannot
  predict, so it can invert the ranking) for 69.4% → 72.2%; that is one pair out of 36, so we
  do not claim it as a gain. It is inert on dev either way: no dev pair falls below the 2%
  tie gate — the minimum margin is ≈3.4% — so its dev output is byte-identical to the
  LiDAR-only runner.

  Reproduce with `python tools/diag_camera_pairs.py --scenarios scenarios/dev/A --map
  map/prior_map.pcd --gt scenarios/dev/gt/A.txt --workers 6`. It is the check that settled
  this: it asks each scorer to pick the correct bay out of LiDAR's top-2, which is what a
  tie-breaker actually has to do, rather than how it ranks 40 candidates — an earlier
  diagnostic measured the latter and its number was read as evidence of harm. It also shows
  that the depth and dense-render scorers we tried were no better than the shipped one, which
  is why neither is in this branch.

---

## 5. Scaling to substantially larger maps

This is the requirement we are least finished with, and we want to be explicit about it.

Correlation cost is **O(area · log area)**; a 100× map is roughly 660× the cost. The current
design rasterises and FFTs the **whole map per worker**, so a kilometres-long map blows both
runtime and memory. Four things bound it, in increasing order of how much work they are:

1. **Delete redundant bands (analysed, not shipped).** Two of the five bands render
   bit-identical, the floor band demeans to exactly zero, and the roof band is 0.993 occupancy
   — merging or dropping them is a **~40% cut to the dominant cost for zero accuracy change**.
   This is the cheapest significant win available and it is a few lines.
2. **Derive search geometry from the map.** `RESOLUTION_M`, `YAW_STEP_DEG` and
   `query_half_extent_m` are currently fixed; a 0.25 m / 3° grid is too fine for a kilometre of
   aisle and too coarse for a small room.
3. **Bounded search windows.** The fine-yaw pass and the sub-cell refinement are already local.
4. **Map tiling.** We have a design (256 m×256 m tiles with a 75 m halo to match the query
   extent, 5 globally-defined bands shared across tiles, a per-worker RAM budget, and a
   cache keyed on map hash + resolution + band config) that reduces to a global top-K over
   per-tile correlations. It is exact, not approximate: candidates are only dropped when their
   sensor reference point falls outside the tile's owned core. **We have no timings for it** —
   the profile did not complete — so we are not claiming a measured speedup.

A multi-resolution occupancy pyramid with branch-and-bound would make the search sub-linear in
area at the cost of an offline pass, which the end-term briefing rules out (no map is provided
ahead of time), so the on-disk tile cache is the realistic path.

---

## 6. Known limitations for the end-term evaluation

We expect the end-term map to be substituted anonymously at runtime, to be a different and
repetitive warehouse, and to carry features split across modalities. Against that:

- **Constants tuned on the dev map are liabilities.** Rack pitch, block repeat, map extent and
  point count all fed our calibration. `--map` is a runtime argument and map statistics are
  derived from the loaded file, but `CEILING_CANDIDATE_MIN` and `CEILING_INCUMBENT_GATE` were
  calibrated against a narrow gap on one split, which is not a separation that survives a
  different warehouse. **Substituting a relative comparison for the absolute threshold is the
  next thing we would do** (a rival peak that shares the winner's yaw has been refined on the
  same lattice, so the two alignments are directly comparable without a tuned floor).
- **"The ceiling is the disambiguator" is a prior, not a guarantee.** A warehouse without
  overhead structure removes our strongest signal. The re-rank is already gated on measured map
  properties and degrades to the plain BEV answer.
- **The camera is not yet a first-class signal.** It is a tie-breaker that fires only on a
  near-tie, and the end-term briefing says some features will be visible *only* to the camera.
  A tie-breaker cannot recover a pose LiDAR never proposed. Real fusion — camera-scored
  candidate generation, not just candidate selection — is the largest open gap.
- **We have not run on a second map.** Everything here is one warehouse.
- The 300-scenario split is **internally generated** from the dev map, not the official
  held-out set. It is a stress test for repetitive geometry, not a generalisation estimate.
