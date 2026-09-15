# Bounded-RAM Exact Map Tiling

  ## Summary

  Replace full-map Open3D loading and global FFTs with an on-disk tiled BEV cache. Keep BBS’s exhaustive candidate coverage: every valid map
  translation is scored exactly once, then reduced to one global best pose. Use 256 m × 256 m owned tiles with a fixed 75 m halo, five globally
  defined height bands, and a fixed per-worker memory budget.

  The requested full profile could not complete in this sandbox after map orientation initialization, so record it as an environment limitation
  and rerun it in the project Docker/host environment.

  ## Implementation changes

  - Add an offline cache-builder that streams the binary PCD in blocks (rather than loading all 8.8M points), derives global bounds/bands, and
    writes:
      - compact per-band occupancy grids for each core tile plus halo;
      - tile metadata with map hash, origin, resolution, bands, core/halo bounds;
      - per-tile raw points for later ICP cropping.

  - Add a tiled matcher interface accepting --map-cache, --tile-size-m 256, --ram-budget-mb, and optional --build-cache. Cache validity must
    require matching map hash, resolution, band configuration, tile size, and halo.

  - For each yaw, rasterize and FFT the scan once per band. Process map tiles sequentially or through a bounded LRU:
      - load one tile’s static spectra (or compute them from its occupancy cache if spectra are not persisted);
      - correlate against the halo-expanded grid;
      - retain only score cells whose sensor-reference point lies in that tile’s owned core;
      - update a global top-K reducer with absolute map coordinates.

  - Preserve baseline behavior: global bands and resolution remain unchanged; coarse search covers every translation/yaw; fine yaw and ICP run
    only after the global coarse winner. ICP reads only tiles intersecting its 10 m crop radius.

  - Keep one map-cache reader per worker and enforce the RAM budget through tile-at-a-time processing. Increase worker count only when workers ×
    per-worker budget fits available RAM.

  ## Evaluation and integrity

  - The evaluator loads GT and submission text, enforces up to three hypotheses and weights totaling at most one, then calculates weighted
    translation/rotation loss. Missing confidence mass is charged maximum loss.

  - The submission metadata’s runtime/RSS is informational and self-declared, not part of headline scoring. Report measurements honestly and
    reproduce them with /usr/bin/time -v.

  - Do not rely on parser quirks or evaluator differences: hidden evaluation may harden validation, and bypassing the intended localization task
    violates the challenge rules.

  ## Test plan

  - Assert tiled scores match monolithic BBS scores and argmax coordinates on the current map for representative yaws and all 40 dev scenarios.
  - Add boundary tests where the winning reference cell lies on every tile edge/corner; verify it is scored once and has all required halo
    context.

  - Verify cache invalidation for changed map, resolution, bands, tile size, and halo.
  - Benchmark monolithic vs tiled matching at one worker and several safe worker counts: wall time, peak RSS, cache size, cache-build time,
    score, SR@fine, and per-scenario agreement.

  - Stress-test with synthetic maps larger than RAM while holding peak memory below the configured budget.

  ## Assumptions

  - The challenge map remains binary PCD, as the current map header indicates.
  - 75 m is the fixed search halo because it matches the baseline query extent; tiles own only sensor-reference cells, while halos provide scan
    context.

  - Exact candidate coverage is prioritized over approximate retrieval; disk/cache cost is acceptable to prevent RAM growth with map size.
