# BL_BBS Elementary Process Profiling Report

Measured by instrumenting the real `bl_bbs` code path (`baselines/common/bev.py` + `baselines/common/icp.py`) and timing each elementary process while the scenario runs through `match_scan_to_map` + `crop_map_near` + `refine_pose`.

**Profile scope:** all 40 dev scenarios (aggregate)
**Peak RSS:** `1101 MB`
**Map load time (amortized):** `4.8179s`
**Total per-scenario compute time:** `367.8024s`

Below is the detailed breakdown of each elementary process:

## Phase 1: Vertical Discretization and Multi-Band BEV Rasterization

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `build_slice_bands` | 1 | `0.0000s` | `0.0000s` |
| `rasterize_slice` | 27800 | `87.7000s` | `0.0032s` |

## Phase 2: Frequency-Domain Cross-Correlation Mechanics

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `precompute_map_fft` | 200 | `1.5914s` | `0.0080s` |
| `correlate_translation_full_precomputed` | 27600 | `250.2397s` | `0.0091s` |

## Phase 3: Sensor-Centric Re-Indexing and Full SE(2) Search

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `rotate_points_2d` | 5520 | `3.5178s` | `0.0006s` |
| `reference_point_scores` | 27600 | `7.2634s` | `0.0003s` |
| `extract_peak_candidates` | 5520 | `0.2881s` | `0.0001s` |

## Phase 4: Local Metric Refinement (Point-to-Plane ICP)

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `crop_map_near` | 40 | `3.9585s` | `0.0990s` |
| `refine_pose` | 40 | `6.1492s` | `0.1537s` |

---


> [!NOTE]
> Top measured costs:
> - `correlate_translation_full_precomputed`: `250.2397s` (68.0% of per-scenario compute)
> - `rasterize_slice`: `87.7000s` (23.8% of per-scenario compute)
> - `reference_point_scores`: `7.2634s` (2.0% of per-scenario compute)
