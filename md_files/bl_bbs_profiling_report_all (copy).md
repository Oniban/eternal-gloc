# BL_BBS Elementary Process Profiling Report

Measured by instrumenting the real `bl_bbs` code path (`baselines/common/bev.py` + `baselines/common/icp.py`) and timing each elementary process while the scenario runs through `match_scan_to_map` + `crop_map_near` + `refine_pose`.

**Profile scope:** all 40 dev scenarios (aggregate)
**Peak RSS:** `1098 MB`
**Map load time (amortized):** `5.2212s`
**Total per-scenario compute time:** `417.1191s`

Below is the detailed breakdown of each elementary process:

## Phase 1: Vertical Discretization and Multi-Band BEV Rasterization

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `build_slice_bands` | 1 | `0.0000s` | `0.0000s` |
| `rasterize_slice` | 27800 | `98.7203s` | `0.0036s` |

## Phase 2: Frequency-Domain Cross-Correlation Mechanics

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `precompute_map_fft` | 200 | `1.8097s` | `0.0090s` |
| `correlate_translation_full_precomputed` | 27600 | `284.3619s` | `0.0103s` |

## Phase 3: Sensor-Centric Re-Indexing and Full SE(2) Search

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `rotate_points_2d` | 5520 | `4.0815s` | `0.0007s` |
| `reference_point_scores` | 27600 | `8.0141s` | `0.0003s` |
| `extract_peak_candidates` | 5520 | `0.3292s` | `0.0001s` |

## Phase 4: Local Metric Refinement (Point-to-Plane ICP)

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `crop_map_near` | 40 | `4.4113s` | `0.1103s` |
| `refine_pose` | 40 | `7.7733s` | `0.1943s` |

---


> [!NOTE]
> Top measured costs:
> - `correlate_translation_full_precomputed`: `284.3619s` (68.2% of per-scenario compute)
> - `rasterize_slice`: `98.7203s` (23.7% of per-scenario compute)
> - `reference_point_scores`: `8.0141s` (1.9% of per-scenario compute)
