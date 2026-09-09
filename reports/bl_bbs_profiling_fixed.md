# BL_BBS Elementary Process Profiling Report

Measured by instrumenting the real `bl_bbs` code path (`baselines/common/bev.py` + `baselines/common/icp.py`) and timing each elementary process while the scenario runs through `match_scan_to_map` + `crop_map_near` + `refine_pose`.

**Profile scope:** single scenario (`dev/A/000000`)
**Peak RSS:** `1076 MB`
**Map load time (amortized):** `7.5043s`
**Total per-scenario compute time:** `14.2757s`

Below is the detailed breakdown of each elementary process:

## Phase 1: Vertical Discretization and Multi-Band BEV Rasterization

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `build_slice_bands` | 1 | `0.0018s` | `0.0018s` |
| `rasterize_slice` | 695 | `3.5252s` | `0.0051s` |

## Phase 2: Frequency-Domain Cross-Correlation Mechanics

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `precompute_map_fft` | 5 | `0.0688s` | `0.0138s` |
| `correlate_translation_full_precomputed` | 690 | `9.3228s` | `0.0135s` |

## Phase 3: Sensor-Centric Re-Indexing and Full SE(2) Search

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `rotate_points_2d` | 138 | `0.1354s` | `0.0010s` |
| `reference_point_scores` | 690 | `0.2388s` | `0.0003s` |
| `extract_peak_candidates` | 138 | `0.0131s` | `0.0001s` |

## Phase 4: Local Metric Refinement (Point-to-Plane ICP)

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `crop_map_near` | 1 | `0.2441s` | `0.2441s` |
| `refine_pose` | 1 | `0.4874s` | `0.4874s` |

---


> [!NOTE]
> Top measured costs:
> - `correlate_translation_full_precomputed`: `9.3228s` (65.3% of per-scenario compute)
> - `rasterize_slice`: `3.5252s` (24.7% of per-scenario compute)
> - `refine_pose`: `0.4874s` (3.4% of per-scenario compute)
