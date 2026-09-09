# BL_BBS Elementary Process Profiling Report

Measured by instrumenting the real `bl_bbs` code path (`baselines/common/bev.py` + `baselines/common/icp.py`) and timing each elementary process while the scenario runs through `match_scan_to_map` + `crop_map_near` + `refine_pose`.

**Profile scope:** single scenario (`dev/A/000000`)
**Peak RSS:** `1105 MB`
**Map load time (amortized):** `4.3770s`
**Total per-scenario compute time:** `19.5903s`

Below is the detailed breakdown of each elementary process:

## Phase 1: Vertical Discretization and Multi-Band BEV Rasterization

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `build_slice_bands` | 1 | `0.0000s` | `0.0000s` |
| `rasterize_slice` | 605 | `2.2537s` | `0.0037s` |

## Phase 2: Frequency-Domain Cross-Correlation Mechanics

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `precompute_map_fft` | 5 | `0.1299s` | `0.0260s` |
| `correlate_translation_full_precomputed` | 600 | `16.3875s` | `0.0273s` |

## Phase 3: Sensor-Centric Re-Indexing and Full SE(2) Search

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `rotate_points_2d` | 120 | `0.0781s` | `0.0007s` |
| `reference_point_scores` | 600 | `0.2799s` | `0.0005s` |
| `extract_peak_candidates` | 120 | `0.0070s` | `0.0001s` |

## Phase 4: Local Metric Refinement (Point-to-Plane ICP)

| Process | Call Count | Total Time (s) | Avg Time per call (s) |
|---------|------------|----------------|-----------------------|
| `crop_map_near` | 1 | `0.1293s` | `0.1293s` |
| `refine_pose` | 1 | `0.1750s` | `0.1750s` |

---

> [!NOTE]
> The vast majority of the runtime is spent in `correlate_translation_full_precomputed` (`16.3875s`), followed by the remaining FFT correlation and yaw-hypothesis search work, with a single point-to-plane ICP refinement (`refine_pose`) closing out the scenario.
