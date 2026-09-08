"""
Shared metrics logger. Everyone imports this so per-scenario CSV rows are
always the same shape, regardless of who wrote the code.

Usage:
    from metrics_writer import ScenarioRow, MetricsWriter

    writer = MetricsWriter("results/member4_retrieval_run1.csv")

    row = ScenarioRow(
        scenario_id="scn_014",
        gt_x=12.3, gt_y=4.1, gt_yaw=87.0,
        final_translation_error=0.31, final_rotation_error=2.1, final_loss=0.04,
        fine_success=True, coarse_success=True,
        region_recall_at_1=0, region_recall_at_3=1, region_recall_at_10=1, region_recall_at_25=1,
        yaw_recall_at_10=1,
        fine_oracle_at_3=0, fine_oracle_at_10=1, fine_oracle_at_25=1,
        num_regions=25, num_yaw_modes=3, num_refined_hypotheses=5,
        retrieval_sec=0.42, local_bbs_sec=1.1, icp_sec=0.05, camera_sec=0.0, total_sec=1.57,
        peak_rss_mb=812.4,
        method="height_retrieval_v1", git_commit="a1b2c3d", workers=2,
        notes="",
    )
    writer.write(row)
    writer.close()

    # Later, aggregate across all scenarios in a run:
    from metrics_writer import aggregate
    summary = aggregate("results/member4_retrieval_run1.csv")
    print(summary)
"""

import csv
import os
import subprocess
from dataclasses import dataclass, asdict, fields
from typing import Optional

FIELDNAMES = [
    "scenario_id", "gt_x", "gt_y", "gt_yaw",
    "final_translation_error", "final_rotation_error", "final_loss",
    "fine_success", "coarse_success",
    "region_recall_at_1", "region_recall_at_3", "region_recall_at_10", "region_recall_at_25",
    "yaw_recall_at_10",
    "fine_oracle_at_3", "fine_oracle_at_10", "fine_oracle_at_25",
    "num_regions", "num_yaw_modes", "num_refined_hypotheses",
    "retrieval_sec", "local_bbs_sec", "icp_sec", "camera_sec", "total_sec",
    "peak_rss_mb",
    "method", "git_commit", "workers", "notes",
]


@dataclass
class ScenarioRow:
    scenario_id: str
    gt_x: float
    gt_y: float
    gt_yaw: float
    final_translation_error: float
    final_rotation_error: float
    final_loss: float
    fine_success: bool
    coarse_success: bool
    region_recall_at_1: int
    region_recall_at_3: int
    region_recall_at_10: int
    region_recall_at_25: int
    yaw_recall_at_10: int
    fine_oracle_at_3: int
    fine_oracle_at_10: int
    fine_oracle_at_25: int
    num_regions: int
    num_yaw_modes: int
    num_refined_hypotheses: int
    retrieval_sec: float
    local_bbs_sec: float
    icp_sec: float
    camera_sec: float
    total_sec: float
    peak_rss_mb: float
    method: str
    git_commit: Optional[str] = None
    workers: int = 1
    notes: str = ""

    def __post_init__(self):
        if self.git_commit is None:
            self.git_commit = _current_git_commit()


def _current_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


class MetricsWriter:
    """Appends ScenarioRow objects to a CSV, writing the header once."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        write_header = not os.path.exists(path)
        self._file = open(path, "a", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=FIELDNAMES)
        if write_header:
            self._writer.writeheader()
            self._file.flush()

    def write(self, row: ScenarioRow):
        expected = {f.name for f in fields(ScenarioRow)}
        actual = set(asdict(row).keys())
        assert actual == expected, f"ScenarioRow field mismatch: {actual ^ expected}"
        self._writer.writerow(asdict(row))
        self._file.flush()

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def aggregate(path: str) -> dict:
    """Compute run-level summary stats from a per-scenario CSV."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    n = len(rows)
    if n == 0:
        return {"n_scenarios": 0}

    def frac(key):
        vals = [str(r[key]).strip().lower() in ("true", "1") for r in rows]
        return sum(vals) / n

    def mean(key):
        vals = [float(r[key]) for r in rows if r[key] not in ("", None)]
        return sum(vals) / len(vals) if vals else float("nan")

    def max_(key):
        vals = [float(r[key]) for r in rows if r[key] not in ("", None)]
        return max(vals) if vals else float("nan")

    return {
        "n_scenarios": n,
        "sr_fine": frac("fine_success"),
        "sr_coarse": frac("coarse_success"),
        "mean_loss": mean("final_loss"),
        "mean_sec_per_scenario": mean("total_sec"),
        "peak_rss_mb_max": max_("peak_rss_mb"),
        "region_recall_at_25": mean("region_recall_at_25"),
        "fine_oracle_at_25": mean("fine_oracle_at_25"),
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python metrics_writer.py <path_to_csv>")
        sys.exit(1)
    summary = aggregate(sys.argv[1])
    for k, v in summary.items():
        print(f"{k}: {v}")
      
