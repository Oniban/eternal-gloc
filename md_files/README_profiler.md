# BL_BBS Profiler — Foolproof Guide

This profiler measures how long each elementary step of the `bl_bbs`
localisation pipeline actually takes, and writes a Markdown report. It runs
the **real** code path — no estimates, no fake numbers.

## What you need before starting

1. A **terminal** (bash).
2. The **prior map** file `map/prior_map.pcd` (202 MB). If `map/` is empty,
   fetch it first:

   ```bash
   ./tools/fetch_map.sh
   ```

3. A Python environment with `numpy`, `scipy`, and `open3d` installed. If you
   don't have one yet, see **Step 0** below.

## Step 0 — One-time setup (skip if you already have a venv)

```bash
# from the repo root
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python numpy scipy open3d
```

If you don't have `uv`, use `pip` instead (but `uv` is much faster):

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy open3d
```

## Step 1 — Run the profiler

From the **repo root**, run **one** of these two commands (not both):

### Option A — Profile a single scenario (~20 seconds)

```bash
.venv/bin/python tools/profile_bl_bbs.py \
    --scenarios scenarios/dev/A \
    --map map/prior_map.pcd \
    --scenario-id 000000 \
    --out bl_bbs_profiling_report.md
```

### Option B — Profile all 40 scenarios (~13 minutes)

```bash
.venv/bin/python tools/profile_bl_bbs.py \
    --scenarios scenarios/dev/A \
    --map map/prior_map.pcd \
    --all \
    --out bl_bbs_profiling_report_all.md
```

## Step 2 — Read the report

Open the output file (e.g. `bl_bbs_profiling_report.md`). It shows four
phases, each with a table of:

| Column | Meaning |
|--------|---------|
| Process | the function being timed |
| Call Count | how many times it ran |
| Total Time (s) | total seconds across all calls |
| Avg Time per call (s) | total ÷ call count |

The report is also printed to the terminal, so you can read it without
opening the file.

## The flags, explained

| Flag | Required? | What it does |
|------|-----------|--------------|
| `--scenarios` | yes | folder containing the scenario directories |
| `--map` | yes | path to `prior_map.pcd` |
| `--scenario-id` | one of these | profile just this one scenario (e.g. `000000`) |
| `--all` | one of these | profile every scenario and aggregate the totals |
| `--out` | no (defaults) | where to write the Markdown report |

> `--scenario-id` and `--all` are mutually exclusive — pick exactly one.

## Troubleshooting

**"Permission denied" when running the script**
You are missing the Python interpreter. Always run it with
`.venv/bin/python` in front, exactly as shown above. Do not rely on a
shell variable like `$PY` — write the full path.

**"No module named 'open3d'" (or numpy/scipy)**
The environment is missing a dependency. Re-run Step 0.

**"query_half_extent_m ... doesn't fit inside the map grid"**
You passed the wrong `--map` (e.g. a tiny or synthetic file). Use the real
202 MB `map/prior_map.pcd`.

**Profiler is slow / uses lots of RAM**
Expected. It loads the 202 MB map (~1.1 GB peak RSS) and runs 120 yaw
hypotheses × 5 slices. A single scenario takes ~20 s; all 40 take ~13 min.
Close other programs if RAM is tight.

**"No such file or directory: scenarios/dev/A"**
You are not in the repo root. `cd` to the repo root first.
