# Profile Stages — foolproof guide

`tools/profile_stages.py` times every stage of the `bl_bbs` localization
pipeline (map rasterization → FFT correlation search → ICP refinement) so you
can see exactly where the runtime goes and what to optimize. It works in
**any** clone/fork of this repo without modification — it automatically
profiles whatever pipeline that repo actually runs (including the
multi-hypothesis version in the `eternal-gloc-challenge-ours` fork).

It is read-only: it never changes any pipeline code or results.

---

## 1. What you need (one-time setup)

You only need two things:

1. **A Python with `open3d` + `numpy`** (nothing else is required for the profiler).
2. **The prior map** (`map/prior_map.pcd`) and at least one scenario.

### Option A — uv (recommended, fastest)

```bash
cd /path/to/the/repo          # the repo you want to profile
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python open3d scipy
```

### Option B — plain pip

```bash
pip install --break-system-packages open3d scipy
```

> **If pip says "externally managed environment":** that's Debian/Ubuntu
> protecting its system Python. Either add `--break-system-packages`, or use
> Option A (uv creates its own isolated `.venv` and never touches the system
> Python). Option A is the one that "just works".

Verify it worked:

```bash
.venv/bin/python -c "import open3d, numpy; print('ok', open3d.__version__)"
#   (or, without a venv:)  python3 -c "import open3d, numpy; print('ok')"
```

If this prints `ok`, you're ready.

---

## 2. Get the data

The scenarios ship in the repo (`scenarios/dev/A/000000` … `000039`), but the
prior map does **not** (it's 202 MB). Fetch it once:

```bash
./tools/fetch_map.sh          # downloads map/prior_map.pcd (sha256-verified)
```

If you already have the map in a *different* clone of the repo, a symlink is
fine and avoids a 202 MB copy:

```bash
mkdir -p map
ln -s /path/to/other/repo/map/prior_map.pcd map/prior_map.pcd
```

---

## 3. Run it

Always run **from the repo root**.

### Profile one scenario (full breakdown)

```bash
.venv/bin/python tools/profile_stages.py --map map/prior_map.pcd --scenario scenarios/dev/A/000000
```

### Average out noise (recommended for stable numbers)

```bash
.venv/bin/python tools/profile_stages.py --map map/prior_map.pcd --scenario scenarios/dev/A/000000 --repeat 3
```

### Profile many scenarios (mean across them)

```bash
.venv/bin/python tools/profile_stages.py --map map/prior_map.pcd --scenarios scenarios/dev/A --limit 5
```

Every run also writes a text file with the results:
`profile_stages_<scenario-or-dir>_<timestamp>.txt` in the current directory.
Name it yourself with `--out my_results.txt` if you prefer.

---

## 4. Reading the output

```
map: 8803272 pts, 161.24x98.42m, query_half_extent=39.37m  (setup 3.27s)
match_scan_to_map supports return_candidates: False
repeat 0: scan=57484 pts, 1 ICP refinements, wall=32.22s

=== per-stage timing (1 run(s)) (32.219s total) ===
stage                             seconds       %    calls
-----------------------------------------------------------
yaw_loop (TOTAL)                   29.985   93.1%
yaw_loop:correlate                 28.032   87.0%      600
map_rasterize (5 bands)             1.542    4.8%        1
...
unaccounted (loop overhead)         0.206    0.6%
```

- **`wall`** = total seconds for that scenario (the number that matters).
- **`calls`** = how many times the function ran (e.g. `600` = 120 yaws × 5 bands).
- **`yaw_loop (TOTAL)`** is the parent sum of all `yaw_loop:*` rows — it is
  *not* counted again in the total (the `%` column is already correct).
- **`unaccounted (loop overhead)`** = wall-clock not attributed to any leaf
  function (plain Python scaffolding). Small = good, the table is honest.

The stage you almost always care about first is **`yaw_loop:correlate`** — the
600 query-FFT + IFFT cross-correlations. It dominates in every variant.

---

## 5. Profiling a *different* clone/fork of the repo

The script auto-detects the repo it sits in (it imports that repo's
`baselines/common`). To profile another clone:

```bash
cp tools/profile_stages.py /path/to/other/repo/tools/profile_stages.py
cd /path/to/other/repo
mkdir -p map && ln -s <this repo>/map/prior_map.pcd map/prior_map.pcd   # or run ./tools/fetch_map.sh
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python open3d scipy
.venv/bin/python tools/profile_stages.py --map map/prior_map.pcd --scenario scenarios/dev/A/000000
```

If the other repo's shared code isn't at `<repo>/baselines/common/`, edit the
one line at the top of the script that says `sys.path.insert(... "baselines")`
to point at wherever its `common` module lives.

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `No module named 'open3d'` | You didn't install open3d, or you're using the wrong python. Run the **verify** command in §1 with the same `python` you run the script with. |
| `externally managed environment` | Add `--break-system-packages`, or use **Option A** (uv) in §1. |
| `No module named 'common'` | You ran the script from a different directory, or the script isn't inside `tools/` of the repo. Run from the **repo root**, with the script in `tools/`. |
| `prior_map.pcd` not found / empty | Run `./tools/fetch_map.sh`, or symlink the map per §2. |
| `query_half_extent_m=... doesn't fit inside the map grid` | You passed a tiny/empty map. Make sure the map file is the real 202 MB prior map. |
| Results look double-counted / `%` sums over 100% | Re-copy the script — older inlined versions had a double-count bug; this version reports a proper `unaccounted` residual. |
| Slow (~30–50 s/scenario) | Normal. The pipeline is single-threaded by design. Close other heavy programs (uv/pip churn, browsers) to get stable numbers, and use `--repeat 3`. |

---

## 7. Known facts worth remembering

- The **yaw loop is ~90% of runtime**; within it, the FFT correlation
  (`yaw_loop:correlate`) is the dominant single stage. That's the coarse-to-fine
  yaw target.
- `map_rasterize` + `map_fft` are only ~4% together — they're loop-invariant
  and cheap to hoist, but that's a *minor* win.
- The multi-hypothesis fork adds `yaw_loop:extract_peaks` (top-K local-maxima
  extraction, pure Python — the biggest new cost) and ~20× ICP
  (`icp:registration` / `icp:crop` / `icp:estimate_normals`).
