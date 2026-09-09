# Useful Stuff — Commands & Hard-Won Facts

Copy-paste commands and session lessons. Everything here was derived or
verified during the first working session.

---

## Environment setup

### Docker (primary)

```bash
# one-time: add yourself to the docker group (fixes "permission denied" on /var/run/docker.sock)
sudo usermod -aG docker $USER
newgrp docker            # applies to the current shell, no full re-login needed

# build the runtime image (~3-5 min)
cd ~/dev/eternal-robotics
docker build -f docker/runtime.Dockerfile -t eternal-gloc-runtime .

# sanity check (fast, no map download needed)
./ci/smoke_test.sh
```

The Docker runtime has NO `COPY` — the repo arrives by bind mount. The
`dr()` helper in `run_all.sh` is the canonical invocation pattern:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
    -v "$PWD:/workspace" -w /workspace \
    eternal-gloc-runtime python3.12 <script> <args>
```

`--user "$(id -u):$(id -g)"` keeps outputs owned by you, not root.

### Pip fallback (if Docker fights you)

Only `scipy` and `open3d` are missing on the host (numpy/cv2/PIL/onnxruntime
are already present). Ubuntu 24.04 is PEP-668 "externally managed":

```bash
pip install --user --break-system-packages scipy open3d
```

Then run scripts directly without the `docker run` wrapper.

---

## Get the map + view the problem

```bash
./tools/fetch_map.sh     # 202 MB, sha256-verified, idempotent (no-op if present)

# view a scenario: scan floating disconnected, then snapped to GT
python tools/viewer.py scenarios/dev/A/000000 --map map/prior_map.pcd
python tools/viewer.py scenarios/dev/A/000000 --map map/prior_map.pcd \
    --show-gt "<line from scenarios/dev/gt/A.txt>"
```

---

## Run bl_bbs + score (the whole loop)

```bash
# IMPORTANT: --workers 1 on this 8-core laptop (default --workers 0 = all 8
# cores = ~4 GB RAM + OOM risk; see RAM notes below)
python baselines/bl_bbs/run.py --scenarios scenarios/dev/A \
    --map map/prior_map.pcd --out submission.txt --workers 1

# score + self-contained HTML report (inspect scenario 000014 in it)
python eval/score.py --submission submission.txt --gt scenarios/dev/gt/A.txt \
    --track A --split dev --method bbs --out-dir results --map map/prior_map.pcd
```

Docker variants (same commands, inside the image):

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/workspace" -w /workspace \
    eternal-gloc-runtime python3.12 baselines/bl_bbs/run.py \
    --scenarios scenarios/dev/A --map map/prior_map.pcd --out submission.txt --workers 1

docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/workspace" -w /workspace \
    eternal-gloc-runtime python3.12 eval/score.py \
    --submission submission.txt --gt scenarios/dev/gt/A.txt \
    --track A --split dev --method bbs --out-dir results --map map/prior_map.pcd
```

Other baselines:

```bash
python baselines/bl_ga/run.py --scenarios scenarios/dev/A --map map/prior_map.pcd \
    --out submission_ga.txt --seed 0
python baselines/bl_retrieval_gicp/run.py --scenarios scenarios/dev/A \
    --map map/prior_map.pcd --out submission_ret.txt
python baselines/bl_vpr_rerank/run.py --scenarios scenarios/dev/A \
    --map map/prior_map.pcd --hypotheses submission.txt --out submission_reranked.txt
```

---

## RAM / workers — the single most important operational lesson

**Why a peer saw ~10 GB:** `bl_bbs` default `--workers 0` = `os.cpu_count()`.
Each worker is a separate *spawned* process that re-reads the full 8.8M-point
map into its own address space (~500 MB peak each: 216 MB float64 points +
~50 MB FFTs + overhead). So total ≈ `cores × ~500 MB`:

| cores | ~peak RSS |
|---|---|
| 8 | ~3.5–4 GB |
| 16 | ~7–9 GB |
| 24 | ~10–12 GB |

**Fix:** `--workers 1` (sequential, ~1.7 GB) or `--workers 2` (~2 GB).
Parallelism is *across scenarios only* — a single scenario is single-threaded
(numpy pocketfft). Fewer workers only slows wall-clock, never changes accuracy.

**This machine (Ryzen 7 4700U, 8 cores / 8 threads, 7.1 GB RAM):**
- measured `--workers 1` = **19.87 s/scenario**, peak RSS **1708 MB**.
- published 2.65 s/scenario is wall-clock throughput on undocumented
  (likely 16-core) hardware with `--workers 0`.
- 8 physical cores, NO hyperthreading → hard ceiling of 8 threads.

**Sub-linear worker scaling** (12s → 6s → 4.4s for 1/2/6 workers) is a
memory-bandwidth + power/thermal wall, not a bug. Reduce oversubscription with:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

and close Zen/browser during runs (it holds ~4 GB + iGPU power budget).

---

## Key facts about the data (verified)

```
map points      8,803,272  (float64, 6 fields: x y z normal_x normal_y normal_z)
map extent      161.24 × 98.42 × 12.25 m
scan points     57,403 (32 beams × 1800 samples)
GT format       <scenario_id> + 12 floats (KITTI 3x4 row-major)
GT poses        pure SE(2) + z = 1.0 m, roll = pitch = 0  (verified in gt/A.txt)
T_base_lidar    identity (lidar frame = base frame)
T_base_camera   +0.10 m forward, −10° pitch about y
rig height      1.0 m fixed (all baselines hardcode SENSOR_HEIGHT_M = 1.0)
```

Known failure: scenario `000014` — `bl_bbs` matches northing to 3 mm and
heading to 0.06°, but sits **110.2 m along the aisle** on an identical bay
(rack-level aliasing). Loss 0.70 of the total 0.904 across all 40 scenarios.

---

## Repo layout quick reference

```
baselines/common/bev.py        multi-slice BEV + FFT correlative matching (the core)
baselines/common/icp.py        point-to-plane ICP refinement
baselines/bl_bbs/run.py        B1 — exhaustive FFT SE(2) search (current best)
baselines/bl_retrieval_gicp/   B2 — polar-histogram retrieval + GICP
baselines/bl_vpr_rerank/       B3 — camera edge re-ranking (needs hypotheses)
baselines/bl_ga/               B4 — evolutionary pose search
eval/score.py                  official scorer (writes HTML report)
eval/metrics.py                loss math (0.7 trans / 0.3 rot)
docs/BASELINES.md              deep dive on all 4 baselines + failure analysis
tools/fetch_map.sh             downloads map/prior_map.pcd
tools/viewer.py                visualizes scan vs map (+ --show-gt, --dry-run)
```

---

## Session-context files

- `deepseek_sol.md` — the full "how would you solve this" prompt + my solution
  analysis (final architecture).
- `pipeline_workflow.md` — nitty-gritty `bl_bbs` pipeline breakdown + runtime
  analysis.
- `breakthroughs.md` — non-obvious findings with problem/benefit/implementation.
