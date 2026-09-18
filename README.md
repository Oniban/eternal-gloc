# Eternal GLoc Challenge — Run and Score the Solution

This README is the full operating procedure for the submitted solution. It runs the
**LiDAR pipeline on the default `master` branch** inside the repository's own Dockerfile. No
local Python installation and no GPU are needed; the only prerequisites are Git and Docker.

Solution entrypoint (what the evaluator runs to produce the submission):

```text
baselines/bl_bbs/run.py --scenarios scenarios/dev/A --map map/prior_map.pcd \
    --workers 1 --out results-simple/submission.txt
```

The section order below follows the submission checklist: **Prerequisites → Installation →
Project Setup → Execution → Expected Output**, then troubleshooting.

---

## Prerequisites

Required software, hardware, and environment:

- **Software:** Git and Docker. Nothing else is installed on the host; Python, NumPy, SciPy,
  Open3D, Pillow and Matplotlib are all installed *inside* the Docker image from pinned
  versions in `docker/runtime.Dockerfile`.
- **Hardware:** at least **8 GB system RAM**, at least **4 GB available to Docker**, and
  **10 GB free disk space** for the image, build cache, and the 202 MB map.
- **Environment:** setup (clone, map download, image build) needs internet. Localization and
  scoring run fully offline (`--network none`).
- **No GPU and no local Python installation are required.**

Compatibility of this guide:

| Device | How to run |
|---|---|
| Windows PC | Docker Desktop in Linux-container mode; use **PowerShell**, not Command Prompt |
| Intel Mac | Docker Desktop; use Terminal |
| Apple Silicon Mac | Docker Desktop with AMD64 emulation; use Terminal; expect slower execution |
| Linux x86-64 PC/server | Docker Engine; use Bash |
| Linux ARM / Windows ARM | Requires working Linux AMD64 container emulation; not verified here; use a remote x86-64 machine if unavailable |
| Chromebook | Use a capable remote Linux computer, or a Linux environment that supports Docker |
| Android / iPhone / iPad | Run on a remote computer via SSH or a browser-based terminal; download the report to view locally |

**Compatibility is not universal:** the instructions below use `--platform linux/amd64` to
match the tested architecture and pinned dependencies. Only Linux x86-64 execution has been
tested here. Docker/emulation availability, operating-system version, and available memory
still matter.

---

## Installation

Install and configure the two host dependencies.

### 1. Install Git and Docker

- Install Git: https://git-scm.com/downloads
- Windows/macOS: install and start Docker Desktop: https://docs.docker.com/desktop/
- Linux: install and start Docker Engine: https://docs.docker.com/engine/install/
- On Windows, use Docker's Linux-container backend, not Windows containers.

Open PowerShell on Windows or Terminal on macOS/Linux and check:

```text
git --version
docker version
```

The Docker command must show both **Client** and **Server** information. If it cannot connect
to the server, start Docker before continuing.

### 2. Build the Docker image

Run this from the cloned project folder (see **Project Setup** if you have not cloned yet).
It installs every project dependency at its pinned version.

```text
docker build --platform linux/amd64 -f docker/runtime.Dockerfile -t eternal-gloc-checkout .
```

Wait for a successful build. The first build downloads dependencies and may take several
minutes or longer; cached builds are faster. Do not change the Dockerfile or install host
Python packages to follow this guide.

The Dockerfile builds a runtime environment, not a standalone copy of the project. The
execution commands mount your cloned folder into that environment.

---

## Project Setup

### 1. Clone the project

Run these commands from any folder where you want to keep the project. They work in
PowerShell, Bash, and Zsh:

```text
git clone --branch master --single-branch https://github.com/eReh1926/eternal-gloc-challenge-ours.git
cd eternal-gloc-challenge-ours
```

If GitHub requests authentication, sign in with an account that has repository access. Do not
paste credentials into these commands or share them.

To reproduce the exact code used for the recorded results rather than a future version of the
branch, optionally run:

```text
git checkout --detach 396b4deef09d58961c891cab078247f0eb6c66b9
```

The optional checkout leaves Git in detached-HEAD mode; that is fine for running an
experiment. Skip it if you want the latest branch code.

### 2. Set the folder paths

Choose **only the block for your operating system**. Keep this terminal open; later commands
use these variables.

**Windows — PowerShell**

```powershell
$Repo = (Get-Location).Path
$DockerUser = "0:0"
New-Item -ItemType Directory -Force -Path map, results-simple | Out-Null
```

**macOS / Linux — Terminal**

```bash
Repo="$PWD"
DockerUser="$(id -u):$(id -g)"
mkdir -p map results-simple
```

The Windows user setting uses the container's root user, not a Windows Administrator account.
On macOS/Linux the current user ID is passed so generated files belong to you.

Use a normal local folder, not a network share. If you reopen the terminal, return to the
cloned project folder and repeat this step.

### 3. Download and verify the map

The 40 dev scans and ground truth are included in the repository. The approximately 202 MB
prior map must be downloaded separately. These URL/checksum values come from
`tools/fetch_map.sh`.

**Windows — PowerShell**

```powershell
curl.exe -fL --retry 3 -o map/prior_map.pcd https://github.com/Pana1v/eternal-gloc-challenge/releases/download/dev-map-v1/prior_map.pcd
if ($LASTEXITCODE -ne 0) { throw "Map download failed. Stop here." }
$Expected = "7d9e86e7f5c38dff2d07ac5847a9d1ce17d04632df70ff09c5139b217f110e58"
if ((Get-FileHash map/prior_map.pcd -Algorithm SHA256).Hash.ToLowerInvariant() -ne $Expected) { throw "Map checksum mismatch. Stop and download again." }
Write-Output "Map verified"
```

**Linux — Bash**

```bash
bash tools/fetch_map.sh
```

Continue only when the script reports that the checksum matches or the map is ready. This
script needs `curl` and `sha256sum`.

**macOS — Terminal**

```bash
curl -fL --retry 3 -o map/prior_map.pcd https://github.com/Pana1v/eternal-gloc-challenge/releases/download/dev-map-v1/prior_map.pcd
printf '%s\n' '7d9e86e7f5c38dff2d07ac5847a9d1ce17d04632df70ff09c5139b217f110e58  map/prior_map.pcd' | shasum -a 256 -c -
```

Continue only if the download succeeded and the checksum command reports
`map/prior_map.pcd: OK`. On failure, download again; do not score a partial or corrupt map.

---

## Execution

### 1. Run all 40 dev scenarios

Copy the **entire single line** below. It works in PowerShell and macOS/Linux shells after
the path step. Single-line commands avoid incompatible line-continuation characters.

```text
docker run --rm --platform linux/amd64 --network none --cpus=1 --memory=4g --memory-swap=4g --user "$DockerUser" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 --mount "type=bind,source=$Repo,target=/workspace" -w /workspace eternal-gloc-checkout python3.12 baselines/bl_bbs/run.py --scenarios scenarios/dev/A --map map/prior_map.pcd --workers 1 --out results-simple/submission.txt
```

Wait until the terminal prints:

```text
wrote results-simple/submission.txt (40 scenarios)
```

Allow roughly 3–5 minutes on hardware comparable to the tested machine; emulation or slower
hardware can take much longer. The program may be quiet before printing the collected scenario
results. Do not assume silence means it is stuck.

This creates predictions, not the accuracy report. Rerunning this command overwrites
`submission.txt` and its metadata; copy those files elsewhere first if you want to preserve a
previous run.

### 2. Score the predictions

Copy this whole line into the **same terminal**:

```text
docker run --rm --platform linux/amd64 --network none --cpus=1 --memory=4g --memory-swap=4g --user "$DockerUser" -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e MPLCONFIGDIR=/tmp/mpl --mount "type=bind,source=$Repo,target=/workspace" -w /workspace eternal-gloc-checkout python3.12 eval/score.py --submission results-simple/submission.txt --gt scenarios/dev/gt/A.txt --track A --split dev --method final-lidar --out-dir results-simple/scored
```

Successful scoring reports 40 scenarios and 0 missing, prints the score and success rates, and
writes an HTML report. Ground truth is used by this scoring command, not supplied to the
localization command.

### 3. Open or share the report

The main report is:

```text
results-simple/scored/report.html
```

Open it through your file manager, or choose your system's command:

**Windows PowerShell:**

```powershell
Start-Process results-simple/scored/report.html
```

**macOS:**

```bash
open results-simple/scored/report.html
```

**Linux desktop:**

```bash
xdg-open results-simple/scored/report.html
```

**Remote server / phone / tablet:** download the complete `results-simple` folder using your
SSH client's file-transfer feature or the remote environment's download button. Extract it and
open `scored/report.html` in a browser. Keeping the whole folder preserves associated
artifacts. Some mobile file previewers do not run local HTML properly; use a full browser or
view it on the remote desktop instead.

Do not expose a public web server just to view these results. Sharing the guide/report file is
enough; no Docker installation is needed merely to read the guide. If repository access is
restricted, collaborators still need permission to clone it.

---

## Expected Output

After a successful run and score you should see:

- The run command prints `wrote results-simple/submission.txt (40 scenarios)`.
- The score command prints `scored 40 scenarios (0 missing)` plus the headline score and
  success rates, and writes `results-simple/scored/report.html`.
- `results-simple/submission.txt` contains one pose line per scenario in the challenge format.
- `results-simple/submission.txt.meta.json` contains runtime, memory, and algorithm parameters.

Measured previously on Linux x86-64, commit `396b4de`, using this Dockerfile, one worker, a
one-CPU quota, and a 4 GiB container limit:

| Metric | Recorded result |
|---|---:|
| Score | 99.80 / 100 |
| Hit rate / SR@fine | 100% — 40/40 |
| SR@coarse | 100% — 40/40 |
| Reported total runtime | 167.7 seconds |
| Reported time per scenario | 4.19 seconds |
| Peak process RSS | Approximately 959 MiB |

- **SR@fine:** translation error at most 0.5 m AND rotation error at most 5°.
- **SR@coarse:** translation error at most 2 m AND rotation error at most 10°.
- **Score:** 100 × (1 − mean bounded localization loss).
- **Runtime:** the runner's internal timer, not Docker build/startup time or full process
  lifetime.
- **RSS:** process resident-memory high-water mark, not complete Docker VM memory.

These are reference measurements, not a guarantee for every computer or a hidden evaluation
set. CPU quota, thermal conditions, virtualization, emulation, and dependency changes affect
results, especially speed. The pipeline uses a fixed 1 m sensor height and outputs X/Y/yaw; it
is not an unrestricted six-degree-of-freedom estimator.

### Files to keep

| File or folder | Purpose |
|---|---|
| `results-simple/submission.txt` | Predicted poses in the challenge submission format |
| `results-simple/submission.txt.meta.json` | Runtime, memory, and algorithm parameters |
| `results-simple/scored/report.html` | Human-readable results report |
| `results-simple/scored/dev_final-lidar_<timestamp>/summary.json` | Machine-readable headline results |
| Same timestamped folder: `stats.csv`, `poses.csv` and plot files | Per-scenario analysis |

### Submission format

```text
scenario_id k weight r11 r12 r13 tx r21 r22 r23 ty r31 r32 r33 tz
```

This runner writes one hypothesis (`k=0`, weight 1) per scenario. Do not hand-edit predictions
before scoring.

---

## Troubleshooting

| Problem | What to do |
|---|---|
| `git` or `docker` not recognized | Install the missing tool, then reopen the terminal. |
| Cannot connect to the Docker daemon | Start Docker Desktop. On systemd Linux, use `sudo systemctl start docker`. |
| Docker socket permission denied on Linux | Use `sudo docker` for Docker commands, or have an administrator configure access. Keep `$Repo` and `$DockerUser` set in your shell. |
| Git clone authentication failed / repository not found | Confirm the URL and request repository access from its owner. |
| Destination folder already exists | Use your existing clone, or choose another parent folder. Do not delete work to solve this. |
| Windows command fails near `$Repo` | Use PowerShell, not Command Prompt; repeat the path step. |
| Docker mount denied or source missing | Repeat the path step from the cloned folder; allow that folder in Docker Desktop file-sharing settings if required. Avoid network shares and paths containing commas. |
| `exec format error` / missing architecture support | Confirm `--platform linux/amd64` is present. Enable supported AMD64 emulation or run on a remote x86-64 Linux machine. |
| Pinned package cannot be downloaded | Verify internet/proxy access and that the required pinned versions remain available; retain the error for the maintainer rather than silently unpinning dependencies. |
| Missing map / checksum mismatch | Repeat the map step and require a successful checksum before proceeding. |
| Exit 137 / out of memory | Ensure Docker has sufficient RAM. If the 4 GiB container cap must be raised, change it consistently for compared runs and disclose the new limit. |
| HTML will not open on a headless server | Download the output folder and open it on another device. |
| Program is slower on an ARM device | AMD64 emulation is expected to be slower; use an x86-64 computer for comparable timing. |

---

## Running again

Open a terminal in the cloned project, repeat the path step to set variables, then the
execution steps. Rebuild only when the Dockerfile/image needs updating. Fetch the map only if
it is absent or fails its checksum.
