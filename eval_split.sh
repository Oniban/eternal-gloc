#!/usr/bin/env bash
set -euo pipefail

IMAGE=eternal-gloc-runtime

dr() {
    docker run --rm --user "$(id -u):$(id -g)" \
        -v "$PWD:/workspace" \
        -w /workspace "$IMAGE" "$@"
}

echo "== Running Train Split (0-20) =="
dr python3.12 my_solution/run.py \
    --scenarios /workspace/scenarios/dev/A --map /workspace/map/prior_map.pcd \
    --out /workspace/my_solution/train_sub.txt --start 0 --end 20

echo "== Scoring Train Split =="
dr python3.12 eval/score.py --submission /workspace/my_solution/train_sub.txt \
    --gt /workspace/scenarios/dev/gt/A.txt --track A --split dev --method my_opt \
    --out-dir /workspace/my_solution/train_results

echo "== Running Test Split (20-40) =="
dr python3.12 my_solution/run.py \
    --scenarios /workspace/scenarios/dev/A --map /workspace/map/prior_map.pcd \
    --out /workspace/my_solution/test_sub.txt --start 20 --end 40

echo "== Scoring Test Split =="
dr python3.12 eval/score.py --submission /workspace/my_solution/test_sub.txt \
    --gt /workspace/scenarios/dev/gt/A.txt --track A --split dev --method my_opt \
    --out-dir /workspace/my_solution/test_results

