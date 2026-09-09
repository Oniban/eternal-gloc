#!/usr/bin/env bash
set -euo pipefail

IMAGE=eternal-gloc-runtime

dr() {
    docker run --rm -it --user "$(id -u):$(id -g)" \
        -v "$PWD:/workspace" \
        -w /workspace "$IMAGE" "$@"
}

echo "=========================================================="
echo " Running Optimized M3RSM LiDAR-Vision Localization"
echo "=========================================================="
echo "Evaluating first 5 scenarios to output micro-timings:"
echo ""

dr python3.12 my_solution/run.py \
    --scenarios /workspace/scenarios/dev/A --map /workspace/map/prior_map.pcd \
    --out /workspace/my_solution/interactive_sub.txt --start 0 --end 5

echo ""
echo "=========================================================="
echo " Pipeline execution completed successfully."
echo "=========================================================="
