#!/bin/bash
# Quick single-run smoke test (default = the paper's unified model).
# Full grids: bash run_e1.sh / bash run_e2e3.sh / bash run_all.sh
set -e
cd "$(dirname "$0")"
MODEL="${1:-unified}"
python3 main.py --model "$MODEL"
