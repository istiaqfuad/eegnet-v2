#!/bin/bash
# Run the full E1+E2+E3 experiment grid, then regenerate the paper tables.
#
# Usage:
#   bash run_all.sh                       # all seeds (42 1 2), results in ./
#   SEEDS="42" bash run_all.sh            # single seed smoke test
#   SEEDS="42 1 2" OUT_DIR=results-marimo bash run_all.sh
#   bash run_all.sh --tables-only         # skip training; rebuild tables from CSVs
set -e
cd "$(dirname "$0")"
mkdir -p logs_v2

if [ "${1:-}" != "--tables-only" ]; then
  echo "=== E1: IV-2a LOSO matrix ==="
  bash run_e1.sh
  echo "=== E2/E3: within-subject + IV-2b ==="
  bash run_e2e3.sh
fi

echo "=== tables ==="
python make_tables.py --results-dir "${OUT_DIR:-results-marimo}" --out-dir tables
echo "ALL DONE"
