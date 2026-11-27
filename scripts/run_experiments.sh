#!/usr/bin/env bash
# Runs the full experiment matrix sequentially, most important runs first.
# Completed runs are skipped and interrupted runs resume from runs/<run>/last.pt,
# so this script can simply be re-run after an interruption.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
mkdir -p runs/logs
run() { "$PY" -m mritrust.models.train "$@" 2>&1 | grep --line-buffered -v -i warning | tee -a runs/logs/train.log; }
# 1. headline comparison, seed 0
run --protocol F-P F-R --model resnet18_ft --seed 0
run --protocol K-A K-B K-C --model resnet18_ft --seed 0
# 2. other architectures, seed 0
run --protocol F-P F-R --model resnet18_frozen smallcnn efficientnet_b0_ft --seed 0
# 3. extra seeds
run --protocol F-P F-R --model resnet18_ft resnet18_frozen --seed 1 2
run --protocol K-A K-B K-C --model resnet18_ft --seed 1 2
run --protocol F-P F-R --model smallcnn efficientnet_b0_ft --seed 1 2
echo "ALL RUNS FINISHED" | tee -a runs/logs/train.log
