#!/usr/bin/env bash
# Full pipeline: data -> train both models -> evaluate -> compare.
# Usage: bash run_all.sh [path/to/food-101]     (omit the path to download Food-101 with torchvision)
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -ge 1 ]; then
  python prepare_data.py --food101-root "$1"
else
  python prepare_data.py --download --food101-root data/raw
fi

python train.py --model scratch  --out runs/scratch
python train.py --model resnet50 --out runs/resnet50

python evaluate.py --run runs/scratch
python evaluate.py --run runs/resnet50

python compare.py --runs runs/scratch runs/resnet50 --out results
