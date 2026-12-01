#!/usr/bin/env bash
set -euo pipefail

# Reproduce the 5-seed Official WeedsGalore Spatial Benchmark
# Usage: bash scripts/reproduce_official_benchmark.sh /path/to/weedsgalore-dataset /path/to/yolo26s-sem.pt

DATA_ROOT="${1:?Provide path to weedsgalore-dataset}"
PRETRAINED="${2:?Provide the local path to the pretrained yolo26s-sem.pt checkpoint}"
GPU="${GPU:-0}"

if [[ ! -f "${PRETRAINED}" || ! -r "${PRETRAINED}" || ! -s "${PRETRAINED}" ]]; then
  printf 'Error: pretrained checkpoint must be a readable, nonempty file: %s\n' "${PRETRAINED}" >&2
  exit 2
fi

python scripts/verify_dataset.py --data-root "${DATA_ROOT}"

for SEED in 0 1 2 3 4; do
  python scripts/train.py --arch yolo26s-sem --channels 3 --pretrained-weights "${PRETRAINED}" \
    --data-root "${DATA_ROOT}" --output-dir "runs/official_rgb_sem_seed${SEED}" --seed "${SEED}" --gpu "${GPU}"
  python scripts/evaluate.py --checkpoint "runs/official_rgb_sem_seed${SEED}/best.pt" --arch yolo26s-sem --channels 3 \
    --data-root "${DATA_ROOT}" --gpu "${GPU}"

  python scripts/train.py --arch yolo26s-sem --channels 5 --init-mode transfer_avg --pretrained-weights "${PRETRAINED}" \
    --data-root "${DATA_ROOT}" --output-dir "runs/official_ms5_sem_seed${SEED}" --seed "${SEED}" --gpu "${GPU}"
  python scripts/evaluate.py --checkpoint "runs/official_ms5_sem_seed${SEED}/best.pt" --arch yolo26s-sem --channels 5 \
    --data-root "${DATA_ROOT}" --gpu "${GPU}"

  python scripts/train.py --arch deeplabv3plus --channels 5 \
    --data-root "${DATA_ROOT}" --output-dir "runs/official_ms5_deeplab_seed${SEED}" --seed "${SEED}" --gpu "${GPU}"
  python scripts/evaluate.py --checkpoint "runs/official_ms5_deeplab_seed${SEED}/best.pt" --arch deeplabv3plus --channels 5 \
    --data-root "${DATA_ROOT}" --gpu "${GPU}"

  python scripts/train.py --arch segformer-b0 --channels 5 \
    --data-root "${DATA_ROOT}" --output-dir "runs/official_ms5_segformer_seed${SEED}" --seed "${SEED}" --gpu "${GPU}"
  python scripts/evaluate.py --checkpoint "runs/official_ms5_segformer_seed${SEED}/best.pt" --arch segformer-b0 --channels 5 \
    --data-root "${DATA_ROOT}" --gpu "${GPU}"
done
