#!/usr/bin/env bash
set -euo pipefail

# Запуск обучения LLaDA для нескольких размеров (tiny/small/medium) из bash.
# Требования: python, PyYAML (установлен через requirements.txt).

BASE_CONFIG="${1:-configs/train_llada_tiny.yaml}"
shift || true
SIZES=("$@")
if [ ${#SIZES[@]} -eq 0 ]; then
  SIZES=("tiny" "small" "medium")
fi

if [ ! -f "$BASE_CONFIG" ]; then
  echo "Base config not found: $BASE_CONFIG" >&2
  exit 1
fi

GEN_DIR="configs/_generated"
mkdir -p "$GEN_DIR"

python scripts/train_llada_sizes.py --base-config "$BASE_CONFIG" --sizes "${SIZES[@]}" --generated-dir "$GEN_DIR"

