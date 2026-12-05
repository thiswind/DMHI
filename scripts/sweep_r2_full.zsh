#!/bin/zsh
# 路径 2 全表重跑：reliability 采样 + 固定地标种子 0 + 论文协议 (block=20, rho=0.9)
# 用法: zsh scripts/sweep_r2_gas.zsh <dataset> [seed ...]
set -euo pipefail
DATASET=${1:?dataset}
shift
SEEDS=("$@")
[ ${#SEEDS[@]} -eq 0 ] && SEEDS=(7 42 123)

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="/tmp/dmhi-p2-full/$DATASET"
mkdir -p "$OUT"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate base
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1

for s in "${SEEDS[@]}"; do
  run="checkpoints/dmhi/${DATASET}_seed${s}"
  if [ ! -d "$run" ]; then
    echo "SKIP $DATASET seed$s (无旧 checkpoint，无法对照)" >&2
    continue
  fi
  if [ -f "$OUT/seed$s/metrics.json" ]; then
    echo "OK   $DATASET seed$s (已存在)" >&2
    continue
  fi
  echo "RUN  $DATASET seed$s" >&2
  python scripts/build_checkpoint.py --dataset "$DATASET" --seed "$s" \
    --landmark_scheme reliability --landmark_seed 0 --deterministic \
    --out_dir "$OUT" >/dev/null 2>&1
  python scripts/evaluate.py --run_dir "$OUT/${DATASET}_seed$s" \
    --block_size 20 --rate 0.9 --seed "$s" --deterministic >/dev/null 2>&1
  echo "DONE $DATASET seed$s" >&2
done
