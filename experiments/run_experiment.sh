#!/usr/bin/env bash
# Запуск одного эксперимента Практики 2: обучение + headless-инференс на 10 эпизодах.
# Запускать из активированного окружения проекта (venv/контейнер).
# Использование:
#   bash experiments/run_experiment.sh baseline
#   bash experiments/run_experiment.sh max_iters_500 --max_iters 500
#   bash experiments/run_experiment.sh box_target_strong --profile box_target_strong
set -euo pipefail
cd "$(dirname "$0")/.."

EXP_NAME="${1:?Укажите имя эксперимента}"
shift
LOG_DIR="logs/${EXP_NAME}"
mkdir -p "${LOG_DIR}"

export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

echo "=== [${EXP_NAME}] обучение ==="
python -u train.py --exp_name "${EXP_NAME}" "$@" 2>&1 | tee "${LOG_DIR}/train.log"

CKPT="$(ls "${LOG_DIR}"/model_*.pt | sort -V | tail -1)"
echo "=== [${EXP_NAME}] инференс: ${CKPT} ==="
python -u inference.py --headless --checkpoint "${CKPT}" --episodes 10 2>&1 | tee "${LOG_DIR}/inference.log"
