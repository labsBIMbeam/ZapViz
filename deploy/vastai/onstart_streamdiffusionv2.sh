#!/usr/bin/env bash
set -euo pipefail

MODEL_PROFILE="${MODEL_PROFILE:-core}"

if [ -z "${MODELS_ROOT:-}" ]; then
  if [ -d /data ]; then
    MODELS_ROOT="/data/StreamDiffusionV2"
  else
    MODELS_ROOT="/workspace/StreamDiffusionV2"
  fi
fi

if [ -z "${LOG_DIR:-}" ]; then
  if [ -d /data ]; then
    LOG_DIR="/data/logs"
  else
    LOG_DIR="/workspace/logs"
  fi
fi

APP_LOG="${APP_LOG:-${LOG_DIR}/streamdiffusionv2.log}"
SETUP_LOG="${SETUP_LOG:-${LOG_DIR}/streamdiffusionv2_setup.log}"

mkdir -p "${MODELS_ROOT}" "${LOG_DIR}"

{
  echo "== StreamDiffusionV2 Vast.ai setup =="
  date -Is
  echo "MODELS_ROOT=${MODELS_ROOT}"
  echo "MODEL_PROFILE=${MODEL_PROFILE}"
  nvidia-smi || true
} | tee -a "${SETUP_LOG}"

needs_core_models() {
  [ ! -f "${MODELS_ROOT}/wan_models/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth" ] \
    || [ ! -f "${MODELS_ROOT}/ckpts/wan_causal_dmd_v2v/model.pt" ] \
    || [ ! -f "${MODELS_ROOT}/ckpts/taew2_1.pth" ]
}

if needs_core_models; then
  echo "Downloading StreamDiffusionV2 models..." | tee -a "${SETUP_LOG}"
  MODELS_ROOT="${MODELS_ROOT}" \
    MODEL_PROFILE="${MODEL_PROFILE}" \
    streamdiffusionv2-entrypoint download-models 2>&1 | tee -a "${SETUP_LOG}"
else
  echo "Model files already present; skipping download." | tee -a "${SETUP_LOG}"
fi

pkill -f "demo/main.py.*--port ${PORT:-7860}" 2>/dev/null || true

echo "Starting StreamDiffusionV2 demo..." | tee -a "${SETUP_LOG}"
nohup env \
  MODELS_ROOT="${MODELS_ROOT}" \
  HOST="${HOST:-0.0.0.0}" \
  PORT="${PORT:-7860}" \
  GPU_IDS="${GPU_IDS:-0}" \
  NUM_GPUS="${NUM_GPUS:-1}" \
  MODEL_TYPE="${MODEL_TYPE:-T2V-1.3B}" \
  STEP="${STEP:-1}" \
  USE_TAEHV="${USE_TAEHV:-1}" \
  STARTUP_TIMEOUT_SECONDS="${STARTUP_TIMEOUT_SECONDS:-900}" \
  TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}" \
  OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" \
  MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" \
  CUDA_MODULE_LOADING="${CUDA_MODULE_LOADING:-LAZY}" \
  PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  streamdiffusionv2-entrypoint demo >"${APP_LOG}" 2>&1 &

echo "App log: ${APP_LOG}" | tee -a "${SETUP_LOG}"
echo "Setup log: ${SETUP_LOG}" | tee -a "${SETUP_LOG}"
