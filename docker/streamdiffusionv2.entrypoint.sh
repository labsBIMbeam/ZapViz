#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${APP_DIR:-/opt/StreamDiffusionV2}"
MODELS_ROOT="${MODELS_ROOT:-/models}"

truthy() {
  case "$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

die() {
  printf 'streamdiffusionv2: %s\n' "$*" >&2
  exit 1
}

need_file() {
  [ -f "$1" ] || die "missing required file: $1"
}

need_dir() {
  [ -d "$1" ] || die "missing required directory: $1"
}

patch_startup_timeout() {
  if [ -z "${STARTUP_TIMEOUT_SECONDS:-}" ]; then
    return
  fi

  python - <<'PY'
import os
from pathlib import Path

path = Path("/opt/StreamDiffusionV2/demo/vid2vid.py")
timeout = os.environ["STARTUP_TIMEOUT_SECONDS"]
text = path.read_text()
old = "STARTUP_TIMEOUT_SECONDS = 180.0"
new = f'STARTUP_TIMEOUT_SECONDS = float(os.getenv("STARTUP_TIMEOUT_SECONDS", "{timeout}"))'
if old in text:
    path.write_text(text.replace(old, new))
PY
}

link_models() {
  mkdir -p "${MODELS_ROOT}/wan_models" "${MODELS_ROOT}/ckpts"
  rm -rf "${APP_DIR}/wan_models" "${APP_DIR}/ckpts"
  ln -sfn "${MODELS_ROOT}/wan_models" "${APP_DIR}/wan_models"
  ln -sfn "${MODELS_ROOT}/ckpts" "${APP_DIR}/ckpts"
}

resolve_model_paths() {
  MODEL_TYPE="${MODEL_TYPE:-T2V-1.3B}"

  case "${MODEL_TYPE}" in
    T2V-14B)
      DEFAULT_MODEL_DIR="${APP_DIR}/wan_models/Wan2.1-T2V-14B"
      DEFAULT_CONFIG_PATH="${APP_DIR}/configs/wan_causal_dmd_v2v_14b.yaml"
      DEFAULT_CHECKPOINT_FOLDER="${APP_DIR}/ckpts/wan_causal_dmd_v2v_14b"
      ;;
    T2V-1.3B)
      DEFAULT_MODEL_DIR="${APP_DIR}/wan_models/Wan2.1-T2V-1.3B"
      DEFAULT_CONFIG_PATH="${APP_DIR}/configs/wan_causal_dmd_v2v.yaml"
      DEFAULT_CHECKPOINT_FOLDER="${APP_DIR}/ckpts/wan_causal_dmd_v2v"
      ;;
    *)
      die "unsupported MODEL_TYPE '${MODEL_TYPE}'. Use T2V-1.3B or T2V-14B."
      ;;
  esac

  if truthy "${FAST:-0}" && [ "${MODEL_TYPE}" = "T2V-1.3B" ]; then
    DEFAULT_CONFIG_PATH="${APP_DIR}/configs/wan_causal_dmd_v2v_fast.yaml"
  fi

  MODEL_DIR="${MODEL_DIR:-$DEFAULT_MODEL_DIR}"
  CONFIG_PATH="${CONFIG_PATH:-$DEFAULT_CONFIG_PATH}"
  CHECKPOINT_FOLDER="${CHECKPOINT_FOLDER:-$DEFAULT_CHECKPOINT_FOLDER}"
}

validate_model_files() {
  need_dir "${MODEL_DIR}"
  need_file "${CONFIG_PATH}"
  need_file "${CHECKPOINT_FOLDER}/model.pt"

  if truthy "${USE_TAEHV:-0}" || truthy "${FAST:-0}"; then
    need_file "${APP_DIR}/ckpts/taew2_1.pth"
  fi
}

gpu_runtime_args() {
  local gpu_ids="${GPU_IDS:-0}"
  local count="${NUM_GPUS:-}"
  local local_ids

  if [ -z "${count}" ]; then
    IFS=',' read -r -a gpu_array <<< "${gpu_ids}"
    count="${#gpu_array[@]}"
  fi

  [ "${count}" -gt 0 ] || die "NUM_GPUS must be greater than 0"
  local_ids="$(seq 0 "$((count - 1))" | paste -sd, -)"
  printf '%s %s' "${count}" "${local_ids}"
}

run_demo() {
  link_models
  patch_startup_timeout
  resolve_model_paths
  validate_model_files

  local flags=()
  if truthy "${USE_TAEHV:-0}"; then
    flags+=(--use_taehv)
  fi
  if truthy "${USE_TENSORRT:-0}"; then
    flags+=(--use_tensorrt)
  fi
  if truthy "${FAST:-0}"; then
    flags+=(--fast)
  fi

  cd "${APP_DIR}"
  read -r num_gpus gpu_ids_local <<< "$(gpu_runtime_args)"
  CUDA_VISIBLE_DEVICES="${GPU_IDS:-0}" python demo/main.py \
    --host "${HOST:-0.0.0.0}" \
    --port "${PORT:-7860}" \
    --num_gpus "${num_gpus}" \
    --gpu_ids "${gpu_ids_local}" \
    --step "${STEP:-2}" \
    --model_type "${MODEL_TYPE:-T2V-1.3B}" \
    --config_path "${CONFIG_PATH}" \
    --checkpoint_folder "${CHECKPOINT_FOLDER}" \
    "${flags[@]}"
}

case "${1:-demo}" in
  demo)
    run_demo
    ;;
  download-models)
    python /usr/local/bin/download_streamdiffusionv2_models.py \
      --models-root "${MODELS_ROOT}" \
      --profile "${MODEL_PROFILE:-core}"
    ;;
  bash|sh)
    exec "$@"
    ;;
  *)
    exec "$@"
    ;;
esac
