#!/usr/bin/env bash
set -euo pipefail

# SCEU168720: six market/energy datasets at H=24 and H=360.
# H=24 uses L=168; H=360 uses L=720.
# Energy uses fixed response range 0.5 (use_adaptive_correction=0).
# Energy uses adaptive range at H=24 and fixed response range 0.5 at H=360.

GPU="${1:-1}"
SEED="${SEED:-2021}"
DATASETS="${DATASETS:-BE DE Energy FR NP PJM}"
HORIZONS="${HORIZONS:-24 360}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$(pwd -P)/SCEU168720_results}"
OUTPUT_ROOT="$(pwd -P)/result/SCEU"

if command -v uv >/dev/null 2>&1; then PYTHON_CMD=(uv run python); else PYTHON_CMD=(python); fi

settings() {
  local data="$1" horizon="$2"
  USE_ADAPTIVE=1; MAX_UTILITY=0.5
  case "${data}:${horizon}" in
    BE:24)      K=3; STATE=24; RMAX=1.0 ;;
    BE:360)     K=3; STATE=48; RMAX=1.0 ;;
    DE:24|DE:360) K=2; STATE=12; RMAX=2.0 ;;
    Energy:24) K=4; STATE=24; RMAX=1.0 ;;
    Energy:24|Energy:360) K=4; STATE=24; RMAX=1.0; USE_ADAPTIVE=0 ;;
    Energy:360) K=4; STATE=24; RMAX=1.0; USE_ADAPTIVE=0 ;;
    FR:24)      K=2; STATE=24; RMAX=1.0 ;;
    FR:360)     K=4; STATE=24; RMAX=1.0 ;;
    NP:24|NP:360) K=2; STATE=24; RMAX=1.5 ;;
    PJM:24)     K=3; STATE=24; RMAX=1.75 ;;
    PJM:360)    K=3; STATE=24; RMAX=2.0 ;;
    *) echo "Unsupported combination: ${data} H=${horizon}" >&2; exit 2 ;;
  esac
  if [[ "$horizon" == 24 ]]; then
    SEQ_LEN=168; BATCH=64
    case "$K" in
      2) TARGET='[8,24]'; EXOG='[4,8]' ;;
      3) TARGET='[8,24,48]'; EXOG='[4,8,24]' ;;
      4) TARGET='[4,8,24,48]'; EXOG='[2,4,8,24]' ;;
    esac
  else
    SEQ_LEN=720; BATCH=16
    case "$K" in
      2) TARGET='[24,48]'; EXOG='[8,24]' ;;
      3) TARGET='[24,48,96]'; EXOG='[8,24,32]' ;;
      4) TARGET='[12,24,48,96]'; EXOG='[4,8,24,32]' ;;
    esac
  fi
}

run_one() {
  local data="$1" horizon="$2"
  settings "$data" "$horizon"
  local mode=adaptive
  [[ "$USE_ADAPTIVE" == 0 ]] && mode=fixed05
  local tag="${RMAX//./p}"
  local save_path="${OUTPUT_ROOT}/${data}/SCEUV32_SCEU168720_${mode}_k${K}_ws${STATE}_rmax${tag}_h${horizon}_s${SEED}"
  local save_path="${OUTPUT_ROOT}/${data}/h${horizon}"
  if find "$save_path" -maxdepth 1 -name 'test_report*.csv' -print -quit 2>/dev/null | grep -q .; then
    echo "SKIP: ${data} H=${horizon} (${mode})"; return
  fi
  echo "START: ${data} H=${horizon} L=${SEQ_LEN} K=${K} state=${STATE} rmax=${RMAX} mode=${mode} GPU=${GPU}"
  "${PYTHON_CMD[@]}" ./scripts/run_benchmark.py \
    --config-path rolling_forecast_config.json \
    --data-name-list "${data}.csv" \
    --strategy-args "{\"horizon\":${horizon},\"target_channel\":[-1]}" \
    --model-name sceu_v32.SCEUV32 \
    --model-hyper-params "{\"batch_size\":${BATCH},\"correction_max\":${RMAX},\"correction_min\":0.1,\"d_ff\":128,\"d_model\":64,\"dropout\":0.0,\"e_layers\":1,\"exog_patch_sizes\":${EXOG},\"horizon\":${horizon},\"infer_use_future\":1,\"loss\":\"MAE\",\"lr\":0.0001,\"lradj\":\"type3\",\"max_utility_correction\":${MAX_UTILITY},\"moving_avg\":25,\"n_heads\":4,\"norm\":true,\"num_epochs\":50,\"patience\":5,\"seq_len\":${SEQ_LEN},\"state_window\":${STATE},\"target_patch_sizes\":${TARGET},\"use_adaptive_correction\":${USE_ADAPTIVE},\"use_decomposition\":0,\"use_exog_trajectory\":1,\"use_target_patch\":1}" \
    --gpus "$GPU" --num-workers 1 --timeout 60000 \
    --seed "$SEED" --deterministic full --save-path "$save_path"
  echo "DONE: ${data} H=${horizon} (${mode})"
}

for data in $DATASETS; do for horizon in $HORIZONS; do run_one "$data" "$horizon"; done; done