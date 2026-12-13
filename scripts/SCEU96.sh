#!/usr/bin/env bash
set -euo pipefail

# SCEU96: Weather, Electricity, Traffic, ETTh1/2, and ETTm1/2.
# H=96/192/336/720, with L=96.
# Adaptive: Weather, Electricity, ETTh1, ETTm1.
# Fixed 0.5 standard: ETTh2 H=96/192/336; ETTm2 H=96/192.
# Fixed 0.5 lag: ETTh2 H=720; ETTm2 H=336/720.
# Traffic uses SCEULatent with eight latent exogenous tokens.

GPU="${1:-1}"
SEED="${SEED:-2021}"
DATASETS="${DATASETS:-Weather Electricity Traffic ETTh1 ETTh2 ETTm1 ETTm2}"
HORIZONS="${HORIZONS:-96 192 336 720}"
OUTPUT_ROOT="$(pwd -P)/result/SCEU"

if command -v uv >/dev/null 2>&1; then PYTHON_CMD=(uv run python); else PYTHON_CMD=(python); fi

settings() {
  local data="$1" horizon="$2"
  MODEL_NAME="sceu_v32.SCEUV32"
  USE_ADAPTIVE=1
  LATENT_COUNT=0
  LAG_VARIANT=0
  BATCH=64
  case "$data" in
    Weather) BATCH=32 ;;
    Electricity) BATCH=4 ;;
    ETTh1|ETTm1) BATCH=64 ;;
    ETTh2)
      BATCH=64; USE_ADAPTIVE=0
      if [[ "$horizon" == 720 ]]; then MODEL_NAME="sceu_lag.SCEULag"; LAG_VARIANT=1; fi
      ;;
    ETTm2)
      BATCH=64; USE_ADAPTIVE=0
      if [[ "$horizon" == 336 || "$horizon" == 720 ]]; then MODEL_NAME="sceu_lag.SCEULag"; LAG_VARIANT=1; fi
      ;;
    Traffic)
      MODEL_NAME="sceu_latent.SCEULatent"; LATENT_COUNT=8
      case "$horizon" in
        96) BATCH=8 ;; 192) BATCH=16 ;; 336) BATCH=8 ;; 720) BATCH=4 ;;
        *) echo "Unsupported Traffic horizon: $horizon" >&2; exit 2 ;;
      esac
      ;;
    *) echo "Unsupported dataset: $data" >&2; exit 2 ;;
  esac
  SEQ_LEN=96; STATE=24; RMAX=1.0; MAX_UTILITY=0.5
}

run_one() {
  local data="$1" horizon="$2"
  settings "$data" "$horizon"
  local save_path="${OUTPUT_ROOT}/${data}/h${horizon}"
  if find "$save_path" -maxdepth 1 -name 'test_report*.csv' -print -quit 2>/dev/null | grep -q .; then
    echo "SKIP: ${data} H=${horizon}"; return
  fi
  local latent_arg="" lag_arg=""
  [[ "$LATENT_COUNT" != 0 ]] && latent_arg=",\"latent_count\":${LATENT_COUNT}"
  [[ "$LAG_VARIANT" == 1 ]] && lag_arg=',"use_null_utility":true,"use_lag_attention":true,"use_interaction_utility":true'
  echo "START: ${data} H=${horizon} model=${MODEL_NAME} GPU=${GPU}"
  "${PYTHON_CMD[@]}" ./scripts/run_benchmark.py \
    --config-path rolling_forecast_config.json \
    --data-name-list "${data}.csv" \
    --strategy-args "{\"horizon\":${horizon},\"target_channel\":[-1]}" \
    --model-name "${MODEL_NAME}" \
    --model-hyper-params "{\"batch_size\":${BATCH},\"correction_max\":${RMAX},\"correction_min\":0.1,\"d_ff\":128,\"d_model\":64,\"dropout\":0.0,\"e_layers\":1,\"exog_patch_sizes\":[4,8,24],\"horizon\":${horizon},\"infer_use_future\":1${latent_arg}${lag_arg},\"loss\":\"MAE\",\"lr\":0.0001,\"lradj\":\"type3\",\"max_utility_correction\":${MAX_UTILITY},\"moving_avg\":25,\"n_heads\":4,\"norm\":true,\"num_epochs\":50,\"patience\":5,\"seq_len\":${SEQ_LEN},\"state_window\":${STATE},\"target_patch_sizes\":[8,24,48],\"use_adaptive_correction\":${USE_ADAPTIVE},\"use_decomposition\":0,\"use_exog_trajectory\":1,\"use_target_patch\":1}" \
    --gpus "$GPU" --num-workers 1 --timeout 60000 \
    --seed "$SEED" --deterministic full --save-path "$save_path"
  echo "DONE: ${data} H=${horizon}"
}

for data in $DATASETS; do for horizon in $HORIZONS; do run_one "$data" "$horizon"; done; done
