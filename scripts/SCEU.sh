#!/usr/bin/env bash
set -euo pipefail

GPU="${1:-0}"

run_ett() {
  local data="$1" horizon="$2" batch="$3" variant="$4" adaptive="$5"
  python ./scripts/run_benchmark.py \
    --config-path "rolling_forecast_config.json" \
    --data-name-list "${data}.csv" \
    --strategy-args "{\"horizon\": ${horizon}, \"target_channel\": [-1]}" \
    --model-name "sceu.SCEU" \
    --model-hyper-params "{\"batch_size\":${batch},\"correction_max\":1.0,\"correction_min\":0.1,\"d_ff\":128,\"d_model\":64,\"dropout\":0.0,\"e_layers\":1,\"exog_patch_sizes\":[4,8,24],\"horizon\":${horizon},\"infer_use_future\":1,\"loss\":\"MAE\",\"lr\":0.0001,\"lradj\":\"type3\",\"max_utility_correction\":0.5,\"n_heads\":4,\"norm\":true,\"num_epochs\":50,\"patience\":5,\"seq_len\":96,\"state_window\":24,\"target_patch_sizes\":[8,24,48],\"use_adaptive_correction\":${adaptive},\"use_exog_trajectory\":1,\"use_interaction_utility\":1,\"use_lag_attention\":1,\"use_null_utility\":1,\"use_target_patch\":1,\"variant\":\"${variant}\"}" \
    --gpus "${GPU}" --num-workers 1 --timeout 60000 \
    --seed 2021 --deterministic full \
    --save-path "${data}/SCEU_h${horizon}"
}

for data in ETTh1 ETTm1; do
  for horizon in 96 192 336 720; do
    run_ett "${data}" "${horizon}" 64 standard 1
  done
done

run_ett ETTh2 96 64 standard 0
run_ett ETTh2 192 64 standard 0
run_ett ETTh2 336 64 standard 0
run_ett ETTh2 720 16 lag 0

run_ett ETTm2 96 64 standard 0
run_ett ETTm2 192 64 standard 0
run_ett ETTm2 336 32 lag 0
run_ett ETTm2 720 16 lag 0

GPU="${1:-0}"

run_one() {
  local data="$1" horizon="$2" batch="$3" variant="$4"
  python ./scripts/run_benchmark.py \
    --config-path "rolling_forecast_config.json" \
    --data-name-list "${data}.csv" \
    --strategy-args "{\"horizon\": ${horizon}, \"target_channel\": [-1]}" \
    --model-name "sceu.SCEU" \
    --model-hyper-params "{\"batch_size\":${batch},\"correction_max\":1.0,\"correction_min\":0.1,\"d_ff\":128,\"d_model\":64,\"dropout\":0.0,\"e_layers\":1,\"exog_patch_sizes\":[4,8,24],\"horizon\":${horizon},\"infer_use_future\":1,\"latent_count\":8,\"loss\":\"MAE\",\"lr\":0.0001,\"lradj\":\"type3\",\"max_utility_correction\":0.5,\"n_heads\":4,\"norm\":true,\"num_epochs\":50,\"patience\":5,\"seq_len\":96,\"state_window\":24,\"target_patch_sizes\":[8,24,48],\"use_adaptive_correction\":1,\"use_exog_trajectory\":1,\"use_target_patch\":1,\"variant\":\"${variant}\"}" \
    --gpus "${GPU}" --num-workers 1 --timeout 60000 \
    --save-path "${data}/SCEU_h${horizon}"
}

for data in Weather; do
  for horizon in 96 192 336 720; do run_one "${data}" "${horizon}" 64 standard; done
done
for horizon in 96 192 336 720; do run_one Electricity "${horizon}" 4 standard; done
run_one Traffic 96 8 latent
run_one Traffic 192 16 latent
run_one Traffic 336 8 latent
run_one Traffic 720 4 latent

GPU="${1:-0}"

run_one() {
  local data="$1" horizon="$2" variant="$3" adaptive="$4"
  if [[ "${horizon}" == "24" ]]; then
    seq_len=168; target_patches='[8,24,48]'; exog_patches='[4,8,24]'; state_window=24; batch=64
  else
    seq_len=720; target_patches='[24,48,96]'; exog_patches='[8,24,32]'; state_window=48; batch=16
  fi
  correction_max=1.0

  case "${data}:${horizon}" in
    NP:24)
      target_patches='[8,24]'; exog_patches='[4,8]'; state_window=24; correction_max=1.5
      ;;
    NP:360)
      target_patches='[24,48]'; exog_patches='[8,24]'; state_window=24; correction_max=1.5
      ;;
    DE:24)
      target_patches='[8,24]'; exog_patches='[4,8]'; state_window=12; correction_max=2.0
      ;;
    DE:360)
      target_patches='[24,48]'; exog_patches='[8,24]'; state_window=12; correction_max=2.0
      ;;
    PJM:24)
      target_patches='[8,24,48]'; exog_patches='[4,8,24]'; state_window=24; correction_max=1.75
      ;;
    PJM:360)
      target_patches='[24,48,96]'; exog_patches='[8,24,32]'; state_window=24; correction_max=2.0
      ;;
    FR:24)
      target_patches='[8,24]'; exog_patches='[4,8]'; state_window=24; correction_max=1.0
      ;;
    FR:360)
      target_patches='[12,24,48,96]'; exog_patches='[4,8,24,32]'; state_window=24; correction_max=1.0
      ;;
  esac

  python ./scripts/run_benchmark.py \
    --config-path "rolling_forecast_config.json" \
    --data-name-list "${data}.csv" \
    --strategy-args "{\"horizon\": ${horizon}, \"target_channel\": [-1]}" \
    --model-name "sceu.SCEU" \
    --model-hyper-params "{\"batch_size\":${batch},\"correction_max\":${correction_max},\"correction_min\":0.1,\"d_ff\":128,\"d_model\":64,\"dropout\":0.0,\"e_layers\":1,\"exog_patch_sizes\":${exog_patches},\"horizon\":${horizon},\"infer_use_future\":1,\"loss\":\"MAE\",\"lr\":0.0001,\"lradj\":\"type3\",\"max_utility_correction\":0.5,\"n_heads\":4,\"norm\":true,\"num_epochs\":50,\"patience\":5,\"seq_len\":${seq_len},\"state_window\":${state_window},\"target_patch_sizes\":${target_patches},\"use_adaptive_correction\":${adaptive},\"use_exog_trajectory\":1,\"use_target_patch\":1,\"variant\":\"${variant}\"}" \
    --gpus "${GPU}" --num-workers 1 --timeout 60000 \
    --save-path "${data}/SCEU_h${horizon}"
}

for data in BE DE FR PJM; do
  run_one "${data}" 24 standard 1
  run_one "${data}" 360 standard 1
done
run_one Energy 24 standard 0
run_one Energy 360 standard 0
run_one NP 24 standard 1
run_one NP 360 standard 1
