#!/usr/bin/env bash
# Explicit commands only; sourcing this file starts no service or experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
operation="${1:?usage: aprs_test400.sh prepare|serve|smoke|evaluate|replay|stats EXP008|EXP011|EXP012|EXP014|EXP015|EXP016}"
experiment="${2:?experiment required}"
case "$experiment" in EXP008|EXP011|EXP012|EXP014|EXP015|EXP016) ;; *) echo 'unknown experiment' >&2; exit 2 ;; esac
shift 2
concurrency="${APRS_CONCURRENCY:-8}"
case "$concurrency" in 1|2|3|4|5|6|7|8|9|10) ;; *) echo 'APRS_CONCURRENCY must be 1..10' >&2; exit 2 ;; esac
case "$experiment" in EXP008) replay_port=8780 ;; EXP011) replay_port=8781 ;; EXP012) replay_port=8782 ;; EXP014) replay_port=8784 ;; EXP015) replay_port=8785 ;; EXP016) replay_port=8786 ;; esac
python_bin=/home/xiaofeng/miniconda3/envs/qwen_vl/bin/python
dataset=/home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV_400
deployment="$PWD/outputs/deployment/Test400_models/$experiment"
model="$deployment"
output="$PWD/outputs/evaluation/aprs-test/${experiment}_smallfov_test400_c${concurrency}_lightweight"
if [[ "$experiment" == EXP016 ]]; then
  dataset="$PWD/datasets/aprs_small_fov_clean/APRS_Test_SmallFOV_400_Clean"
  model="$PWD/outputs/training/EXP016_qwen3vl4b_aprs_small_fov_v5_lora_r64"
  output="$PWD/outputs/evaluation/aprs-test/EXP016_smallfov_test400_clean_c${concurrency}_lightweight"
fi
alias="aprs-${experiment,,}"
export PYTHONDONTWRITEBYTECODE=1
case "$operation" in
  prepare)
    [[ "$experiment" == EXP014 || "$experiment" == EXP015 ]]
    exec "$python_bin" -m tools.prepare_exp014_test400 "$experiment"
    ;;
  smoke)
    [[ "$experiment" == EXP014 || "$experiment" == EXP015 || "$experiment" == EXP016 ]]
    exec bash tools/aprs_test400.sh evaluate "$experiment" --task-list "$deployment/smoke5.json" --output "${output}_smoke5"
    ;;
  serve)
    exec env -u PYTHONPATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 \
      /home/xiaofeng/miniconda3/envs/qwen_vl/bin/vllm serve /home/xiaofeng/models/Qwen3-VL-4B-Instruct \
      --host 127.0.0.1 --port 9016 --served-model-name Qwen3-VL-4B-Instruct \
      --dtype bfloat16 --seed 42 --max-model-len 2048 --enforce-eager \
      --gpu-memory-utilization 0.82 --max-num-seqs "$concurrency" --generation-config vllm \
      --no-enable-prefix-caching --mm-processor-cache-gb 0 \
      --chat-template "$PWD/evaluation/aprs_qwen3_vl.jinja" --chat-template-content-format openai \
      --limit-mm-per-prompt '{"image":2,"video":0}' --enable-lora --max-lora-rank 64 \
      --lora-modules "$alias=$model/final_adapter"
    ;;
  evaluate)
    exec env PYTHONPATH="$PWD/.deps" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
      "$python_bin" -m evaluation.aprs_test benchmark --dataset "$dataset" \
      --task-list "$dataset/subsets/all_400.json" --model "$model" --served-model "$alias" \
      --base-url http://127.0.0.1:9016/v1 --concurrency "$concurrency" --output "$output" "$@"
    ;;
  replay)
    exec env PYTHONPATH="$PWD/.deps" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' \
      "$python_bin" -m evaluation.aprs_replay serve --directory "$output" --port "$replay_port" "$@"
    ;;
  stats)
    exec env PYTHONPATH="$PWD/.deps" CUDA_VISIBLE_DEVICES='' "$python_bin" -m evaluation.aprs_replay stats \
      --directory "$output" --dataset "$dataset"
    ;;
  *) echo 'unknown operation' >&2; exit 2 ;;
esac
