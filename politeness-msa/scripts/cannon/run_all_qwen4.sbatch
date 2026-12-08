#!/bin/bash
# The whole experiment with Qwen4-35B-A3B, which needs the vllm/vllm-openai:qwen4 image.
# From politeness-msa/ (after `mkdir -p logs`):
#   sbatch -A mweber_lab scripts/cannon/run_all_qwen4.sbatch                  # everything
#   sbatch -A mweber_lab scripts/cannon/run_all_qwen4.sbatch --match state-mean-amazing -n 5   # a test
#   sbatch -A mweber_lab --export=ALL,MODEL_OPTS=--thinking scripts/cannon/run_all_qwen4.sbatch   # thinking on
# MODEL_OPTS go with --model everywhere, including the output folder name (e.g. Qwen__Qwen4-35B-A3B-thinking).
# Extra arguments go to every msa and lm command (see steps.sh). The first run pulls the image and the
# weights (about 115 GB) into scratch. Replies are cached, so a stopped job can be resubmitted.
#SBATCH -J polite-qwen4
#SBATCH -p mweber_gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../msa-core/scripts/cannon/env.sh
# The revision every Qwen4 result so far used; without this, a newer upload would be served.
export MODEL_REVISION="${MODEL_REVISION:-849378c8db0d4537b7c6731738147378729d8920}"
uv sync -q --inexact  # add what is missing, never remove (another job may need vLLM)
# Serving options from the vLLM recipe for one H200, full precision, text only.
bash ../msa-core/scripts/cannon/with_vllm_server.sh docker://vllm/vllm-openai:qwen4 Qwen/Qwen4-35B-A3B \
  --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 65536 \
  --disable-flashinfer-autotune --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
  --reasoning-parser qwen4 --language-model-only -- \
  bash scripts/cannon/steps.sh "uv run polite" "--backend server --model qwen4-35b-a3b ${MODEL_OPTS:-}" "$@"
echo "ALL DONE $(date)"
