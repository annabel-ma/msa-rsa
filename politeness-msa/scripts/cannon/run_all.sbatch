#!/bin/bash
# The whole experiment with a model the installed vLLM supports. From politeness-msa/ (after `mkdir -p logs`):
#   sbatch -A mweber_lab scripts/cannon/run_all.sbatch [model] [extra options]   (default model qwen3.8-27b)
#   sbatch -A mweber_lab scripts/cannon/run_all.sbatch qwen3.8-27b --match state-mean-amazing -n 5   # a test
# Replies are cached, so a job that stops early can be submitted again to continue.
#SBATCH -J polite-all
#SBATCH -p mweber_gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../msa-core/scripts/cannon/env.sh
M="${1:-qwen3.8-27b}"; shift || true
uv sync -q --extra gpu
bash scripts/cannon/steps.sh "uv run --extra gpu polite" "--model $M" "$@"
echo "ALL DONE $(date)"
