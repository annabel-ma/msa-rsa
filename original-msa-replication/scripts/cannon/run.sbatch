#!/bin/bash
# Run any msa-rep command as a batch job. Pass the account and, if needed, GPU overrides on the sbatch line:
# From original-msa-replication/ (after `mkdir -p logs`):
#   sbatch -A mweber_lab scripts/cannon/run.sbatch msa -e e1 --model qwen3.8-27b
#   sbatch -A mweber_lab --gres=gpu:nvidia_h200:2 scripts/cannon/run.sbatch msa -e e1 --model llama-3.1-70b --tp 2
# Defaults to the lab partition (mweber_gpu: 4x H200 per node, 14-day limit); use -p gpu for shared A100s.
#SBATCH -J msa-rep
#SBATCH -p mweber_gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/cannon/env.sh" 2>/dev/null || source scripts/cannon/env.sh
nvidia-smi -L 2>/dev/null || echo "no GPU on this node"
uv run msa-rep "$@"
