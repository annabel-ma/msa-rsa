#!/bin/bash
# Run any `polite` command as a batch job. From politeness-msa/ (after `mkdir -p logs`):
#   sbatch -A mweber_lab scripts/cannon/run.sbatch msa --model qwen3.8-27b
#   sbatch -A mweber_lab scripts/cannon/run.sbatch lm cot --model qwen3.8-27b
# Several commands that share a loaded cache can also go in one job; see run_all.sbatch.
#SBATCH -J polite
#SBATCH -p mweber_gpu
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ../msa-core/scripts/cannon/env.sh
nvidia-smi -L 2>/dev/null || echo "no GPU on this node"
uv run --extra gpu polite "$@"
