#!/bin/bash
# Download a model's weights into the shared Hugging Face cache on scratch, using the container image's
# own huggingface_hub. Safe to rerun: finished files are skipped. Prints the revision downloaded.
#   download_model.sh IMAGE MODEL
# Set MODEL_REVISION to download a fixed revision (commit hash) instead of the latest.
# Run it as a CPU job before serving a large model the first time. Use --wrap, because sbatch
# runs a copy of a script from its spool folder, where env.sh can't be found. From the repo root:
#   sbatch -A mweber_lab -p mweber_compute -c 8 --mem 16G -t 12:00:00 -o download-%j.out \
#     --wrap "bash msa-core/scripts/cannon/download_model.sh docker://vllm/vllm-openai:qwen4 Qwen/Qwen4-35B-A3B"
set -euo pipefail
IMAGE="$1"; MODEL="$2"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
RUN=$(command -v apptainer || command -v singularity) || { echo "neither apptainer nor singularity found" >&2; exit 1; }
export APPTAINER_CACHEDIR="$MSA_SCRATCH/apptainer-cache" SINGULARITY_CACHEDIR="$MSA_SCRATCH/apptainer-cache"
SIF="$MSA_SCRATCH/images/$(echo "${IMAGE#docker://}" | tr '/:' '__').sif"
mkdir -p "$(dirname "$SIF")" "$APPTAINER_CACHEDIR"
[ -f "$SIF" ] || { "$RUN" pull "$SIF.part" "$IMAGE" && mv "$SIF.part" "$SIF"; }
echo "[download] $MODEL@${MODEL_REVISION:-main} -> $HF_HOME ($(date))"
"$RUN" exec --cleanenv --bind /n/netscratch --env HF_HOME="$HF_HOME" --env HF_XET_HIGH_PERFORMANCE=1 "$SIF" \
  python3 -c "
import sys
from huggingface_hub import snapshot_download
path = snapshot_download(sys.argv[1], revision=sys.argv[2] or None, max_workers=16)
print('[download] done:', path)" "$MODEL" "${MODEL_REVISION:-}"
echo "[download] finished $(date)"
