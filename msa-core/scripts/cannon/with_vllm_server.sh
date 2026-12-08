#!/bin/bash
# Serve a model from a vLLM container image on this node, run a command against it, then stop the server.
# For models that need a newer vLLM than the one installed with `uv sync --extra gpu`.
#
#   with_vllm_server.sh IMAGE MODEL [vllm serve options ...] -- COMMAND ...
#
# The command can reach the server at $VLLM_BASE_URL (also passed as --base-url if you use $BASE_URL_ARGS).
# Example, from politeness-msa/ inside a GPU job:
#   bash ../msa-core/scripts/cannon/with_vllm_server.sh docker://vllm/vllm-openai:qwen4 Qwen/Qwen4-35B-A3B \
#        --trust-remote-code --language-model-only --reasoning-parser qwen4 -- \
#        uv run polite msa --backend server --model qwen4-35b-a3b
set -euo pipefail
IMAGE="$1"; MODEL="$2"; shift 2
SERVE=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do SERVE+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "usage: $0 IMAGE MODEL [vllm serve options] -- COMMAND" >&2; exit 2; }
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

# Cannon has singularity; newer systems call it apptainer. Same commands either way.
RUN=$(command -v apptainer || command -v singularity) || { echo "neither apptainer nor singularity found" >&2; exit 1; }

# Pull the image once into scratch (several GB), not into the home directory.
export APPTAINER_CACHEDIR="$MSA_SCRATCH/apptainer-cache" SINGULARITY_CACHEDIR="$MSA_SCRATCH/apptainer-cache"
SIF="$MSA_SCRATCH/images/$(echo "${IMAGE#docker://}" | tr '/:' '__').sif"
mkdir -p "$(dirname "$SIF")" "$APPTAINER_CACHEDIR"
if [ ! -f "$SIF" ]; then
  echo "[server] pulling $IMAGE -> $SIF"
  "$RUN" pull "$SIF.part" "$IMAGE" && mv "$SIF.part" "$SIF"
fi

# Download the weights first: vLLM's frontend gives up if the engine takes more than ten minutes
# to start, and a first download of a large model takes far longer. Finished files are skipped.
bash "$(dirname "${BASH_SOURCE[0]}")/download_model.sh" "$IMAGE" "$MODEL"

PORT=$(( 20000 + RANDOM % 20000 ))
export VLLM_BASE_URL="http://127.0.0.1:$PORT/v1"
LOG="${SLURM_SUBMIT_DIR:-.}/logs/vllm-server-${SLURM_JOB_ID:-local}.log"
mkdir -p "$(dirname "$LOG")"
echo "[server] starting $MODEL@${MODEL_REVISION:-main} on port $PORT (log: $LOG)"
"$RUN" exec --nv --cleanenv \
  --bind /n/netscratch --env HF_HOME="$HF_HOME" --env VLLM_CACHE_ROOT="$VLLM_CACHE_ROOT" --env VLLM_USE_RUST_FRONTEND=1 \
  "$SIF" vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" \
  ${MODEL_REVISION:+--revision "$MODEL_REVISION" --tokenizer-revision "$MODEL_REVISION"} "${SERVE[@]}" > "$LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT

# Wait for the server (the first start downloads the weights, so allow an hour).
for i in $(seq 720); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
  if ! kill -0 $SERVER 2>/dev/null; then echo "[server] exited early; last lines of $LOG:" >&2; tail -30 "$LOG" >&2; exit 1; fi
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "[server] not ready after an hour" >&2; tail -30 "$LOG" >&2; exit 1; }
echo "[server] ready after $(( i * 5 ))s"
"$@"
