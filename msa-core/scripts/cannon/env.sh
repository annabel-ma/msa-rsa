# Source on a Cannon compute node (shared by every project): puts big caches on netscratch, not $HOME (95 GB quota).
# Override MSA_SCRATCH to use another lab's scratch.
export MSA_SCRATCH="${MSA_SCRATCH:-/n/netscratch/mweber_lab/Everyone/$USER/msa-rsa}"
export HF_HOME="$MSA_SCRATCH/hf"              # model weights (Qwen3.8-27B is ~54 GB)
export UV_CACHE_DIR="$MSA_SCRATCH/uv-cache"   # vLLM + torch wheels
export VLLM_CACHE_ROOT="$MSA_SCRATCH/vllm-cache"
export UV_LINK_MODE=copy                      # cache and project are on different filesystems
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$VLLM_CACHE_ROOT"
