#!/bin/bash
# One-time setup. Run on a compute node (not a login node), e.g. inside an salloc/srun session.
set -euo pipefail
source "$(dirname "$0")/env.sh"

uv sync --extra gpu

bash ../msa-core/scripts/cannon/install-webppl.sh

uv run python -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available())"
uv run msa-rep msa --example-scenario e1-e2/tug-of-war --backend replay:e1-e2/tug-of-war -n 1 --samples 100 --out outputs/replay-test
