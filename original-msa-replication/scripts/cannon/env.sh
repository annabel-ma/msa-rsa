# Source on a Cannon compute node. Shared settings are in msa-core; this also moves to the project folder.
source "$(dirname "${BASH_SOURCE[0]}")/../../../msa-core/scripts/cannon/env.sh"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."     # original-msa-replication/
