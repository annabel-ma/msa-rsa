"""Locations shared by every application."""
from __future__ import annotations

import os
from pathlib import Path

CORE_ROOT = Path(__file__).resolve().parent.parent  # msa-core/
REPO_ROOT = CORE_ROOT.parent

# The MSA authors' release (https://github.com/lio-wong/msa-cogsci-2025-data) is a
# git submodule at the repository root. Override with MSA_DATA_ROOT.
DATA_ROOT = Path(os.environ.get("MSA_DATA_ROOT", REPO_ROOT / "msa-cogsci-2025-data"))
FRAME_PROMPTS = DATA_ROOT / "msa-frame-prompts"
EXAMPLE_SCENARIOS = DATA_ROOT / "example-scenarios"

# Where `npm install` may have put WebPPL (and .tools/node a local Node.js). The second
# entry is where it lived before this package existed.
WEBPPL_ROOTS = (CORE_ROOT, REPO_ROOT / "original-msa-replication")
