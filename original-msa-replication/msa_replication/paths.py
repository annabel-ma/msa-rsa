"""Locations of the authors' data release and of our outputs."""
from __future__ import annotations

import os
from pathlib import Path

from msa_core.paths import DATA_ROOT, EXAMPLE_SCENARIOS

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent  # original-msa-replication/

HUMAN_EXPERIMENT = DATA_ROOT / "model-olympics-human-experiment"
LM_BASELINE_PROMPT = DATA_ROOT / "lm-only-baseline-prompts" / "lm-only-baseline-prompt"

OUTPUTS = Path(os.environ.get("MSA_OUTPUTS", PROJECT_ROOT / "outputs"))

# Material we wrote ourselves because it is not in the release.
OUR_RESOURCES = PROJECT_ROOT / "resources"
