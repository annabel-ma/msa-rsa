"""Where this project's data and outputs live."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # politeness-msa/
DATA = Path(os.environ.get("POLITE_DATA", PROJECT_ROOT / "data"))
OUTPUTS = Path(os.environ.get("POLITE_OUTPUTS", PROJECT_ROOT / "outputs"))
