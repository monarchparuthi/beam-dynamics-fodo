"""Shared set-up for the simulation scripts: paths, style, key-number store."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # headless batch runs; notebooks keep the inline backend

from src.plotting import DATA_DIR, FIG_DIR, set_style  # noqa: E402

KEY_FILE = DATA_DIR / "key_numbers.json"

# Baseline beam (brief: 100 MeV protons). Normalised rms emittance 1 mm mrad.
EPS_N = 1.0e-6


def store(**values) -> None:
    """Merge numbers into results/data/key_numbers.json (used by the report)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    d = json.loads(KEY_FILE.read_text()) if KEY_FILE.exists() else {}
    for k, v in values.items():
        d[k] = float(v) if not isinstance(v, (str, bool)) else v
    KEY_FILE.write_text(json.dumps(d, indent=2, sort_keys=True))


set_style()
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
