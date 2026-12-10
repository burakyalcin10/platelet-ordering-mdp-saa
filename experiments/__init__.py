"""Experiment scripts. Run from the repository root, e.g. ``python -m experiments.exp_gap``."""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
