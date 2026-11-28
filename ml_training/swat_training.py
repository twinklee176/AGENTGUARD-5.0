"""Standalone CLI training script for SWaT ICS Validation Dataset."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.config import settings
from app.ml.swat.pipeline import train_and_evaluate_swat


if __name__ == "__main__":
    res = train_and_evaluate_swat(settings.DATA_DIR / "swat", settings.MODELS_DIR)
    print(json.dumps(res, indent=2))
