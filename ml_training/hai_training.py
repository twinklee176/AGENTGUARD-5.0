"""Standalone CLI training script for HAI ICS Time-Series Dataset."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.config import settings
from app.ml.hai.pipeline import train_and_evaluate_hai


if __name__ == "__main__":
    res = train_and_evaluate_hai(settings.DATA_DIR / "hai", settings.MODELS_DIR)
    print(json.dumps(res, indent=2))
