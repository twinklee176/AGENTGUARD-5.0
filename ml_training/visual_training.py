"""Standalone CLI training script for Visual Anomaly Models (MVTec AD, VisA, MVTec LOCO AD)."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.config import settings
from app.ml.visual.mvtec_ad import train_and_evaluate_mvtec_ad
from app.ml.visual.mvtec_loco import train_and_evaluate_mvtec_loco
from app.ml.visual.visa import train_and_evaluate_visa


def main():
    parser = argparse.ArgumentParser(description="Train separate visual anomaly detection models.")
    parser.add_argument("--dataset", required=True, choices=["mvtec_ad", "visa", "mvtec_loco"])
    parser.add_argument("--category", default=None)
    args = parser.parse_args()

    data_dir = settings.DATA_DIR / args.dataset
    models_dir = settings.MODELS_DIR

    if args.dataset == "mvtec_ad":
        res = train_and_evaluate_mvtec_ad(data_dir, models_dir, category=args.category)
    elif args.dataset == "visa":
        res = train_and_evaluate_visa(data_dir, models_dir, category=args.category)
    else:
        res = train_and_evaluate_mvtec_loco(data_dir, models_dir, category=args.category)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
