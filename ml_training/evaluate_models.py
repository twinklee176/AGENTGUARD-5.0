"""Evaluate availability and model metrics across all 5 separate datasets."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.database import Base, SessionLocal, engine
from app.ml.registry import sync_datasets_and_models
from app.models.db_models import DatasetMetadata, ModelMetadata
from app.services.seeder import seed_database


def main():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_database(db)
        sync_datasets_and_models(db)
        report = []
        for ds in db.query(DatasetMetadata).order_by(DatasetMetadata.dataset_id).all():
            m = db.query(ModelMetadata).filter(ModelMetadata.dataset_id == ds.dataset_id).first()
            report.append(
                {
                    "dataset": ds.name,
                    "availability": ds.availability_status,
                    "samples": ds.num_samples,
                    "model_status": m.status if m else "NOT TRAINED",
                    "metrics": json.loads(m.metrics_json) if m else {"status": "NOT EVALUATED"},
                }
            )
        print(json.dumps(report, indent=2))
    finally:
        db.close()


if __name__ == "__main__":
    main()
