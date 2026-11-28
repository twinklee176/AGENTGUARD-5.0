"""Dataset & Model Registry Service.

Inspects configured dataset paths on disk, synchronizes availability & trained model metadata,
and routes training/inference to the 5 separate ML pipelines without ever fabricating metrics.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from app.config import settings
from app.models.db_models import DatasetMetadata, ModelMetadata
from app.ml.hai.pipeline import scan_hai, train_and_evaluate_hai
from app.ml.swat.pipeline import scan_swat, train_and_evaluate_swat
from app.ml.visual.mvtec_ad import predict_mvtec_ad, scan_mvtec_ad, train_and_evaluate_mvtec_ad
from app.ml.visual.mvtec_loco import predict_mvtec_loco, scan_mvtec_loco, train_and_evaluate_mvtec_loco
from app.ml.visual.visa import predict_visa, scan_visa, train_and_evaluate_visa


SCANNERS = {
    "mvtec_ad": scan_mvtec_ad,
    "visa": scan_visa,
    "mvtec_loco": scan_mvtec_loco,
    "hai": scan_hai,
    "swat": scan_swat,
}


def sync_datasets_and_models(db: Session):
    datasets = db.query(DatasetMetadata).all()
    for ds in datasets:
        ds_path = Path(ds.path)
        scanner = SCANNERS.get(ds.dataset_id)
        if not scanner:
            continue
        info = scanner(ds_path)
        ds.availability_status = "AVAILABLE" if info.get("available") else "NOT AVAILABLE"
        ds.num_samples = int(info.get("num_samples", 0))
        ds.num_features = int(info.get("num_features", 0))
        ds.categories_json = json.dumps(info.get("categories", info.get("files", [])))
        if info.get("available") and ds.preprocessing_status == "PENDING":
            ds.preprocessing_status = "READY"
        elif not info.get("available"):
            ds.preprocessing_status = "PENDING"

        model = db.query(ModelMetadata).filter(ModelMetadata.dataset_id == ds.dataset_id).first()
        if model:
            # Verify artifact still exists on disk
            if model.artifact_path and Path(model.artifact_path).exists():
                model.status = "TRAINED"
                ds.model_status = "TRAINED"
                ds.training_status = "TRAINED"
            else:
                model.status = "NOT TRAINED"
                ds.model_status = "NOT TRAINED"
                ds.training_status = "TRAINING PENDING"
    db.commit()


def train_dataset_model(db: Session, dataset_id: str, category: Optional[str] = None) -> Dict[str, Any]:
    ds = db.query(DatasetMetadata).filter(DatasetMetadata.dataset_id == dataset_id).first()
    if not ds:
        raise KeyError(f"Unknown dataset '{dataset_id}'.")

    ds_path = Path(ds.path)
    models_dir = settings.MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)

    if dataset_id == "mvtec_ad":
        res = train_and_evaluate_mvtec_ad(ds_path, models_dir, category=category)
    elif dataset_id == "visa":
        res = train_and_evaluate_visa(ds_path, models_dir, category=category)
    elif dataset_id == "mvtec_loco":
        res = train_and_evaluate_mvtec_loco(ds_path, models_dir, category=category)
    elif dataset_id == "hai":
        res = train_and_evaluate_hai(ds_path, models_dir)
    elif dataset_id == "swat":
        res = train_and_evaluate_swat(ds_path, models_dir)
    else:
        raise ValueError(f"Unsupported dataset '{dataset_id}'.")

    now = datetime.now(timezone.utc)
    ds.availability_status = "AVAILABLE"
    ds.preprocessing_status = "COMPLETED"
    ds.training_status = "TRAINED"
    ds.model_status = "TRAINED"
    ds.evaluation_json = json.dumps(res["metrics"])

    model = db.query(ModelMetadata).filter(ModelMetadata.dataset_id == dataset_id).first()
    if model:
        model.artifact_path = res.get("artifact_path")
        model.status = "TRAINED"
        model.metrics_json = json.dumps(res["metrics"])
        model.last_trained_at = now
    db.commit()

    return res


def predict_visual_anomaly(
    dataset_id: str, image_bytes: bytes, category: Optional[str] = None
) -> Dict[str, Any]:
    models_dir = settings.MODELS_DIR
    if dataset_id == "mvtec_ad":
        return predict_mvtec_ad(image_bytes, models_dir, category=category)
    if dataset_id == "visa":
        return predict_visa(image_bytes, models_dir, category=category)
    if dataset_id == "mvtec_loco":
        return predict_mvtec_loco(image_bytes, models_dir, category=category)
    raise ValueError(f"Visual inspection not supported for dataset '{dataset_id}'.")
