"""Dataset & Model Registry Service for AGENTGUARD 5.0 (9-Dataset Architecture).

Bridges `ml_training/` discovery, sequential training, evaluation, and inference
with lazy imports so FastAPI startup remains fast and responsive.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.config import BASE_DIR, settings
from app.database import SessionLocal
from app.models.db_models import DatasetMetadata, ModelMetadata

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml_training.dataset_discovery import discover_all_datasets, get_disk_space_info  # noqa: E402
from ml_training.evaluate_models import generate_consolidated_report  # noqa: E402
from ml_training.training_manager import TrainingManager  # noqa: E402


_training_manager: Optional[TrainingManager] = None


def get_training_manager() -> TrainingManager:
    global _training_manager
    if _training_manager is None:
        _training_manager = TrainingManager(settings.DATA_DIR, settings.MODELS_DIR)
    return _training_manager


def _read_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def sync_datasets_and_models(db: Session) -> Dict[str, Any]:
    datasets = db.query(DatasetMetadata).all()
    custom_paths = {d.dataset_id: d.path for d in datasets if d.path}
    discovery = discover_all_datasets(settings.DATA_DIR, custom_paths=custom_paths)
    by_id = {d["dataset_id"]: d for d in discovery["datasets"]}
    tm = get_training_manager()
    jobs = tm.get_all_job_statuses()

    for ds in datasets:
        info = by_id.get(ds.dataset_id)
        if not info:
            continue
        ds.availability_status = info["availability_status"]
        ds.resolved_path = info["resolved_path"]
        ds.status_reason = info["status_reason"]
        ds.next_action = info["next_action"]
        ds.size_mb = float(info["size_mb"])
        ds.num_samples = int(info["num_samples"])
        ds.num_classes = int(info["num_classes"])
        ds.class_distribution_json = json.dumps(info["class_distribution"])
        ds.num_features = int(info["num_features"])
        ds.train_count = int(info["train_count"])
        ds.val_count = int(info["val_count"])
        ds.test_count = int(info["test_count"])
        ds.annotations_available = bool(info["annotations_available"])
        ds.annotation_detail = info["annotation_detail"]
        if info["class_distribution"]:
            ds.categories_json = json.dumps(list(info["class_distribution"].keys()))
        ds.preprocessing_status = "READY" if info["availability_status"] != "NOT DOWNLOADED" else "PENDING"

        m_dir = settings.MODELS_DIR / ds.dataset_id
        meta_json = _read_json_if_exists(m_dir / "model_metadata.json")
        eval_json = _read_json_if_exists(m_dir / "evaluation_results.json")
        cfg_json = _read_json_if_exists(m_dir / "training_config.json")

        artifact = meta_json.get("artifact_path")
        has_artifact = bool(artifact and Path(artifact).exists())
        job_state = jobs.get(ds.dataset_id, {})

        if job_state.get("status") in ("QUEUED", "TRAINING"):
            ds.training_status = "TRAINING"
        elif ds.availability_status == "NOT DOWNLOADED":
            ds.training_status = "NOT DOWNLOADED"
        elif has_artifact:
            ds.training_status = "COMPLETED"
            ds.model_status = "TRAINED"
            ds.is_sampled = bool(cfg_json.get("is_sampled", False))
            if eval_json:
                ds.evaluation_json = json.dumps(eval_json.get("test_metrics") or eval_json.get("metrics") or eval_json)
        elif job_state.get("status") == "FAILED":
            ds.training_status = "FAILED"
        else:
            ds.training_status = "NOT STARTED"
            ds.model_status = "NOT TRAINED"

        model = db.query(ModelMetadata).filter(ModelMetadata.dataset_id == ds.dataset_id).first()
        if model:
            if has_artifact:
                model.artifact_path = artifact
                model.confusion_matrix_path = meta_json.get("confusion_matrix_path")
                model.status = "COMPLETED"
                model.version = meta_json.get("version", model.version)
                model.algorithm = meta_json.get("algorithm", model.algorithm)
                model.is_sampled = bool(cfg_json.get("is_sampled", False))
                model.duration_seconds = eval_json.get("duration_seconds") or meta_json.get("duration_seconds")
                model.is_loaded = tm.is_model_loaded(ds.dataset_id)
                if eval_json:
                    model.metrics_json = json.dumps(eval_json.get("test_metrics") or eval_json.get("metrics") or eval_json)
                if meta_json.get("last_trained_at"):
                    try:
                        model.last_trained_at = datetime.fromisoformat(meta_json["last_trained_at"])
                    except Exception:
                        pass
            else:
                model.status = "NOT TRAINED"
                model.artifact_path = None
                model.is_loaded = False

    db.commit()
    return discovery


def start_training_jobs(
    dataset_ids: List[str],
    params: Dict[str, Any],
    background: bool = True,
) -> Dict[str, Any]:
    tm = get_training_manager()

    def _on_finish(_did: str, _res: Dict[str, Any]):
        db = SessionLocal()
        try:
            sync_datasets_and_models(db)
        finally:
            db.close()

    return tm.start_sequential_training(dataset_ids, params, on_finish=_on_finish, background=background)


def evaluate_saved_model(db: Session, dataset_id: str) -> Dict[str, Any]:
    m_dir = settings.MODELS_DIR / dataset_id
    eval_path = m_dir / "evaluation_results.json"
    if not eval_path.exists():
        return {"dataset_id": dataset_id, "status": "NOT EVALUATED", "message": "No saved evaluation results found."}
    sync_datasets_and_models(db)
    return _read_json_if_exists(eval_path)


def load_unload_model(db: Session, dataset_id: str, load: bool = True) -> Dict[str, Any]:
    tm = get_training_manager()
    res = tm.load_model(dataset_id) if load else tm.unload_model(dataset_id)
    model = db.query(ModelMetadata).filter(ModelMetadata.dataset_id == dataset_id).first()
    if model:
        model.is_loaded = bool(res["loaded"])
        db.commit()
    return res


def get_consolidated_report() -> Dict[str, Any]:
    return generate_consolidated_report(settings.DATA_DIR, settings.MODELS_DIR)


def get_disk_status() -> Dict[str, Any]:
    return get_disk_space_info(settings.DATA_DIR)


def predict_visual_anomaly(
    dataset_id: str, image_bytes: bytes, category: Optional[str] = None
) -> Dict[str, Any]:
    if dataset_id not in ("neu_surface_defect", "gc10det"):
        raise ValueError(
            f"Visual inspection supports only 'neu_surface_defect' and 'gc10det' (got '{dataset_id}')."
        )
    tm = get_training_manager()
    m_dir = settings.MODELS_DIR / dataset_id
    if not tm.is_model_loaded(dataset_id):
        return {
            "model_available": False,
            "status": "MODEL_UNAVAILABLE",
            "message": f"Model for '{dataset_id}' is not trained or is currently unloaded.",
        }

    if dataset_id == "neu_surface_defect":
        from ml_training.visual_classification_training import predict_visual_classification
        return predict_visual_classification(image_bytes, m_dir)
    from ml_training.object_detection_training import predict_gc10det
    return predict_gc10det(image_bytes, m_dir)


def predict_predictive_maintenance(dataset_id: str, sensor_payload: Dict[str, Any]) -> Dict[str, Any]:
    if dataset_id not in ("ai4i", "nasa_cmapss"):
        raise ValueError(
            f"Predictive maintenance supports only 'ai4i' and 'nasa_cmapss' (got '{dataset_id}')."
        )
    tm = get_training_manager()
    m_dir = settings.MODELS_DIR / dataset_id
    if not tm.is_model_loaded(dataset_id):
        return {
            "model_available": False,
            "status": "NOT EVALUATED",
            "message": f"Predictive maintenance model for '{dataset_id}' is not trained or is currently unloaded.",
        }
    if dataset_id == "ai4i":
        from ml_training.sensor_classification_training import predict_sensor_failure
        return predict_sensor_failure(sensor_payload, m_dir)
    from ml_training.nasa_rul_training import predict_nasa_rul
    return predict_nasa_rul(sensor_payload, m_dir)
