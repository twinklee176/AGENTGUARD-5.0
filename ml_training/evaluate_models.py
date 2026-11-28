"""Consolidated Evaluation & Reporting across all 9 AGENTGUARD 5.0 datasets.

Never compares unlike tasks on a single accuracy ranking.
Clearly distinguishes full-dataset runs, sampled runs, and unavailable datasets.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List

from ml_training.dataset_discovery import DATASET_SPECS, discover_all_datasets


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def generate_consolidated_report(data_root: Path, models_root: Path) -> Dict[str, Any]:
    discovery = discover_all_datasets(data_root)
    ds_by_id = {d["dataset_id"]: d for d in discovery["datasets"]}

    entries: List[Dict[str, Any]] = []
    for spec in DATASET_SPECS:
        did = spec["dataset_id"]
        d_info = ds_by_id[did]
        m_dir = models_root / did
        eval_json = _read_json_safe(m_dir / "evaluation_results.json")
        meta_json = _read_json_safe(m_dir / "model_metadata.json")
        cfg_json = _read_json_safe(m_dir / "training_config.json")
        ds_meta = _read_json_safe(m_dir / "dataset_metadata.json")

        artifact = meta_json.get("artifact_path")
        has_artifact = bool(artifact and Path(artifact).exists())

        if d_info["availability_status"] == "NOT DOWNLOADED":
            tr_status = "NOT DOWNLOADED"
        elif has_artifact and eval_json:
            tr_status = "COMPLETED"
        elif (m_dir / "training.log").exists() and not has_artifact:
            tr_status = "FAILED"
        else:
            tr_status = "NOT STARTED"

        entries.append(
            {
                "dataset_id": did,
                "name": spec["name"],
                "task_type": spec["dataset_type"],
                "official_source": spec["official_source"],
                "availability_status": d_info["availability_status"],
                "resolved_path": d_info["resolved_path"],
                "size_mb": d_info["size_mb"],
                "discovered_samples": d_info["num_samples"],
                "class_distribution": d_info["class_distribution"],
                "num_features": d_info["num_features"],
                "splits": {
                    "train": ds_meta.get("train_count", d_info["train_count"]),
                    "val": ds_meta.get("val_count", d_info["val_count"]),
                    "test": ds_meta.get("test_count", d_info["test_count"]),
                },
                "training_status": tr_status,
                "is_sampled": bool(cfg_json.get("is_sampled", False)),
                "model_name": meta_json.get("algorithm", spec["default_model"]),
                "model_version": meta_json.get("version"),
                "artifact_path": artifact if has_artifact else None,
                "duration_seconds": eval_json.get("duration_seconds") or meta_json.get("duration_seconds"),
                "evaluation_metrics": eval_json.get("test_metrics") or eval_json.get("metrics") or "NOT EVALUATED",
                "notes": d_info["status_reason"] if tr_status == "NOT DOWNLOADED" else None,
            }
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "disk_space": discovery["disk_space"],
        "policy_note": "Unlike tasks (classification, anomaly detection, segmentation, object detection, RUL regression) are evaluated separately and never ranked by a single combined metric.",
        "datasets": entries,
    }
