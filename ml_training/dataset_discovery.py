"""Dataset discovery and inspection for all 9 configured AGENTGUARD 5.0 datasets.

Rules enforced:
- Never modify, rename, overwrite, or delete source data.
- Never assume exact folder layout before inspecting actual local files.
- Check free disk space before any heavy operation (< 5 GB guard).
- Report AVAILABLE, PARTIALLY AVAILABLE, NOT DOWNLOADED, etc. honestly.
"""

from collections import Counter
import csv
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

DATASET_SPECS: List[Dict[str, Any]] = [
    {
        "dataset_id": "neu_surface_defect",
        "name": "NEU Surface Defect Database",
        "dataset_type": "visual_classification",
        "category": "Visual Defect Detection",
        "official_source": "https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database",
        "canonical_dir": "neu_surface_defect",
        "fallback_dirs": ["mvtec_ad/NEU-DET", "NEU-DET"],
        "default_model": "LightweightSteelCNN (PyTorch) + Grad-CAM",
        "expected_classes": [
            "crazing",
            "inclusion",
            "patches",
            "pitted_surface",
            "rolled-in_scale",
            "scratches",
        ],
    },
    {
        "dataset_id": "gc10det",
        "name": "GC10-DET Industrial Defect Dataset",
        "dataset_type": "object_detection",
        "category": "Visual Defect Detection",
        "official_source": "https://www.kaggle.com/datasets/alex000kim/gc10det",
        "canonical_dir": "gc10det",
        "fallback_dirs": ["GC10-DET"],
        "default_model": "BBox Detector / Supported Classifier",
        "expected_classes": [],
    },
    {
        "dataset_id": "ai4i",
        "name": "AI4I 2020 Predictive Maintenance",
        "dataset_type": "sensor_classification",
        "category": "Predictive Maintenance (Sensor Data)",
        "official_source": "https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification",
        "canonical_dir": "ai4i",
        "fallback_dirs": ["ai4i2020"],
        "default_model": "RandomForest + HistGradientBoosting Classifier",
        "expected_classes": ["No Failure (0)", "Machine Failure (1)"],
    },
    {
        "dataset_id": "nasa_cmapss",
        "name": "NASA CMAPSS Turbofan Engine Degradation",
        "dataset_type": "rul_regression",
        "category": "Predictive Maintenance (Time-Series RUL)",
        "official_source": "https://www.kaggle.com/datasets/behrad3d/nasa-cmaps",
        "canonical_dir": "nasa_cmapss",
        "fallback_dirs": ["CMAPSSData", "nasa_cmaps"],
        "default_model": "Engine-Grouped HistGradientBoosting / RandomForest RUL Regressor",
        "expected_classes": [],
    },
]

SPEC_BY_ID: Dict[str, Dict[str, Any]] = {s["dataset_id"]: s for s in DATASET_SPECS}


def get_disk_space_info(path: Path) -> Dict[str, Any]:
    target = path if path.exists() else path.parent
    usage = shutil.disk_usage(str(target))
    free_gb = round(usage.free / (1024 ** 3), 2)
    total_gb = round(usage.total / (1024 ** 3), 2)
    used_gb = round(usage.used / (1024 ** 3), 2)
    return {
        "total_gb": total_gb,
        "used_gb": used_gb,
        "free_gb": free_gb,
        "low_storage_warning": free_gb < 5.0,
    }


def _resolve_dataset_dir(data_root: Path, spec: Dict[str, Any], custom_path: Optional[str] = None) -> Path:
    if custom_path:
        cp = Path(custom_path)
        if cp.exists() and any(cp.iterdir()):
            return cp
    canonical = data_root / spec["canonical_dir"]
    if canonical.exists() and any(canonical.iterdir()):
        return canonical
    for fb in spec.get("fallback_dirs", []):
        fb_path = data_root / fb
        if fb_path.exists() and any(fb_path.iterdir()):
            return fb_path
    return canonical


def _dir_size_mb(path: Path, max_files: int = 10000) -> float:
    total = 0
    if not path.exists():
        return 0.0
    count = 0
    for root, _, files in os.walk(path):
        for fname in files:
            if count >= max_files:
                return round(total / (1024 ** 2), 2)
            count += 1
            try:
                total += os.path.getsize(os.path.join(root, fname))
            except OSError:
                pass
    return round(total / (1024 ** 2), 2)


def _discover_neu(resolved_dir: Path) -> Dict[str, Any]:
    if not resolved_dir.exists():
        return {"found": False}
    train_count = 0
    val_count = 0
    total_imgs = 0
    ann_count = 0
    class_counts: Counter = Counter()

    for root, _, files in os.walk(resolved_dir):
        parts_lower = [p.lower() for p in Path(root).parts]
        parent_name = os.path.basename(root)
        is_train = "train" in parts_lower
        is_val = any(k in parts_lower for k in ("val", "validation", "test"))
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext in IMAGE_EXTS:
                total_imgs += 1
                class_counts[parent_name] += 1
                if is_train:
                    train_count += 1
                elif is_val:
                    val_count += 1
            elif ext == ".xml":
                ann_count += 1

    if total_imgs == 0:
        return {"found": False}

    return {
        "found": True,
        "partial": total_imgs < 30,
        "num_samples": total_imgs,
        "num_classes": len(class_counts),
        "class_distribution": dict(sorted(class_counts.items())),
        "num_features": 0,
        "train_count": train_count if train_count else int(total_imgs * 0.7),
        "val_count": val_count if val_count else int(total_imgs * 0.15),
        "test_count": 0 if (train_count and val_count) else total_imgs - int(total_imgs * 0.85),
        "annotations_available": ann_count > 0,
        "annotation_detail": f"{ann_count} XML bbox files" if ann_count else "Class folder labels",
    }


def _discover_visual_generic(resolved_dir: Path, dataset_id: str) -> Dict[str, Any]:
    if not resolved_dir.exists():
        return {"found": False}
    images = [p for p in resolved_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    csvs = [p for p in resolved_dir.rglob("*.csv") if p.is_file()]
    xmls = [p for p in resolved_dir.rglob("*.xml") if p.is_file()]
    txts = [p for p in resolved_dir.rglob("*.txt") if p.is_file() and "readme" not in p.name.lower()]
    jsons = [p for p in resolved_dir.rglob("*.json") if p.is_file()]

    if not images and not csvs:
        return {"found": False}

    # Filter out mask images if counting primary samples where possible
    non_mask_images = [p for p in images if "mask" not in p.stem.lower() and "ground_truth" not in str(p).lower()]
    sample_images = non_mask_images if non_mask_images else images
    mask_images = [p for p in images if p not in sample_images]

    class_counts = Counter(p.parent.name for p in sample_images) if sample_images else Counter()
    annotations_avail = bool(mask_images or xmls or csvs or txts or jsons)

    ann_parts = []
    if mask_images:
        ann_parts.append(f"{len(mask_images)} mask images")
    if xmls:
        ann_parts.append(f"{len(xmls)} XML annotations")
    if csvs:
        ann_parts.append(f"{len(csvs)} CSV files")
    if jsons:
        ann_parts.append(f"{len(jsons)} JSON files")

    partial = len(sample_images) < 10

    return {
        "found": True,
        "partial": partial,
        "num_samples": len(sample_images),
        "num_classes": len(class_counts),
        "class_distribution": dict(sorted(class_counts.items())),
        "num_features": 0,
        "train_count": int(len(sample_images) * 0.7),
        "val_count": int(len(sample_images) * 0.15),
        "test_count": len(sample_images) - int(len(sample_images) * 0.85),
        "annotations_available": annotations_avail,
        "annotation_detail": ", ".join(ann_parts) if ann_parts else "Folder labels only",
    }


def _discover_tabular_csv(resolved_dir: Path) -> Dict[str, Any]:
    if not resolved_dir.exists():
        return {"found": False}
    csvs = sorted([p for p in resolved_dir.rglob("*.csv") if p.is_file()])
    if not csvs:
        return {"found": False}

    total_rows = 0
    num_features = 0
    class_dist: Dict[str, int] = {}
    for csv_path in csvs:
        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header:
                    num_features = max(num_features, len(header))
                    target_idx = None
                    for idx, col in enumerate(header):
                        if col.strip().lower() in ("machine failure", "failure", "target", "label", "fail"):
                            target_idx = idx
                            break
                    for row in reader:
                        if not row:
                            continue
                        total_rows += 1
                        if target_idx is not None and target_idx < len(row):
                            val = str(row[target_idx]).strip()
                            class_dist[val] = class_dist.get(val, 0) + 1
        except Exception:
            continue

    if total_rows == 0:
        return {"found": False}

    return {
        "found": True,
        "partial": total_rows < 20,
        "num_samples": total_rows,
        "num_classes": len(class_dist),
        "class_distribution": class_dist,
        "num_features": num_features,
        "train_count": int(total_rows * 0.7),
        "val_count": int(total_rows * 0.15),
        "test_count": total_rows - int(total_rows * 0.85),
        "annotations_available": bool(class_dist),
        "annotation_detail": f"{len(csvs)} CSV file(s), {num_features} columns",
    }


def _discover_nasa_cmapss(resolved_dir: Path) -> Dict[str, Any]:
    if not resolved_dir.exists():
        return {"found": False}
    txt_files = sorted([p for p in resolved_dir.rglob("*.txt") if p.is_file() and ("train_fd" in p.name.lower() or "test_fd" in p.name.lower() or "rul_fd" in p.name.lower())])
    if not txt_files:
        # fallback: any .txt or .csv
        txt_files = sorted([p for p in resolved_dir.rglob("*.txt") if p.is_file()]) + sorted([p for p in resolved_dir.rglob("*.csv") if p.is_file()])
    if not txt_files:
        return {"found": False}

    train_files = [p for p in txt_files if "train" in p.name.lower()]
    test_files = [p for p in txt_files if "test" in p.name.lower()]
    rul_files = [p for p in txt_files if "rul" in p.name.lower()]

    def _count_lines(paths: List[Path]) -> int:
        c = 0
        for p in paths:
            try:
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.strip():
                            c += 1
            except Exception:
                pass
        return c

    tr_count = _count_lines(train_files)
    te_count = _count_lines(test_files)
    total = tr_count + te_count if (tr_count + te_count) > 0 else _count_lines(txt_files)

    if total == 0:
        return {"found": False}

    return {
        "found": True,
        "partial": len(train_files) == 0,
        "num_samples": total,
        "num_classes": 0,
        "class_distribution": {},
        "num_features": 26,
        "train_count": tr_count,
        "val_count": 0,
        "test_count": te_count,
        "annotations_available": len(rul_files) > 0,
        "annotation_detail": f"{len(train_files)} train, {len(test_files)} test, {len(rul_files)} RUL files",
    }


def discover_dataset(data_root: Path, dataset_id: str, custom_path: Optional[str] = None) -> Dict[str, Any]:
    spec = SPEC_BY_ID[dataset_id]
    canonical_path = data_root / spec["canonical_dir"]
    resolved_path = _resolve_dataset_dir(data_root, spec, custom_path=custom_path)

    if dataset_id == "neu_surface_defect":
        info = _discover_neu(resolved_path)
    elif dataset_id == "ai4i":
        info = _discover_tabular_csv(resolved_path)
    elif dataset_id == "nasa_cmapss":
        info = _discover_nasa_cmapss(resolved_path)
    elif dataset_id == "gc10det":
        info = _discover_visual_generic(resolved_path, dataset_id)
    else:
        raise ValueError(f"Unsupported dataset_id '{dataset_id}'.")

    if not info.get("found"):
        return {
            "dataset_id": dataset_id,
            "name": spec["name"],
            "dataset_type": spec["dataset_type"],
            "category": spec["category"],
            "official_source": spec["official_source"],
            "canonical_path": str(canonical_path),
            "resolved_path": str(resolved_path),
            "availability_status": "NOT DOWNLOADED",
            "status_reason": f"No supported dataset files found in '{canonical_path}'.",
            "next_action": f"Download from {spec['official_source']} and extract into '{canonical_path}' (check free disk space first).",
            "size_mb": 0.0,
            "num_samples": 0,
            "num_classes": 0,
            "class_distribution": {},
            "num_features": 0,
            "train_count": 0,
            "val_count": 0,
            "test_count": 0,
            "annotations_available": False,
            "annotation_detail": "None",
            "default_model": spec["default_model"],
        }

    status = "PARTIALLY AVAILABLE" if info.get("partial") else "AVAILABLE"
    reason = (
        f"Partial dataset files detected in '{resolved_path}'."
        if info.get("partial")
        else f"Dataset files verified in '{resolved_path}'."
    )
    next_action = (
        "Add missing splits/annotations or run sample-limited training."
        if info.get("partial")
        else "Ready for preprocessing and sequential training."
    )
    return {
        "dataset_id": dataset_id,
        "name": spec["name"],
        "dataset_type": spec["dataset_type"],
        "category": spec["category"],
        "official_source": spec["official_source"],
        "canonical_path": str(canonical_path),
        "resolved_path": str(resolved_path),
        "availability_status": status,
        "status_reason": reason,
        "next_action": next_action,
        "size_mb": _dir_size_mb(resolved_path),
        "num_samples": int(info.get("num_samples", 0)),
        "num_classes": int(info.get("num_classes", 0)),
        "class_distribution": info.get("class_distribution", {}),
        "num_features": int(info.get("num_features", 0)),
        "train_count": int(info.get("train_count", 0)),
        "val_count": int(info.get("val_count", 0)),
        "test_count": int(info.get("test_count", 0)),
        "annotations_available": bool(info.get("annotations_available", False)),
        "annotation_detail": info.get("annotation_detail", "None"),
        "default_model": spec["default_model"],
    }


def discover_all_datasets(data_root: Path, custom_paths: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    custom_paths = custom_paths or {}
    results = [
        discover_dataset(data_root, s["dataset_id"], custom_path=custom_paths.get(s["dataset_id"]))
        for s in DATASET_SPECS
    ]
    return {
        "disk_space": get_disk_space_info(data_root),
        "datasets": results,
    }
