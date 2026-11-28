"""DATASET 2: VisA Multi-Category Visual Anomaly Detection Pipeline.

Kept strictly separate from MVTec AD.
Supports VisA layout (<category>/Data/Images/Normal, Anomaly, Masks) or train/test fallback.
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors

from app.ml.visual.mvtec_ad import (
    _extract_patch_grid,
    _list_images,
    _render_heatmap_and_boxes,
)


def _find_visa_category_dirs(data_dir: Path) -> Dict[str, Dict[str, List[Path]]]:
    found: Dict[str, Dict[str, List[Path]]] = {}
    if not data_dir.exists():
        return found

    for cat_dir in sorted([p for p in data_dir.iterdir() if p.is_dir()]):
        normal_dir = cat_dir / "Data" / "Images" / "Normal"
        anomaly_dir = cat_dir / "Data" / "Images" / "Anomaly"
        masks_dir = cat_dir / "Data" / "Masks" / "Anomaly"

        if not normal_dir.exists():
            # Fallback if organized as normal/anomaly
            normal_dir = cat_dir / "normal"
            anomaly_dir = cat_dir / "anomaly"

        normals = _list_images(normal_dir)
        anomalies = _list_images(anomaly_dir)
        if normals or anomalies:
            found[cat_dir.name] = {
                "normal": normals,
                "anomaly": anomalies,
                "masks_dir": [masks_dir] if masks_dir.exists() else [],
            }
    return found


def scan_visa(data_dir: Path) -> Dict[str, Any]:
    cats = _find_visa_category_dirs(data_dir)
    total = sum(len(v["normal"]) + len(v["anomaly"]) for v in cats.values())
    return {
        "available": total > 0,
        "categories": list(cats.keys()),
        "num_samples": total,
        "num_features": 18,
    }


def train_and_evaluate_visa(
    data_dir: Path, models_dir: Path, category: Optional[str] = None
) -> Dict[str, Any]:
    cats = _find_visa_category_dirs(data_dir)
    if not cats:
        raise FileNotFoundError(
            f"VisA dataset not found or empty in '{data_dir}'. Expected '<category>/Data/Images/Normal' & 'Anomaly'."
        )

    selected_cats = [category] if (category and category in cats) else list(cats.keys())
    models_dir.mkdir(parents=True, exist_ok=True)
    per_category_metrics: Dict[str, Any] = {}
    all_trained_bundles = {}

    for cat in selected_cats:
        normals = cats[cat]["normal"]
        anomalies = cats[cat]["anomaly"]
        if len(normals) < 2:
            continue

        split_idx = max(1, int(len(normals) * 0.7))
        train_normals = normals[:split_idx]
        test_normals = normals[split_idx:] or normals[-1:]

        t0 = time.perf_counter()
        train_patches = []
        gh = gw = 16
        for p in train_normals:
            img = cv2.imread(str(p))
            if img is None:
                continue
            desc, gh, gw = _extract_patch_grid(img)
            train_patches.append(desc)

        bank = np.vstack(train_patches)
        mean = bank.mean(axis=0)
        std = bank.std(axis=0) + 1e-6
        bank_norm = (bank - mean) / std
        if len(bank_norm) > 6000:
            idx = np.random.default_rng(7).choice(len(bank_norm), size=6000, replace=False)
            bank_norm = bank_norm[idx]

        nn = NearestNeighbors(n_neighbors=3, metric="euclidean").fit(bank_norm)

        cal_scores = []
        for desc in train_patches:
            dists, _ = nn.kneighbors((desc - mean) / std)
            cal_scores.append(float(np.percentile(dists[:, 1:].mean(axis=1), 95)))
        threshold = float(np.mean(cal_scores) + 2.5 * np.std(cal_scores))

        y_true, y_score = [], []
        inf_ms_list = []
        for label, plist in [(0, test_normals), (1, anomalies)]:
            for p in plist:
                img = cv2.imread(str(p))
                if img is None:
                    continue
                t_i = time.perf_counter()
                desc, _, _ = _extract_patch_grid(img)
                dists, _ = nn.kneighbors((desc - mean) / std)
                score = float(np.percentile(dists.mean(axis=1), 95))
                inf_ms_list.append((time.perf_counter() - t_i) * 1000.0)
                y_true.append(label)
                y_score.append(score)

        bundle = {
            "dataset": "visa",
            "category": cat,
            "bank_norm": bank_norm,
            "feat_mean": mean,
            "feat_std": std,
            "threshold": threshold,
            "patch_threshold": threshold * 0.95,
            "grid_h": gh,
            "grid_w": gw,
        }
        cat_path = models_dir / f"visa_{cat}.joblib"
        joblib.dump(bundle, cat_path)
        all_trained_bundles[cat] = str(cat_path)

        cat_metric: Dict[str, Any] = {
            "train_normal_count": len(train_normals),
            "test_count": len(y_true),
            "train_time_seconds": round(time.perf_counter() - t0, 3),
            "avg_inference_ms": round(float(np.mean(inf_ms_list)), 2) if inf_ms_list else None,
        }
        if y_true and len(set(y_true)) > 1:
            y_pred = [1 if s > threshold else 0 for s in y_score]
            cat_metric.update(
                {
                    "image_roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
                    "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                    "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                    "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                    "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                    "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
                }
            )
        per_category_metrics[cat] = cat_metric

    return {
        "artifact_path": list(all_trained_bundles.values())[0] if all_trained_bundles else None,
        "metrics": {
            "categories_evaluated": list(per_category_metrics.keys()),
            "per_category": per_category_metrics,
        },
        "categories_available": list(cats.keys()),
    }


def predict_visa(image_bytes: bytes, models_dir: Path, category: Optional[str] = None) -> Dict[str, Any]:
    candidates = sorted(models_dir.glob("visa_*.joblib"))
    model_path = (
        models_dir / f"visa_{category}.joblib"
        if category
        else (candidates[0] if candidates else None)
    )
    if not model_path or not model_path.exists():
        return {
            "model_available": False,
            "dataset": "visa",
            "category": category or "default",
            "status": "MODEL_UNAVAILABLE",
            "message": "VisA model is not trained yet. Upload or link VisA dataset and run training first.",
        }

    bundle = joblib.load(model_path)
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Invalid image bytes.")

    t0 = time.perf_counter()
    desc, gh, gw = _extract_patch_grid(img_bgr)
    nn = NearestNeighbors(n_neighbors=3, metric="euclidean").fit(bundle["bank_norm"])
    dists, _ = nn.kneighbors((desc - bundle["feat_mean"]) / bundle["feat_std"])
    patch_scores = dists.mean(axis=1)
    raw_score = float(np.percentile(patch_scores, 95))
    threshold = float(bundle["threshold"])
    is_anom = raw_score > threshold
    heatmap_b64, boxes = _render_heatmap_and_boxes(
        img_bgr, patch_scores, gh, gw, bundle["patch_threshold"]
    )
    return {
        "model_available": True,
        "dataset": "visa",
        "category": bundle["category"],
        "status": "DEFECT_DETECTED" if is_anom else "NORMAL",
        "is_anomalous": bool(is_anom),
        "anomaly_score": round(min(1.0, raw_score / max(threshold * 1.5, 1e-6)), 4),
        "raw_distance_score": round(raw_score, 4),
        "threshold": round(threshold, 4),
        "localized_regions": boxes,
        "heatmap_data_url": heatmap_b64,
        "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "explanation": f"VisA category '{bundle['category']}' feature distance {raw_score:.3f} vs threshold {threshold:.3f}.",
    }
