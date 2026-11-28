"""DATASET 3: MVTec LOCO AD Logical & Structural Assembly Anomaly Pipeline.

Explicitly models spatial layout, component occupancy per quadrant/cell, and
edge/contour arrangement so missing, misplaced, or extra components are caught
as logical anomalies rather than ordinary surface scratches.
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from app.ml.visual.mvtec_ad import _list_images, _render_heatmap_and_boxes


GRID_N = 4  # 4x4 spatial assembly grid = 16 regions


def scan_mvtec_loco(data_dir: Path) -> Dict[str, Any]:
    if not data_dir.exists():
        return {"available": False, "categories": [], "num_samples": 0}

    categories = []
    total = 0
    for cat_dir in sorted([p for p in data_dir.iterdir() if p.is_dir()]):
        train_good = _list_images(cat_dir / "train" / "good")
        test_dir = cat_dir / "test"
        test_cnt = 0
        if test_dir.exists():
            for sub in test_dir.iterdir():
                if sub.is_dir():
                    test_cnt += len(_list_images(sub))
        if train_good or test_cnt > 0:
            categories.append(cat_dir.name)
            total += len(train_good) + test_cnt

    return {
        "available": total > 0,
        "categories": categories,
        "num_samples": total,
        "num_features": GRID_N * GRID_N * 5,
    }


def _extract_logical_grid_features(img_bgr: np.ndarray, size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Extract spatial arrangement descriptor per 4x4 cell (occupancy, edges, hue, saturation, value)."""
    resized = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV).astype(np.float32) / 255.0
    edges = (cv2.Canny(gray, 50, 150) > 0).astype(np.float32)
    fg_mask = (gray < 235).astype(np.float32)

    cell = size // GRID_N
    cell_feats = []
    for r in range(GRID_N):
        for c in range(GRID_N):
            y0, y1 = r * cell, (r + 1) * cell
            x0, x1 = c * cell, (c + 1) * cell
            occ = float(np.mean(fg_mask[y0:y1, x0:x1]))
            edg = float(np.mean(edges[y0:y1, x0:x1]))
            h_mean = float(np.mean(hsv[y0:y1, x0:x1, 0]))
            s_mean = float(np.mean(hsv[y0:y1, x0:x1, 1]))
            v_mean = float(np.mean(hsv[y0:y1, x0:x1, 2]))
            cell_feats.append([occ, edg, h_mean, s_mean, v_mean])

    mat = np.asarray(cell_feats, dtype=np.float32)  # (16, 5)
    return mat.ravel(), mat


def train_and_evaluate_mvtec_loco(
    data_dir: Path, models_dir: Path, category: Optional[str] = None
) -> Dict[str, Any]:
    scan = scan_mvtec_loco(data_dir)
    if not scan["available"]:
        raise FileNotFoundError(
            f"MVTec LOCO AD dataset not found or empty in '{data_dir}'."
        )

    target_cat = category or scan["categories"][0]
    cat_dir = data_dir / target_cat
    train_imgs = _list_images(cat_dir / "train" / "good")
    if not train_imgs:
        raise FileNotFoundError(f"No normal training images at '{cat_dir / 'train' / 'good'}'.")

    t0 = time.perf_counter()
    vecs = []
    for p in train_imgs:
        img = cv2.imread(str(p))
        if img is not None:
            v, _ = _extract_logical_grid_features(img)
            vecs.append(v)

    mat = np.vstack(vecs)
    mean_vec = mat.mean(axis=0)
    std_vec = np.maximum(mat.std(axis=0), 0.03)

    # Z-score max-cell deviation per image
    z_mat = np.abs(mat - mean_vec) / std_vec
    train_scores = [float(np.mean(np.sort(z)[-10:])) for z in z_mat]
    threshold = float(np.mean(train_scores) + 2.5 * np.std(train_scores))

    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = models_dir / f"mvtec_loco_{target_cat}.joblib"
    joblib.dump(
        {
            "dataset": "mvtec_loco",
            "category": target_cat,
            "mean_vec": mean_vec,
            "std_vec": std_vec,
            "threshold": threshold,
            "grid_n": GRID_N,
        },
        artifact_path,
    )

    # Evaluate test split (good vs logical_anomalies vs structural_anomalies)
    y_true, y_score = [], []
    subtype_scores: Dict[str, List[float]] = {"good": [], "logical_anomalies": [], "structural_anomalies": []}
    test_dir = cat_dir / "test"
    if test_dir.exists():
        for sub in sorted([d for d in test_dir.iterdir() if d.is_dir()]):
            label = 0 if sub.name == "good" else 1
            for p in _list_images(sub):
                img = cv2.imread(str(p))
                if img is None:
                    continue
                v, _ = _extract_logical_grid_features(img)
                z = np.abs(v - mean_vec) / std_vec
                sc = float(np.mean(np.sort(z)[-10:]))
                y_true.append(label)
                y_score.append(sc)
                subtype_scores.setdefault(sub.name, []).append(sc)

    metrics: Dict[str, Any] = {
        "category": target_cat,
        "train_images": len(train_imgs),
        "test_images": len(y_true),
        "train_time_seconds": round(time.perf_counter() - t0, 3),
        "threshold": round(threshold, 4),
        "subtype_mean_scores": {
            k: round(float(np.mean(v)), 4) for k, v in subtype_scores.items() if v
        },
    }
    if y_true and len(set(y_true)) > 1:
        y_pred = [1 if s > threshold else 0 for s in y_score]
        metrics.update(
            {
                "image_roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            }
        )

    return {
        "artifact_path": str(artifact_path),
        "metrics": metrics,
        "categories_available": scan["categories"],
    }


def predict_mvtec_loco(image_bytes: bytes, models_dir: Path, category: Optional[str] = None) -> Dict[str, Any]:
    candidates = sorted(models_dir.glob("mvtec_loco_*.joblib"))
    model_path = (
        models_dir / f"mvtec_loco_{category}.joblib"
        if category
        else (candidates[0] if candidates else None)
    )
    if not model_path or not model_path.exists():
        return {
            "model_available": False,
            "dataset": "mvtec_loco",
            "category": category or "default",
            "status": "MODEL_UNAVAILABLE",
            "message": "MVTec LOCO AD model is not trained yet. Load MVTec LOCO AD data and train first.",
        }

    bundle = joblib.load(model_path)
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Invalid image bytes.")

    t0 = time.perf_counter()
    v, mat = _extract_logical_grid_features(img_bgr)
    z = (np.abs(v - bundle["mean_vec"]) / bundle["std_vec"]).reshape(GRID_N, GRID_N, 5)
    cell_scores = z.mean(axis=2)  # (4, 4)
    score = float(np.mean(np.sort(z.ravel())[-10:]))
    threshold = float(bundle["threshold"])
    is_anom = score > threshold

    # Build logical anomaly explanation per mismatched grid cell
    explanations: List[str] = []
    mean_cells = bundle["mean_vec"].reshape(GRID_N, GRID_N, 5)
    cur_cells = mat.reshape(GRID_N, GRID_N, 5)
    for r in range(GRID_N):
        for c in range(GRID_N):
            if cell_scores[r, c] > threshold * 0.85:
                occ_diff = cur_cells[r, c, 0] - mean_cells[r, c, 0]
                if occ_diff < -0.12:
                    detail = "possible missing component"
                elif occ_diff > 0.12:
                    detail = "possible extra or misplaced component"
                else:
                    detail = "incorrect spatial arrangement / color layout"
                explanations.append(
                    f"Grid cell ({r+1},{c+1}): logical layout deviation {cell_scores[r, c]:.2f}σ ({detail})."
                )

    heatmap_b64, boxes = _render_heatmap_and_boxes(
        img_bgr, cell_scores.ravel(), GRID_N, GRID_N, threshold * 0.85
    )

    return {
        "model_available": True,
        "dataset": "mvtec_loco",
        "category": bundle["category"],
        "status": "LOGICAL_ANOMALY_DETECTED" if is_anom else "ASSEMBLY_VALID",
        "is_anomalous": bool(is_anom),
        "anomaly_score": round(min(1.0, score / max(threshold * 1.5, 1e-6)), 4),
        "raw_distance_score": round(score, 4),
        "threshold": round(threshold, 4),
        "localized_regions": boxes,
        "heatmap_data_url": heatmap_b64,
        "inference_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "logical_explanations": explanations,
        "explanation": " ".join(explanations) if explanations else "Spatial component arrangement aligns with valid assembly template.",
    }
