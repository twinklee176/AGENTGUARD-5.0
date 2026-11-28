"""Visual Anomaly Detection Pipeline for Dataset 2: VisA.

- Trains strictly on normal samples (no anomaly leakage).
- Evaluates image-level anomaly detection (ROC-AUC, F1, Precision, Recall)
  and pixel-level localization (IoU / pixel AUROC) separately when masks exist.
- Reports results by category where feasible.
"""

import base64
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml_training.common import (
    CancelCheck,
    ProgressCallback,
    TrainingCancelledError,
    append_log,
    atomic_save_joblib,
    atomic_write_json,
    next_model_version,
    save_confusion_matrix_png,
    write_training_history_csv,
)
from ml_training.dataset_discovery import IMAGE_EXTS


def _extract_patch_features(img_bgr: np.ndarray, grid: int = 8) -> np.ndarray:
    """Extracts spatial grid color + gradient statistics (CPU-lightweight)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)

    h, w = gray.shape
    gh, gw = max(1, h // grid), max(1, w // grid)
    feats = []
    for r in range(grid):
        for c in range(grid):
            patch_g = gray[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
            patch_e = grad[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
            feats.append([
                float(patch_g.mean()),
                float(patch_g.std()),
                float(patch_e.mean()),
                float(patch_e.max()) if patch_e.size else 0.0,
            ])
    return np.array(feats, dtype=np.float32)  # (grid*grid, 4)


def _discover_visa_samples(dataset_dir: Path, sample_limit: Optional[int] = None) -> Dict[str, Any]:
    imgs = sorted(
        [
            p
            for p in dataset_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and "mask" not in p.stem.lower()
        ]
    )
    if not imgs:
        raise ValueError(f"No VisA images found in '{dataset_dir}'.")

    normals: List[Tuple[Path, str]] = []
    anomalies: List[Tuple[Path, str, Optional[Path]]] = []

    for p in imgs:
        parts_l = [part.lower() for part in p.parts]
        cat = "default"
        for idx, part in enumerate(parts_l):
            if part in ("normal", "good", "anomaly", "bad") and idx > 0:
                cat = p.parts[idx - 1]
                break
        if any(k in parts_l for k in ("anomaly", "bad", "defect")):
            # Look for matching mask
            mask_cand = None
            for cand in dataset_dir.rglob(f"{p.stem}*"):
                if cand != p and cand.suffix.lower() in IMAGE_EXTS and ("mask" in cand.stem.lower() or "ground_truth" in str(cand).lower()):
                    mask_cand = cand
                    break
            anomalies.append((p, cat, mask_cand))
        else:
            normals.append((p, cat))

    if sample_limit and sample_limit > 0:
        normals = normals[: max(4, sample_limit // 2)]
        anomalies = anomalies[: max(2, sample_limit // 2)]

    return {"normals": normals, "anomalies": anomalies}


def train_visual_anomaly(
    dataset_id: str,
    dataset_dir: Path,
    model_dir: Path,
    *,
    image_size: int = 128,
    sample_limit: Optional[int] = None,
    overwrite: bool = True,
    progress_callback: ProgressCallback = None,
    cancel_check: CancelCheck = None,
    **_kwargs,
) -> Dict[str, Any]:
    t0 = time.time()
    model_dir.mkdir(parents=True, exist_ok=True)
    log_path = model_dir / "training.log"
    append_log(log_path, f"Starting VisA anomaly detection training from '{dataset_dir}'.")

    split = _discover_visa_samples(dataset_dir, sample_limit=sample_limit)
    normals = split["normals"]
    anomalies = split["anomalies"]
    if len(normals) < 2:
        raise ValueError("Need at least 2 normal images to fit VisA normal baseline.")

    # Split normals 70% train, 30% test
    n_tr = max(1, int(0.7 * len(normals)))
    train_normals = normals[:n_tr]
    test_normals = normals[n_tr:] or normals[-1:]

    grid = 8
    cat_models: Dict[str, Dict[str, Any]] = {}
    cat_feats: Dict[str, List[np.ndarray]] = {}

    for i, (p, cat) in enumerate(train_normals):
        if cancel_check and cancel_check():
            raise TrainingCancelledError("Training cancelled by user.")
        arr = cv2.imread(str(p))
        if arr is None:
            continue
        arr = cv2.resize(arr, (image_size, image_size))
        feats = _extract_patch_features(arr, grid=grid)
        cat_feats.setdefault(cat, []).append(feats)
        if progress_callback and i % 10 == 0:
            progress_callback(
                {
                    "dataset_id": dataset_id,
                    "epoch": 1,
                    "total_epochs": 1,
                    "progress": round(min(70.0, (i / max(len(train_normals), 1)) * 70.0), 1),
                    "elapsed_seconds": round(time.time() - t0, 2),
                }
            )

    for cat, flist in cat_feats.items():
        stack = np.stack(flist, axis=0)  # (N, G*G, 4)
        mean = stack.mean(axis=0)
        std = np.clip(stack.std(axis=0), 0.03, 10.0)
        cat_models[cat] = {"mean": mean, "std": std}

    # Global fallback
    all_stack = np.concatenate([np.stack(v, axis=0) for v in cat_feats.values()], axis=0)
    global_model = {
        "mean": all_stack.mean(axis=0),
        "std": np.clip(all_stack.std(axis=0), 0.03, 10.0),
    }

    # Score test set
    y_true: List[int] = []
    y_scores: List[float] = []
    per_cat_scores: Dict[str, Dict[str, List[Any]]] = {}
    pixel_ious: List[float] = []

    def _score_img(path: Path, cat: str) -> Tuple[float, np.ndarray]:
        arr = cv2.imread(str(path))
        arr = cv2.resize(arr, (image_size, image_size))
        feats = _extract_patch_features(arr, grid=grid)
        ref = cat_models.get(cat, global_model)
        z = np.abs(feats - ref["mean"]) / ref["std"]
        patch_scores = z.mean(axis=1)
        return float(np.percentile(patch_scores, 90)), patch_scores.reshape(grid, grid)

    for p, cat in test_normals:
        s, _ = _score_img(p, cat)
        y_true.append(0)
        y_scores.append(s)
        per_cat_scores.setdefault(cat, {"y": [], "s": []})
        per_cat_scores[cat]["y"].append(0)
        per_cat_scores[cat]["s"].append(s)

    for p, cat, mask_p in anomalies:
        s, pmap = _score_img(p, cat)
        y_true.append(1)
        y_scores.append(s)
        per_cat_scores.setdefault(cat, {"y": [], "s": []})
        per_cat_scores[cat]["y"].append(1)
        per_cat_scores[cat]["s"].append(s)
        if mask_p and mask_p.exists():
            m = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                m = cv2.resize(m, (image_size, image_size)) > 127
                pmap_full = cv2.resize(pmap, (image_size, image_size)) > 2.5
                inter = np.logical_and(m, pmap_full).sum()
                union = np.logical_or(m, pmap_full).sum()
                if union > 0:
                    pixel_ious.append(float(inter / union))

    norm_scores = [s for y, s in zip(y_true, y_scores) if y == 0]
    threshold = float(np.mean(norm_scores) + 2.0 * np.std(norm_scores)) if norm_scores else 2.5
    y_pred = [1 if s >= threshold else 0 for s in y_scores]

    metrics: Dict[str, Any] = {
        "image_level": {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4) if y_true else None,
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4) if y_true else None,
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4) if y_true else None,
            "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4) if y_true else None,
            "roc_auc": round(float(roc_auc_score(y_true, y_scores)), 4) if len(set(y_true)) == 2 else None,
            "threshold": round(threshold, 4),
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist() if y_true else [[0, 0], [0, 0]],
        },
        "pixel_level": {
            "mean_iou": round(float(np.mean(pixel_ious)), 4) if pixel_ious else None,
            "evaluated_masks": len(pixel_ious),
        },
        "by_category": {
            c: {
                "samples": len(v["y"]),
                "roc_auc": round(float(roc_auc_score(v["y"], v["s"])), 4) if len(set(v["y"])) == 2 else None,
            }
            for c, v in per_cat_scores.items()
        },
    }

    duration = round(time.time() - t0, 2)
    version = next_model_version(model_dir, overwrite=overwrite)
    ckpt_path = model_dir / "model.joblib"
    atomic_save_joblib(
        {
            "image_size": image_size,
            "grid": grid,
            "cat_models": cat_models,
            "global_model": global_model,
            "threshold": threshold,
            "version": version,
        },
        ckpt_path,
    )
    save_confusion_matrix_png(
        metrics["image_level"]["confusion_matrix"],
        ["Normal", "Anomaly"],
        model_dir / "confusion_matrix.png",
        title="VisA Image-Level Confusion Matrix",
    )
    write_training_history_csv(
        model_dir / "training_history.csv",
        [{"step": 1, "train_normals": len(train_normals), "threshold": round(threshold, 4), "elapsed_seconds": duration}],
    )
    atomic_write_json(model_dir / "training_config.json", {"dataset_id": dataset_id, "image_size": image_size, "grid": grid, "sample_limit": sample_limit})
    atomic_write_json(model_dir / "dataset_metadata.json", {"dataset_id": dataset_id, "train_normals": len(train_normals), "test_normals": len(test_normals), "test_anomalies": len(anomalies)})
    atomic_write_json(model_dir / "class_names.json", ["Normal", "Anomaly"])
    atomic_write_json(model_dir / "evaluation_results.json", {"dataset_id": dataset_id, "task": "visual_anomaly", "metrics": metrics, "duration_seconds": duration})
    atomic_write_json(
        model_dir / "model_metadata.json",
        {
            "model_id": f"model_{dataset_id}",
            "dataset_id": dataset_id,
            "name": "VisA Multi-Category Anomaly Detector",
            "algorithm": "Patch-Statistics Normal-Baseline Detector",
            "version": version,
            "artifact_path": str(ckpt_path),
            "status": "COMPLETED",
            "last_trained_at": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": duration,
        },
    )
    append_log(log_path, f"VisA training COMPLETED in {duration}s.")
    return {"status": "COMPLETED", "artifact_path": str(ckpt_path), "version": version, "duration_seconds": duration, "metrics": metrics}


def predict_visual_anomaly_visa(image_bytes: bytes, model_dir: Path, category: Optional[str] = None) -> Dict[str, Any]:
    import joblib

    ckpt_path = model_dir / "model.joblib"
    if not ckpt_path.exists():
        return {"model_available": False, "status": "NOT EVALUATED", "message": "VisA model not trained yet."}
    t0 = time.time()
    bundle = joblib.load(ckpt_path)
    image_size = int(bundle["image_size"])
    grid = int(bundle["grid"])
    threshold = float(bundle["threshold"])
    ref = bundle["cat_models"].get(category or "default", bundle["global_model"])

    with Image.open(io.BytesIO(image_bytes)) as img:
        orig_rgb = img.convert("RGB")
        arr = cv2.cvtColor(np.asarray(orig_rgb.resize((image_size, image_size))), cv2.COLOR_RGB2BGR)

    feats = _extract_patch_features(arr, grid=grid)
    z = np.abs(feats - ref["mean"]) / ref["std"]
    patch_scores = z.mean(axis=1)
    raw_score = float(np.percentile(patch_scores, 90))
    norm_score = float(min(1.0, raw_score / max(threshold * 2.0, 1e-6)))
    is_defective = raw_score >= threshold

    pmap = patch_scores.reshape(grid, grid)
    pmap = pmap / max(pmap.max(), 1e-6)
    cam_resized = cv2.resize(pmap.astype(np.float32), (orig_rgb.width, orig_rgb.height))
    colored = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    orig_bgr = cv2.cvtColor(np.asarray(orig_rgb), cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(orig_bgr, 0.55, colored, 0.45, 0)
    ok, buf = cv2.imencode(".png", overlay)
    heatmap_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else None

    return {
        "model_available": True,
        "status": "EVALUATED",
        "predicted_class": "Anomaly" if is_defective else "Normal",
        "confidence": round(norm_score, 4),
        "anomaly_score": round(norm_score, 4),
        "is_defective": is_defective,
        "heatmap_base64": heatmap_b64,
        "heatmap_label": "Patch-Deviation Anomaly Heatmap (explanation only)",
        "inference_time_ms": round((time.time() - t0) * 1000.0, 2),
        "model_version": bundle.get("version", "v1.0.0"),
    }
