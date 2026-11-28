"""DATASET 1: MVTec AD Visual Surface Anomaly Detection Pipeline.

Implements a PatchCore-style multi-scale patch memory-bank one-class anomaly detector.
Prioritizes 'screw' category and supports all MVTec AD categories when present.
Produces image-level scores, pixel-level heatmaps, bounding-box localization,
and authentic evaluation metrics (never fabricated).
"""

import base64
import io
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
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
from sklearn.neighbors import NearestNeighbors


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def scan_mvtec_ad(data_dir: Path) -> Dict[str, Any]:
    if not data_dir.exists():
        return {"available": False, "categories": [], "num_samples": 0}

    categories = []
    total_samples = 0
    for cat_dir in sorted([p for p in data_dir.iterdir() if p.is_dir()]):
        train_good = _list_images(cat_dir / "train" / "good")
        test_dir = cat_dir / "test"
        test_count = 0
        if test_dir.exists():
            for sub in test_dir.iterdir():
                if sub.is_dir():
                    test_count += len(_list_images(sub))
        if train_good or test_count > 0:
            categories.append(cat_dir.name)
            total_samples += len(train_good) + test_count

    # Prioritize 'screw' first if present
    if "screw" in categories:
        categories.remove("screw")
        categories.insert(0, "screw")

    return {
        "available": len(categories) > 0 and total_samples > 0,
        "categories": categories,
        "num_samples": total_samples,
        "num_features": 18,  # 18-dim multi-scale texture/gradient/intensity patch descriptor
    }


def _extract_patch_grid(img_bgr: np.ndarray, img_size: int = 256, patch_size: int = 16) -> Tuple[np.ndarray, int, int]:
    resized = cv2.resize(img_bgr, (img_size, img_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV).astype(np.float32) / 255.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    blur_diff = np.abs(gray - cv2.GaussianBlur(gray, (5, 5), 1.2))

    grid_h = img_size // patch_size
    grid_w = img_size // patch_size
    descriptors = []

    for r in range(grid_h):
        for c in range(grid_w):
            y0, y1 = r * patch_size, (r + 1) * patch_size
            x0, x1 = c * patch_size, (c + 1) * patch_size

            p_gray = gray[y0:y1, x0:x1]
            p_grad = grad_mag[y0:y1, x0:x1]
            p_lap = lap[y0:y1, x0:x1]
            p_bdiff = blur_diff[y0:y1, x0:x1]
            p_hsv = hsv[y0:y1, x0:x1]

            feat = [
                float(np.mean(p_gray)),
                float(np.std(p_gray)),
                float(np.percentile(p_gray, 10)),
                float(np.percentile(p_gray, 90)),
                float(np.mean(p_grad)),
                float(np.max(p_grad)),
                float(np.std(p_grad)),
                float(np.mean(p_lap)),
                float(np.max(p_lap)),
                float(np.mean(p_bdiff)),
                float(np.max(p_bdiff)),
                float(np.mean(p_hsv[:, :, 0])),
                float(np.std(p_hsv[:, :, 0])),
                float(np.mean(p_hsv[:, :, 1])),
                float(np.std(p_hsv[:, :, 1])),
                float(np.mean(p_hsv[:, :, 2])),
                float(r) / grid_h,
                float(c) / grid_w,
            ]
            descriptors.append(feat)

    return np.asarray(descriptors, dtype=np.float32), grid_h, grid_w


def _render_heatmap_and_boxes(
    img_bgr: np.ndarray, patch_scores: np.ndarray, grid_h: int, grid_w: int, threshold: float
) -> Tuple[str, List[Dict[str, int]]]:
    h, w = img_bgr.shape[:2]
    score_grid = patch_scores.reshape(grid_h, grid_w)
    score_map = cv2.resize(score_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    score_map = np.maximum(0.0, score_map)
    norm_denom = max(float(score_map.max()), threshold * 1.5, 1e-6)
    norm_map = np.clip(score_map / norm_denom, 0.0, 1.0)

    heatmap_u8 = (norm_map * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img_bgr, 0.58, heatmap_color, 0.42, 0)

    # Localize defective bounding boxes above threshold
    mask_u8 = (score_map > threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[Dict[str, int]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= max(16, (h * w) * 0.001):
            bx, by, bw, bh = cv2.boundingRect(cnt)
            boxes.append({"x": int(bx), "y": int(by), "w": int(bw), "h": int(bh)})
            cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)

    rgb_overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_overlay)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}", boxes


def train_and_evaluate_mvtec_ad(
    data_dir: Path, models_dir: Path, category: Optional[str] = None
) -> Dict[str, Any]:
    scan = scan_mvtec_ad(data_dir)
    if not scan["available"]:
        raise FileNotFoundError(
            f"MVTec AD dataset not found or empty in '{data_dir}'. Place categories (e.g. screw/train/good) first."
        )

    target_cat = category or scan["categories"][0]
    cat_dir = data_dir / target_cat
    train_imgs = _list_images(cat_dir / "train" / "good")
    if not train_imgs:
        raise FileNotFoundError(f"No normal training images found at '{cat_dir / 'train' / 'good'}'.")

    t0 = time.perf_counter()
    train_patches = []
    for p in train_imgs:
        img = cv2.imread(str(p))
        if img is None:
            continue
        desc, gh, gw = _extract_patch_grid(img)
        train_patches.append(desc)

    bank = np.vstack(train_patches)
    feat_mean = bank.mean(axis=0)
    feat_std = bank.std(axis=0) + 1e-6
    bank_norm = (bank - feat_mean) / feat_std

    # Coreset subsample if large
    if len(bank_norm) > 8000:
        idx = np.random.default_rng(42).choice(len(bank_norm), size=8000, replace=False)
        bank_norm = bank_norm[idx]

    nn = NearestNeighbors(n_neighbors=3, metric="euclidean")
    nn.fit(bank_norm)

    # Calibrate normal threshold on training images (leave-one-self exclusion via k=2..3)
    train_image_scores = []
    for desc in train_patches:
        d_norm = (desc - feat_mean) / feat_std
        dists, _ = nn.kneighbors(d_norm)
        p_scores = dists[:, 1:].mean(axis=1)
        train_image_scores.append(float(np.percentile(p_scores, 95)))

    threshold = float(np.mean(train_image_scores) + 2.5 * np.std(train_image_scores))
    patch_threshold = float(threshold * 0.95)
    train_time = time.perf_counter() - t0

    artifact_path = models_dir / f"mvtec_ad_{target_cat}.joblib"
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "dataset": "mvtec_ad",
        "category": target_cat,
        "bank_norm": bank_norm,
        "feat_mean": feat_mean,
        "feat_std": feat_std,
        "threshold": threshold,
        "patch_threshold": patch_threshold,
        "grid_h": gh,
        "grid_w": gw,
        "train_score_stats": {
            "mean": float(np.mean(train_image_scores)),
            "std": float(np.std(train_image_scores)),
            "min": float(np.min(train_image_scores)),
            "max": float(np.max(train_image_scores)),
        },
    }
    joblib.dump(bundle, artifact_path)

    # Evaluate on test split if present
    y_true: List[int] = []
    y_score: List[float] = []
    pixel_true: List[np.ndarray] = []
    pixel_pred: List[np.ndarray] = []
    inf_times: List[float] = []

    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"
    if test_dir.exists():
        for defect_dir in sorted([d for d in test_dir.iterdir() if d.is_dir()]):
            label = 0 if defect_dir.name == "good" else 1
            for img_path in _list_images(defect_dir):
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                t_inf0 = time.perf_counter()
                desc, _, _ = _extract_patch_grid(img)
                d_norm = (desc - feat_mean) / feat_std
                dists, _ = nn.kneighbors(d_norm)
                p_scores = dists.mean(axis=1)
                img_score = float(np.percentile(p_scores, 95))
                inf_times.append((time.perf_counter() - t_inf0) * 1000.0)

                y_true.append(label)
                y_score.append(img_score)

                if label == 1 and gt_dir.exists():
                    mask_candidates = [
                        gt_dir / defect_dir.name / f"{img_path.stem}_mask.png",
                        gt_dir / defect_dir.name / f"{img_path.stem}.png",
                    ]
                    mask_path = next((m for m in mask_candidates if m.exists()), None)
                    if mask_path:
                        gt_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                        if gt_mask is not None:
                            gt_resized = cv2.resize(gt_mask, (gw, gh), interpolation=cv2.INTER_NEAREST)
                            pixel_true.append((gt_resized > 127).astype(int).ravel())
                            pixel_pred.append(p_scores.ravel())

    metrics: Dict[str, Any] = {
        "category": target_cat,
        "train_images": len(train_imgs),
        "test_images": len(y_true),
        "train_time_seconds": round(train_time, 3),
        "avg_inference_ms": round(float(np.mean(inf_times)), 2) if inf_times else None,
        "threshold": round(threshold, 4),
    }

    if y_true and len(set(y_true)) > 1:
        y_pred = [1 if s > threshold else 0 for s in y_score]
        metrics.update(
            {
                "image_roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
                "score_distribution": {
                    "normal_mean": round(float(np.mean([s for y, s in zip(y_true, y_score) if y == 0])), 4),
                    "anomaly_mean": round(float(np.mean([s for y, s in zip(y_true, y_score) if y == 1])), 4),
                },
            }
        )
    elif y_true:
        metrics["note"] = "Test split contains only one class; ROC-AUC requires both normal and defective samples."

    if pixel_true:
        pt = np.concatenate(pixel_true)
        pp = np.concatenate(pixel_pred)
        if len(np.unique(pt)) > 1:
            metrics["pixel_roc_auc"] = round(float(roc_auc_score(pt, pp)), 4)

    return {
        "artifact_path": str(artifact_path),
        "metrics": metrics,
        "categories_available": scan["categories"],
    }


def predict_mvtec_ad(image_bytes: bytes, models_dir: Path, category: Optional[str] = None) -> Dict[str, Any]:
    candidates = sorted(models_dir.glob("mvtec_ad_*.joblib"))
    model_path = (
        models_dir / f"mvtec_ad_{category}.joblib"
        if category
        else (candidates[0] if candidates else None)
    )
    if not model_path or not model_path.exists():
        return {
            "model_available": False,
            "dataset": "mvtec_ad",
            "category": category or "screw",
            "status": "MODEL_UNAVAILABLE",
            "message": "MVTec AD model has not been trained yet. Load MVTec AD images in Dataset & Model Management and train first.",
        }

    bundle = joblib.load(model_path)
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Uploaded file could not be decoded as an image.")

    t0 = time.perf_counter()
    desc, gh, gw = _extract_patch_grid(img_bgr)
    d_norm = (desc - bundle["feat_mean"]) / bundle["feat_std"]
    nn = NearestNeighbors(n_neighbors=3, metric="euclidean")
    nn.fit(bundle["bank_norm"])
    dists, _ = nn.kneighbors(d_norm)
    patch_scores = dists.mean(axis=1)
    raw_score = float(np.percentile(patch_scores, 95))
    threshold = float(bundle["threshold"])
    norm_score = round(min(1.0, raw_score / max(threshold * 1.5, 1e-6)), 4)
    is_defective = raw_score > threshold

    heatmap_b64, boxes = _render_heatmap_and_boxes(
        img_bgr, patch_scores, gh, gw, bundle["patch_threshold"]
    )
    inf_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "model_available": True,
        "dataset": "mvtec_ad",
        "category": bundle["category"],
        "status": "DEFECT_DETECTED" if is_defective else "NORMAL",
        "is_anomalous": bool(is_defective),
        "anomaly_score": norm_score,
        "raw_distance_score": round(raw_score, 4),
        "threshold": round(threshold, 4),
        "localized_regions": boxes,
        "heatmap_data_url": heatmap_b64,
        "inference_time_ms": inf_ms,
        "explanation": (
            f"PatchCore surface memory-bank distance {raw_score:.3f} vs calibrated threshold {threshold:.3f}. "
            + (f"Localized {len(boxes)} surface defect region(s)." if is_defective else "Surface patches align with normal baseline.")
        ),
    }
