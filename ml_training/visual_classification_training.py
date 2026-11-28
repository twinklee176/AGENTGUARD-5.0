"""Visual Multiclass Defect Classification Pipeline (PyTorch + Grad-CAM).

Used separately for:
- Dataset 1: NEU Surface Defect Database (neu_surface_defect)
- Dataset 5: Magnetic Tile Surface Defects (magnetic_tile)
- Dataset 4: DAGM 2007 (dagm, when class-folder / label-based)

Never mixes datasets. Preserves official splits when present and uses
reproducible stratified splits otherwise. Fits normalization on train only.
"""

import base64
from collections import Counter
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ml_training.common import (
    CancelCheck,
    ProgressCallback,
    TrainingCancelledError,
    append_log,
    atomic_save_torch,
    atomic_write_json,
    next_model_version,
    save_confusion_matrix_png,
    write_training_history_csv,
)
from ml_training.dataset_discovery import IMAGE_EXTS


class LightweightSurfaceCNN(nn.Module):
    """CPU-friendly CNN with accessible last conv layer for Grad-CAM."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.25)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.fc(x)


class ImageListDataset(Dataset):
    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        image_size: int,
        mean: np.ndarray,
        std: np.ndarray,
        augment: bool = False,
    ):
        self.samples = samples
        self.image_size = image_size
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB").resize((self.image_size, self.image_size), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
        if self.augment and random.random() < 0.5:
            arr = np.ascontiguousarray(arr[:, ::-1, :])
        arr = (arr - self.mean) / (self.std + 1e-6)
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
        return tensor, label


def _collect_classification_samples(
    dataset_dir: Path,
    sample_limit: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    all_imgs = sorted(
        [
            p
            for p in dataset_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTS
            and "mask" not in p.stem.lower()
            and "ground_truth" not in str(p).lower()
        ]
    )
    if not all_imgs:
        raise ValueError(f"No classification images found in '{dataset_dir}'.")

    # Detect official train / val / test folders if present
    train_raw: List[Tuple[Path, str]] = []
    val_raw: List[Tuple[Path, str]] = []
    test_raw: List[Tuple[Path, str]] = []
    unsplit_raw: List[Tuple[Path, str]] = []

    for p in all_imgs:
        parts_lower = [part.lower() for part in p.parts]
        label = p.parent.name
        if "train" in parts_lower:
            train_raw.append((p, label))
        elif "val" in parts_lower or "validation" in parts_lower:
            val_raw.append((p, label))
        elif "test" in parts_lower:
            test_raw.append((p, label))
        else:
            unsplit_raw.append((p, label))

    rng = random.Random(seed)
    if sample_limit and sample_limit > 0:
        if train_raw or val_raw or test_raw:
            total = len(train_raw) + len(val_raw) + len(test_raw)
            if total > sample_limit:
                ratio = sample_limit / total
                rng.shuffle(train_raw)
                rng.shuffle(val_raw)
                rng.shuffle(test_raw)
                train_raw = train_raw[: max(6, int(len(train_raw) * ratio))]
                val_raw = val_raw[: max(2, int(len(val_raw) * ratio))] if val_raw else []
                test_raw = test_raw[: max(2, int(len(test_raw) * ratio))] if test_raw else []
        elif len(unsplit_raw) > sample_limit:
            rng.shuffle(unsplit_raw)
            unsplit_raw = unsplit_raw[:sample_limit]

    all_labels = sorted(
        {lbl for _, lbl in (train_raw + val_raw + test_raw + unsplit_raw)}
    )
    class_to_idx = {c: i for i, c in enumerate(all_labels)}

    def _encode(items: List[Tuple[Path, str]]) -> List[Tuple[Path, int]]:
        return [(p, class_to_idx[lbl]) for p, lbl in items]

    if train_raw and (val_raw or test_raw):
        train_items = _encode(train_raw)
        if val_raw and test_raw:
            val_items = _encode(val_raw)
            test_items = _encode(test_raw)
        elif val_raw:
            # Split official validation evenly into val & test (stratified)
            enc_val = _encode(val_raw)
            y_val = [y for _, y in enc_val]
            if len(enc_val) >= len(all_labels) * 2 and min(Counter(y_val).values()) >= 2:
                sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
                v_idx, t_idx = next(sss.split(np.zeros(len(enc_val)), y_val))
                val_items = [enc_val[i] for i in v_idx]
                test_items = [enc_val[i] for i in t_idx]
            else:
                mid = max(1, len(enc_val) // 2)
                val_items = enc_val[:mid]
                test_items = enc_val[mid:] or enc_val[:mid]
        else:
            enc_test = _encode(test_raw)
            mid = max(1, len(enc_test) // 2)
            val_items = enc_test[:mid]
            test_items = enc_test[mid:] or enc_test[:mid]
        split_mode = "official_split_preserved"
    else:
        combined = _encode(train_raw + val_raw + test_raw + unsplit_raw)
        y_all = [y for _, y in combined]
        if len(combined) >= max(10, len(all_labels) * 3) and min(Counter(y_all).values()) >= 3:
            sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
            tr_idx, tmp_idx = next(sss1.split(np.zeros(len(combined)), y_all))
            train_items = [combined[i] for i in tr_idx]
            tmp_items = [combined[i] for i in tmp_idx]
            y_tmp = [y for _, y in tmp_items]
            if min(Counter(y_tmp).values()) >= 2:
                sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
                v_idx, t_idx = next(sss2.split(np.zeros(len(tmp_items)), y_tmp))
                val_items = [tmp_items[i] for i in v_idx]
                test_items = [tmp_items[i] for i in t_idx]
            else:
                mid = max(1, len(tmp_items) // 2)
                val_items = tmp_items[:mid]
                test_items = tmp_items[mid:] or tmp_items[:mid]
        else:
            rng.shuffle(combined)
            n = len(combined)
            n_tr = max(1, int(0.7 * n))
            n_val = max(1, int(0.15 * n))
            train_items = combined[:n_tr]
            val_items = combined[n_tr : n_tr + n_val] or combined[:1]
            test_items = combined[n_tr + n_val :] or val_items
        split_mode = "reproducible_stratified_split"

    return {
        "class_names": all_labels,
        "train": train_items,
        "val": val_items,
        "test": test_items,
        "split_mode": split_mode,
        "is_sampled": bool(sample_limit and sample_limit > 0),
    }


def _compute_train_channel_stats(
    train_items: List[Tuple[Path, int]], image_size: int, max_eval: int = 200
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute channel mean & std strictly from training split (no leakage)."""
    subset = train_items[:max_eval]
    means = []
    stds = []
    for p, _ in subset:
        with Image.open(p) as img:
            arr = np.asarray(img.convert("RGB").resize((image_size, image_size)), dtype=np.float32) / 255.0
            means.append(arr.mean(axis=(0, 1)))
            stds.append(arr.std(axis=(0, 1)))
    mean = np.mean(means, axis=0) if means else np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.mean(stds, axis=0) if stds else np.array([0.229, 0.224, 0.225], dtype=np.float32)
    std = np.clip(std, 0.05, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def _evaluate_loader(
    model: nn.Module, loader: DataLoader, class_names: List[str], device: torch.device
) -> Dict[str, Any]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    probs_list: List[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            y_true.extend(yb.numpy().tolist())
            y_pred.extend(preds.tolist())
            probs_list.append(probs)

    y_probs = np.vstack(probs_list) if probs_list else np.zeros((0, len(class_names)))
    acc = float(accuracy_score(y_true, y_pred)) if y_true else 0.0
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))).tolist()

    roc_auc: Optional[float] = None
    try:
        if len(set(y_true)) >= 2 and y_probs.shape[0] == len(y_true):
            if len(class_names) == 2:
                roc_auc = float(roc_auc_score(y_true, y_probs[:, 1]))
            else:
                roc_auc = float(roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro"))
    except Exception:
        roc_auc = None

    per_class = {
        cname: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1_score": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i, cname in enumerate(class_names)
    }

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(p_macro), 4),
        "recall_macro": round(float(r_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "roc_auc_macro": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": cm,
        "per_class": per_class,
        "evaluated_samples": len(y_true),
    }


def train_visual_classification(
    dataset_id: str,
    dataset_dir: Path,
    model_dir: Path,
    *,
    image_size: int = 96,
    batch_size: int = 16,
    epochs: int = 5,
    sample_limit: Optional[int] = None,
    learning_rate: float = 1e-3,
    seed: int = 42,
    overwrite: bool = True,
    progress_callback: ProgressCallback = None,
    cancel_check: CancelCheck = None,
) -> Dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    model_dir.mkdir(parents=True, exist_ok=True)
    log_path = model_dir / "training.log"
    append_log(log_path, f"Starting visual classification training for '{dataset_id}' from '{dataset_dir}'.")

    data_info = _collect_classification_samples(dataset_dir, sample_limit=sample_limit, seed=seed)
    class_names = data_info["class_names"]
    train_items = data_info["train"]
    val_items = data_info["val"]
    test_items = data_info["test"]

    append_log(
        log_path,
        f"Discovered {len(class_names)} classes: {class_names}. "
        f"Split ({data_info['split_mode']}): train={len(train_items)}, val={len(val_items)}, test={len(test_items)}.",
    )

    mean, std = _compute_train_channel_stats(train_items, image_size)
    train_ds = ImageListDataset(train_items, image_size, mean, std, augment=True)
    val_ds = ImageListDataset(val_items, image_size, mean, std, augment=False)
    test_ds = ImageListDataset(test_items, image_size, mean, std, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cpu")
    model = LightweightSurfaceCNN(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history: List[Dict[str, Any]] = []
    best_val_f1 = -1.0
    best_state = None

    for epoch in range(1, epochs + 1):
        if cancel_check and cancel_check():
            append_log(log_path, f"Training cancelled safely before epoch {epoch}.")
            raise TrainingCancelledError("Training cancelled by user.")

        model.train()
        running_loss = 0.0
        steps = 0
        for xb, yb in train_loader:
            if cancel_check and cancel_check():
                append_log(log_path, f"Training cancelled safely during epoch {epoch}.")
                raise TrainingCancelledError("Training cancelled by user.")
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1

        train_loss = round(running_loss / max(steps, 1), 4)
        val_eval = _evaluate_loader(model, val_loader, class_names, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_accuracy": val_eval["accuracy"],
            "val_f1_macro": val_eval["f1_macro"],
            "elapsed_seconds": round(time.time() - t0, 2),
        }
        history.append(row)
        append_log(
            log_path,
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_acc={val_eval['accuracy']:.4f} | val_f1={val_eval['f1_macro']:.4f}",
        )

        if val_eval["f1_macro"] >= best_val_f1:
            best_val_f1 = val_eval["f1_macro"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if progress_callback:
            progress_callback(
                {
                    "dataset_id": dataset_id,
                    "epoch": epoch,
                    "total_epochs": epochs,
                    "progress": round((epoch / epochs) * 90.0, 1),
                    "elapsed_seconds": round(time.time() - t0, 2),
                    "metrics": row,
                }
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    test_eval = _evaluate_loader(model, test_loader, class_names, device)
    duration = round(time.time() - t0, 2)
    version = next_model_version(model_dir, overwrite=overwrite)

    ckpt_path = model_dir / "model.pt"
    atomic_save_torch(
        {
            "state_dict": model.state_dict(),
            "class_names": class_names,
            "image_size": image_size,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "architecture": "LightweightSurfaceCNN",
            "version": version,
        },
        ckpt_path,
    )

    cm_path = model_dir / "confusion_matrix.png"
    save_confusion_matrix_png(
        test_eval["confusion_matrix"],
        class_names,
        cm_path,
        title=f"{dataset_id} Test Confusion Matrix",
    )
    write_training_history_csv(model_dir / "training_history.csv", history)

    training_config = {
        "dataset_id": dataset_id,
        "architecture": "LightweightSurfaceCNN",
        "image_size": image_size,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "sample_limit": sample_limit,
        "is_sampled": data_info["is_sampled"],
        "seed": seed,
        "device": "cpu",
    }
    dataset_metadata = {
        "dataset_id": dataset_id,
        "source_dir": str(dataset_dir),
        "split_mode": data_info["split_mode"],
        "train_count": len(train_items),
        "val_count": len(val_items),
        "test_count": len(test_items),
        "num_classes": len(class_names),
        "is_sampled": data_info["is_sampled"],
    }
    eval_payload = {
        "dataset_id": dataset_id,
        "task": "visual_classification",
        "is_sampled": data_info["is_sampled"],
        "test_metrics": test_eval,
        "best_val_f1_macro": best_val_f1,
        "duration_seconds": duration,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    model_metadata = {
        "model_id": f"model_{dataset_id}",
        "dataset_id": dataset_id,
        "name": f"{dataset_id} Visual Classifier",
        "algorithm": "LightweightSurfaceCNN (PyTorch) + Grad-CAM",
        "version": version,
        "artifact_path": str(ckpt_path),
        "confusion_matrix_path": str(cm_path),
        "status": "COMPLETED",
        "last_trained_at": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": duration,
        "is_sampled": data_info["is_sampled"],
    }

    atomic_write_json(model_dir / "training_config.json", training_config)
    atomic_write_json(model_dir / "dataset_metadata.json", dataset_metadata)
    atomic_write_json(model_dir / "class_names.json", class_names)
    atomic_write_json(model_dir / "evaluation_results.json", eval_payload)
    atomic_write_json(model_dir / "model_metadata.json", model_metadata)

    append_log(
        log_path,
        f"Training COMPLETED in {duration}s. Test accuracy={test_eval['accuracy']:.4f}, F1={test_eval['f1_macro']:.4f}.",
    )
    if progress_callback:
        progress_callback(
            {
                "dataset_id": dataset_id,
                "epoch": epochs,
                "total_epochs": epochs,
                "progress": 100.0,
                "elapsed_seconds": duration,
            }
        )

    return {
        "status": "COMPLETED",
        "artifact_path": str(ckpt_path),
        "version": version,
        "duration_seconds": duration,
        "metrics": eval_payload["test_metrics"],
        "is_sampled": data_info["is_sampled"],
    }


def predict_visual_classification(image_bytes: bytes, model_dir: Path) -> Dict[str, Any]:
    ckpt_path = model_dir / "model.pt"
    if not ckpt_path.exists():
        return {
            "model_available": False,
            "status": "NOT EVALUATED",
            "message": f"No trained model checkpoint found at '{ckpt_path}'. Train the model first.",
        }

    t0 = time.time()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names: List[str] = ckpt["class_names"]
    image_size: int = int(ckpt["image_size"])
    mean = np.array(ckpt["mean"], dtype=np.float32)
    std = np.array(ckpt["std"], dtype=np.float32)

    model = LightweightSurfaceCNN(num_classes=len(class_names))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with Image.open(io.BytesIO(image_bytes)) as img:
        orig_rgb = img.convert("RGB")
        resized = orig_rgb.resize((image_size, image_size), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0

    norm_arr = (arr - mean) / (std + 1e-6)
    x = torch.from_numpy(norm_arr.transpose(2, 0, 1)).unsqueeze(0).float()

    # Grad-CAM hooks on conv3
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def fwd_hook(_m, _inp, out):
        activations.append(out)

    def bwd_hook(_m, _gin, gout):
        gradients.append(gout[0])

    h1 = model.conv3.register_forward_hook(fwd_hook)
    h2 = model.conv3.register_full_backward_hook(bwd_hook)

    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0]
    pred_idx = int(torch.argmax(probs).item())
    confidence = float(probs[pred_idx].item())

    model.zero_grad()
    logits[0, pred_idx].backward()
    h1.remove()
    h2.remove()

    heatmap_b64 = None
    if activations and gradients:
        act = activations[0][0].detach().numpy()  # (C, H, W)
        grad = gradients[0][0].detach().numpy()  # (C, H, W)
        weights = np.mean(grad, axis=(1, 2))
        cam = np.zeros(act.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * act[i]
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()
        cam_resized = cv2.resize(cam, (orig_rgb.width, orig_rgb.height))
        cam_uint8 = np.uint8(255 * cam_resized)
        colored = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        orig_bgr = cv2.cvtColor(np.asarray(orig_rgb), cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(orig_bgr, 0.55, colored, 0.45, 0)
        ok, buf = cv2.imencode(".png", overlay)
        if ok:
            heatmap_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    top_probs = {
        class_names[i]: round(float(probs[i].item()), 4) for i in range(len(class_names))
    }

    return {
        "model_available": True,
        "status": "EVALUATED",
        "predicted_class": class_names[pred_idx],
        "confidence": round(confidence, 4),
        "anomaly_score": round(confidence, 4),
        "threshold": 0.5,
        "is_defective": True,
        "class_probabilities": top_probs,
        "heatmap_base64": heatmap_b64,
        "heatmap_data_url": f"data:image/png;base64,{heatmap_b64}" if heatmap_b64 else None,
        "heatmap_label": "Grad-CAM Model Attention (explanation of model focus, NOT a ground-truth defect mask)",
        "localized_regions": [],
        "explanation": (
            f"Predicted steel surface defect class '{class_names[pred_idx]}' with confidence "
            f"{confidence * 100:.1f}% using LightweightSurfaceCNN. Grad-CAM highlights model attention regions (not a ground-truth mask)."
        ),
        "inference_time_ms": round((time.time() - t0) * 1000.0, 2),
        "model_version": ckpt.get("version", "v1.0.0"),
    }
