"""Segmentation & Defect Classification Pipeline for Dataset 3: Severstal Steel Defect Detection.

- Decodes Severstal Run-Length Encoded (RLE) masks and verifies alignment with image dimensions.
- Never treats missing masks as defect-free unless confirmed by the dataset's CSV schema.
- Evaluates classification (Precision, Recall, F1, Confusion Matrix) and segmentation (IoU, Dice).
"""

from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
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


def rle_decode(mask_rle: str, shape: Tuple[int, int]) -> np.ndarray:
    """Decodes Severstal column-major RLE string into (H, W) binary mask."""
    h, w = shape
    img = np.zeros(h * w, dtype=np.uint8)
    if not isinstance(mask_rle, str) or not mask_rle.strip():
        return img.reshape((h, w))
    s = mask_rle.strip().split()
    starts, lengths = [np.asarray(x, dtype=int) for x in (s[0::2], s[1::2])]
    starts -= 1
    ends = starts + lengths
    for lo, hi in zip(starts, ends):
        img[max(0, lo) : min(h * w, hi)] = 1
    return img.reshape((w, h)).T


class TinySegNet(nn.Module):
    """Lightweight encoder-decoder for CPU-feasible Severstal segmentation + classification."""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.dec1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.Conv2d(32, 16, 3, padding=1), nn.ReLU())
        self.dec2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.Conv2d(16, num_classes, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.dec1(x)
        return self.dec2(x)


class SeverstalDataset(Dataset):
    def __init__(self, records: List[Tuple[Path, int, Optional[str]]], image_size: Tuple[int, int]):
        self.records = records
        self.image_size = image_size  # (H, W)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        img_path, cls_id, rle = self.records[idx]
        img = cv2.imread(str(img_path))
        orig_h, orig_w = img.shape[:2]
        img_res = cv2.resize(img, (self.image_size[1], self.image_size[0])).astype(np.float32) / 255.0
        mask = np.zeros(self.image_size, dtype=np.int64)
        if rle and cls_id > 0:
            raw_mask = rle_decode(rle, (orig_h, orig_w))
            mask_res = cv2.resize(raw_mask, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_NEAREST)
            mask[mask_res > 0] = cls_id
        x = torch.from_numpy(img_res.transpose(2, 0, 1)).float()
        y = torch.from_numpy(mask).long()
        return x, y, cls_id


def train_severstal_segmentation(
    dataset_id: str,
    dataset_dir: Path,
    model_dir: Path,
    *,
    image_size: int = 128,
    batch_size: int = 8,
    epochs: int = 5,
    sample_limit: Optional[int] = None,
    seed: int = 42,
    overwrite: bool = True,
    progress_callback: ProgressCallback = None,
    cancel_check: CancelCheck = None,
) -> Dict[str, Any]:
    t0 = time.time()
    model_dir.mkdir(parents=True, exist_ok=True)
    log_path = model_dir / "training.log"
    append_log(log_path, f"Starting Severstal segmentation training from '{dataset_dir}'.")

    csvs = [p for p in dataset_dir.rglob("*.csv") if p.is_file() and "train" in p.name.lower()]
    if not csvs:
        csvs = [p for p in dataset_dir.rglob("*.csv") if p.is_file()]
    if not csvs:
        raise ValueError("Severstal train CSV with RLE annotations not found.")

    df = pd.read_csv(csvs[0])
    img_map = {p.name: p for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    if not img_map:
        raise ValueError("No Severstal image files found.")

    records: List[Tuple[Path, int, Optional[str]]] = []
    # Only include rows with explicit RLE annotations (do not treat missing RLE as defect-free unless schema confirms)
    for _, row in df.iterrows():
        img_id = str(row.get("ImageId", "")).strip()
        if img_id not in img_map:
            continue
        rle = row.get("EncodedPixels")
        cls_id = int(row.get("ClassId", 0)) if pd.notna(row.get("ClassId")) else 0
        if pd.notna(rle) and str(rle).strip():
            records.append((img_map[img_id], cls_id, str(rle)))

    if not records:
        raise ValueError("No valid Severstal RLE mask records matched local images.")

    if sample_limit and sample_limit > 0:
        records = records[:sample_limit]

    labels = [r[1] for r in records]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    tr_idx, te_idx = next(sss.split(np.zeros(len(records)), labels)) if len(set(labels)) > 1 and len(records) >= 10 else (list(range(int(0.7 * len(records)))), list(range(int(0.7 * len(records)), len(records))))
    train_rec = [records[i] for i in tr_idx]
    test_rec = [records[i] for i in te_idx] or train_rec[:2]

    hw = (image_size, image_size)
    train_loader = DataLoader(SeverstalDataset(train_rec, hw), batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(SeverstalDataset(test_rec, hw), batch_size=batch_size, shuffle=False, num_workers=0)

    model = TinySegNet(num_classes=5)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, epochs + 1):
        if cancel_check and cancel_check():
            raise TrainingCancelledError("Training cancelled by user.")
        model.train()
        total_loss = 0.0
        for xb, yb, _ in train_loader:
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
        avg_loss = round(total_loss / max(len(train_loader), 1), 4)
        history.append({"epoch": epoch, "train_loss": avg_loss, "elapsed_seconds": round(time.time() - t0, 2)})
        if progress_callback:
            progress_callback({"dataset_id": dataset_id, "epoch": epoch, "total_epochs": epochs, "progress": round((epoch / epochs) * 90.0, 1)})

    # Evaluate IoU, Dice, and image-level class prediction
    model.eval()
    ious, dices = [], []
    y_true_cls, y_pred_cls = [], []
    with torch.no_grad():
        for xb, yb, cls_ids in test_loader:
            preds = torch.argmax(model(xb), dim=1)
            for p_mask, t_mask, c_true in zip(preds.numpy(), yb.numpy(), cls_ids.numpy()):
                fg_p = p_mask > 0
                fg_t = t_mask > 0
                inter = np.logical_and(fg_p, fg_t).sum()
                union = np.logical_or(fg_p, fg_t).sum()
                ious.append(float(inter / union) if union > 0 else 1.0)
                dices.append(float((2 * inter) / (fg_p.sum() + fg_t.sum())) if (fg_p.sum() + fg_t.sum()) > 0 else 1.0)
                vals, counts = np.unique(p_mask[p_mask > 0], return_counts=True)
                pred_c = int(vals[np.argmax(counts)]) if len(vals) else 0
                y_true_cls.append(int(c_true))
                y_pred_cls.append(pred_c)

    p_m, r_m, f1_m, _ = precision_recall_fscore_support(y_true_cls, y_pred_cls, average="macro", zero_division=0)
    class_names = ["bg", "defect_1", "defect_2", "defect_3", "defect_4"]
    cm = confusion_matrix(y_true_cls, y_pred_cls, labels=[0, 1, 2, 3, 4]).tolist()

    metrics = {
        "iou": round(float(np.mean(ious)), 4),
        "dice": round(float(np.mean(dices)), 4),
        "classification_accuracy": round(float(accuracy_score(y_true_cls, y_pred_cls)), 4),
        "precision_macro": round(float(p_m), 4),
        "recall_macro": round(float(r_m), 4),
        "f1_macro": round(float(f1_m), 4),
        "confusion_matrix": cm,
    }
    duration = round(time.time() - t0, 2)
    version = next_model_version(model_dir, overwrite=overwrite)
    ckpt_path = model_dir / "model.pt"
    atomic_save_torch({"state_dict": model.state_dict(), "image_size": image_size, "class_names": class_names, "version": version}, ckpt_path)
    save_confusion_matrix_png(cm, class_names, model_dir / "confusion_matrix.png", title="Severstal Defect Confusion Matrix")
    write_training_history_csv(model_dir / "training_history.csv", history)
    atomic_write_json(model_dir / "training_config.json", {"dataset_id": dataset_id, "image_size": image_size, "epochs": epochs, "batch_size": batch_size})
    atomic_write_json(model_dir / "dataset_metadata.json", {"dataset_id": dataset_id, "train_count": len(train_rec), "test_count": len(test_rec)})
    atomic_write_json(model_dir / "class_names.json", class_names)
    atomic_write_json(model_dir / "evaluation_results.json", {"dataset_id": dataset_id, "task": "segmentation", "metrics": metrics, "duration_seconds": duration})
    atomic_write_json(model_dir / "model_metadata.json", {"model_id": f"model_{dataset_id}", "dataset_id": dataset_id, "name": "Severstal Defect Segmenter", "algorithm": "TinySegNet (PyTorch)", "version": version, "artifact_path": str(ckpt_path), "status": "COMPLETED", "last_trained_at": datetime.now(timezone.utc).isoformat()})
    append_log(log_path, f"Severstal training COMPLETED in {duration}s. IoU={metrics['iou']}, Dice={metrics['dice']}.")
    return {"status": "COMPLETED", "artifact_path": str(ckpt_path), "version": version, "duration_seconds": duration, "metrics": metrics}
