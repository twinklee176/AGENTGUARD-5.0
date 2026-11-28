"""Shared utilities for resource-aware, atomic, and explainable ML pipelines."""

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, List, Optional


class TrainingCancelledError(Exception):
    """Raised when a user safely cancels an active training job."""


def atomic_write_bytes(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(target_path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def atomic_write_json(target_path: Path, payload: Any) -> None:
    content = json.dumps(payload, indent=2, default=str).encode("utf-8")
    atomic_write_bytes(target_path, content)


def atomic_save_torch(state_dict_or_obj: Any, target_path: Path) -> None:
    import torch

    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".pt", dir=str(target_path.parent))
    os.close(fd)
    try:
        torch.save(state_dict_or_obj, tmp_name)
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def atomic_save_joblib(obj: Any, target_path: Path) -> None:
    import joblib

    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".joblib", dir=str(target_path.parent))
    os.close(fd)
    try:
        joblib.dump(obj, tmp_name)
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def write_training_history_csv(target_path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".csv", dir=str(target_path.parent))
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_name, target_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def save_confusion_matrix_png(
    cm: List[List[int]],
    class_names: List[str],
    target_path: Path,
    title: str = "Confusion Matrix",
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(6, 5), dpi=120)
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                format(int(arr[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=8,
            )
    fig.tight_layout()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".png", dir=str(target_path.parent))
    os.close(fd)
    try:
        fig.savefig(tmp_name)
        plt.close(fig)
        os.replace(tmp_name, target_path)
    except Exception:
        plt.close(fig)
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def save_bar_plot_png(
    labels: List[str],
    values: List[float],
    target_path: Path,
    title: str,
    xlabel: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    y_pos = list(range(len(labels)))
    ax.barh(y_pos, values, color="#0ea5e9")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".png", dir=str(target_path.parent))
    os.close(fd)
    try:
        fig.savefig(tmp_name)
        plt.close(fig)
        os.replace(tmp_name, target_path)
    except Exception:
        plt.close(fig)
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def next_model_version(model_dir: Path, overwrite: bool = False) -> str:
    meta_file = model_dir / "model_metadata.json"
    if not meta_file.exists():
        return "v1.0.0"
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        cur = str(meta.get("version", "v1.0.0")).lstrip("v")
        major, minor, patch = [int(x) for x in cur.split(".")[:3]]
        if overwrite:
            return f"v{major}.{minor}.{patch + 1}"
        return f"v{major}.{minor + 1}.0"
    except Exception:
        return "v1.0.1"


def append_log(log_path: Path, msg: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {msg}\n")


ProgressCallback = Optional[Callable[[Dict[str, Any]], None]]
CancelCheck = Optional[Callable[[], bool]]
