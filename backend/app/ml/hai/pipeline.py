"""DATASET 4: HAI (HIL-based Augmented ICS) Anomaly Detection Pipeline.

Requirements enforced:
- Chronological split (no time-series data leakage)
- Timestamps & missing values handled cleanly
- Evaluates Isolation Forest, Random Forest (when labels exist), and PyTorch Autoencoder
- Computes Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, FPR, FNR, Detection Latency
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


class TabularAutoencoder(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        h = max(8, min(32, input_dim // 2))
        b = max(4, h // 2)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h),
            nn.ReLU(),
            nn.Linear(h, b),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(b, h),
            nn.ReLU(),
            nn.Linear(h, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def _find_csvs(data_dir: Path) -> List[Path]:
    if not data_dir.exists():
        return []
    return sorted(list(data_dir.rglob("*.csv")))


def scan_hai(data_dir: Path) -> Dict[str, Any]:
    csvs = _find_csvs(data_dir)
    if not csvs:
        return {"available": False, "num_samples": 0, "num_features": 0, "files": []}

    total_rows = 0
    num_features = 0
    for f in csvs:
        try:
            df_head = pd.read_csv(f, nrows=5)
            num_features = max(num_features, len(df_head.columns))
            # Count lines efficiently
            with open(f, "rb") as fp:
                total_rows += max(0, sum(1 for _ in fp) - 1)
        except Exception:
            continue

    return {
        "available": total_rows > 0,
        "num_samples": total_rows,
        "num_features": num_features,
        "files": [f.name for f in csvs],
    }


def _extract_features_and_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray | None]:
    label_col = None
    for candidate in ("attack", "Attack", "ATTACK", "label", "Label"):
        if candidate in df.columns:
            label_col = candidate
            break

    y = None
    if label_col is not None:
        y = (pd.to_numeric(df[label_col], errors="coerce").fillna(0) > 0).astype(int).to_numpy()

    drop_cols = [c for c in df.columns if "time" in c.lower() or "attack" in c.lower() or c.lower() == "label"]
    feat_df = df.drop(columns=drop_cols, errors="ignore").apply(pd.to_numeric, errors="coerce")
    feat_df = feat_df.ffill().bfill().fillna(0.0)
    return feat_df, y


def _detection_latency(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Average samples between attack onset and first flagged prediction."""
    latencies = []
    in_attack = False
    onset = 0
    detected_in_segment = False
    for i in range(len(y_true)):
        if y_true[i] == 1 and not in_attack:
            in_attack = True
            onset = i
            detected_in_segment = False
        if in_attack and not detected_in_segment and y_pred[i] == 1:
            latencies.append(i - onset)
            detected_in_segment = True
        if y_true[i] == 0 and in_attack:
            in_attack = False
    return round(float(np.mean(latencies)), 2) if latencies else None


def _compute_cls_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / max(fp + tn, 1))
    fnr = float(fn / max(fn + tp, 1))
    res = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "confusion_matrix": cm.tolist(),
        "detection_latency_samples": _detection_latency(y_true, y_pred),
    }
    if len(np.unique(y_true)) > 1:
        res["roc_auc"] = round(float(roc_auc_score(y_true, scores)), 4)
    return res


def train_and_evaluate_hai(data_dir: Path, models_dir: Path) -> Dict[str, Any]:
    csvs = _find_csvs(data_dir)
    if not csvs:
        raise FileNotFoundError(f"HAI CSV files not found in '{data_dir}'.")

    train_files = [f for f in csvs if "train" in f.name.lower()]
    test_files = [f for f in csvs if "test" in f.name.lower()]

    if train_files and test_files:
        df_train = pd.concat([pd.read_csv(f) for f in train_files], ignore_index=True)
        df_test = pd.concat([pd.read_csv(f) for f in test_files], ignore_index=True)
    else:
        full_df = pd.concat([pd.read_csv(f) for f in csvs], ignore_index=True)
        # Strict chronological split (70% train / 30% test, zero shuffling)
        split = int(len(full_df) * 0.7)
        df_train = full_df.iloc[:split].copy()
        df_test = full_df.iloc[split:].copy()

    X_train_df, y_train = _extract_features_and_labels(df_train)
    X_test_df, y_test = _extract_features_and_labels(df_test)

    # Align columns strictly
    common_cols = [c for c in X_train_df.columns if c in X_test_df.columns]
    X_train_df = X_train_df[common_cols]
    X_test_df = X_test_df[common_cols]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_df.to_numpy(dtype=np.float32))
    X_test = scaler.transform(X_test_df.to_numpy(dtype=np.float32))

    # Normal rows for unsupervised training
    X_train_normal = X_train[y_train == 0] if (y_train is not None and np.any(y_train == 0)) else X_train

    t0 = time.perf_counter()
    # 1. Isolation Forest
    iso = IsolationForest(n_estimators=120, contamination=0.02, random_state=42, n_jobs=-1)
    iso.fit(X_train_normal)
    iso_scores = -iso.decision_function(X_test)
    iso_preds = (iso.predict(X_test) == -1).astype(int)

    # 2. Random Forest (when supervised labels with both classes exist in train)
    rf_model = None
    rf_metrics = {"status": "SKIPPED (no attack labels in training split)"}
    if y_train is not None and len(np.unique(y_train)) > 1:
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        if y_test is not None:
            rf_probs = rf_model.predict_proba(X_test)[:, 1]
            rf_preds = (rf_probs >= 0.5).astype(int)
            rf_metrics = _compute_cls_metrics(y_test, rf_preds, rf_probs)

    # 3. PyTorch Autoencoder
    ae_model = TabularAutoencoder(X_train.shape[1])
    opt = torch.optim.Adam(ae_model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    tensor_train = torch.tensor(X_train_normal[: min(len(X_train_normal), 20000)], dtype=torch.float32)
    ae_history = []
    ae_model.train()
    for _ in range(12):
        opt.zero_grad()
        recon = ae_model(tensor_train)
        loss = loss_fn(recon, tensor_train)
        loss.backward()
        opt.step()
        ae_history.append(round(float(loss.item()), 6))

    ae_model.eval()
    with torch.no_grad():
        tr_recon = ae_model(tensor_train)
        tr_mse = torch.mean((tr_recon - tensor_train) ** 2, dim=1).numpy()
        ae_threshold = float(np.mean(tr_mse) + 3.0 * np.std(tr_mse))

        t_inf0 = time.perf_counter()
        te_tensor = torch.tensor(X_test, dtype=torch.float32)
        te_recon = ae_model(te_tensor)
        ae_scores = torch.mean((te_recon - te_tensor) ** 2, dim=1).numpy()
        ae_inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(len(X_test), 1)
        ae_preds = (ae_scores > ae_threshold).astype(int)

    iso_metrics = _compute_cls_metrics(y_test, iso_preds, iso_scores) if y_test is not None else {"status": "UNLABELED TEST SPLIT"}
    ae_metrics = _compute_cls_metrics(y_test, ae_preds, ae_scores) if y_test is not None else {"status": "UNLABELED TEST SPLIT"}

    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = models_dir / "hai_pipeline.joblib"
    ae_weights_path = models_dir / "hai_autoencoder.pt"
    torch.save(ae_model.state_dict(), ae_weights_path)
    joblib.dump(
        {
            "dataset": "hai",
            "columns": common_cols,
            "scaler": scaler,
            "isolation_forest": iso,
            "random_forest": rf_model,
            "ae_threshold": ae_threshold,
            "ae_weights_path": str(ae_weights_path),
            "input_dim": len(common_cols),
        },
        artifact_path,
    )

    return {
        "artifact_path": str(artifact_path),
        "metrics": {
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "num_features": len(common_cols),
            "train_time_seconds": round(time.perf_counter() - t0, 3),
            "autoencoder_inference_ms_per_row": round(ae_inf_ms, 4),
            "autoencoder_loss_history": ae_history,
            "isolation_forest": iso_metrics,
            "random_forest": rf_metrics,
            "autoencoder": ae_metrics,
        },
    }
