"""DATASET 5: SWaT (Secure Water Treatment) Independent ICS Anomaly Detection Pipeline.

Supports actual SWaT CSV/XLSX formats, normal/attack labels ('Normal', 'Attack', 'A ttack'),
and chronological evaluation strictly separate from HAI.
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from app.ml.hai.pipeline import _compute_cls_metrics


def _find_swat_files(data_dir: Path) -> List[Path]:
    if not data_dir.exists():
        return []
    files = list(data_dir.rglob("*.csv")) + list(data_dir.rglob("*.xlsx"))
    return sorted(files)


def _read_swat_file(path: Path, nrows: int | None = None) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, nrows=nrows)
    return pd.read_csv(path, nrows=nrows)


def scan_swat(data_dir: Path) -> Dict[str, Any]:
    files = _find_swat_files(data_dir)
    if not files:
        return {"available": False, "num_samples": 0, "num_features": 0, "files": []}

    total_rows = 0
    num_features = 0
    for f in files:
        try:
            df_head = _read_swat_file(f, nrows=5)
            num_features = max(num_features, len(df_head.columns))
            if f.suffix.lower() == ".csv":
                with open(f, "rb") as fp:
                    total_rows += max(0, sum(1 for _ in fp) - 1)
            else:
                total_rows += len(pd.read_excel(f))
        except Exception:
            continue

    return {
        "available": total_rows > 0,
        "num_samples": total_rows,
        "num_features": num_features,
        "files": [f.name for f in files],
    }


def _extract_swat_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray | None]:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    label_col = None
    for cand in ("Normal/Attack", "Attack", "attack", "label", "Label"):
        if cand in df.columns:
            label_col = cand
            break

    y = None
    if label_col is not None:
        raw = df[label_col].astype(str).str.strip().str.lower().str.replace(" ", "", regex=False)
        y = np.where(raw.isin(["attack", "1", "true", "anomaly"]), 1, 0)

    drop_cols = [c for c in df.columns if "time" in c.lower() or c == label_col]
    feat_df = df.drop(columns=drop_cols, errors="ignore").apply(pd.to_numeric, errors="coerce")
    feat_df = feat_df.ffill().bfill().fillna(0.0)
    return feat_df, y


def train_and_evaluate_swat(data_dir: Path, models_dir: Path) -> Dict[str, Any]:
    files = _find_swat_files(data_dir)
    if not files:
        raise FileNotFoundError(
            f"SWaT dataset files not found in '{data_dir}'. Access requires SUTD iTrust approval; place authorized files manually."
        )

    normal_files = [f for f in files if "normal" in f.name.lower()]
    attack_files = [f for f in files if "attack" in f.name.lower()]

    if normal_files and attack_files:
        df_train = pd.concat([_read_swat_file(f) for f in normal_files], ignore_index=True)
        df_test = pd.concat([_read_swat_file(f) for f in attack_files], ignore_index=True)
    else:
        full_df = pd.concat([_read_swat_file(f) for f in files], ignore_index=True)
        split = int(len(full_df) * 0.7)
        df_train = full_df.iloc[:split].copy()
        df_test = full_df.iloc[split:].copy()

    X_train_df, y_train = _extract_swat_features(df_train)
    X_test_df, y_test = _extract_swat_features(df_test)
    common_cols = [c for c in X_train_df.columns if c in X_test_df.columns]
    X_train_df = X_train_df[common_cols]
    X_test_df = X_test_df[common_cols]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_df.to_numpy(dtype=np.float32))
    X_test = scaler.transform(X_test_df.to_numpy(dtype=np.float32))
    X_train_normal = X_train[y_train == 0] if (y_train is not None and np.any(y_train == 0)) else X_train

    t0 = time.perf_counter()
    iso = IsolationForest(n_estimators=120, contamination=0.03, random_state=42, n_jobs=-1)
    iso.fit(X_train_normal)
    t_inf0 = time.perf_counter()
    iso_scores = -iso.decision_function(X_test)
    iso_preds = (iso.predict(X_test) == -1).astype(int)
    inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(len(X_test), 1)

    iso_metrics = _compute_cls_metrics(y_test, iso_preds, iso_scores) if y_test is not None else {"status": "UNLABELED TEST SPLIT"}

    rf_model = None
    rf_metrics = {"status": "SKIPPED (no attack labels in training split)"}
    if y_train is not None and len(np.unique(y_train)) > 1:
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        if y_test is not None:
            rf_probs = rf_model.predict_proba(X_test)[:, 1]
            rf_preds = (rf_probs >= 0.5).astype(int)
            rf_metrics = _compute_cls_metrics(y_test, rf_preds, rf_probs)

    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = models_dir / "swat_pipeline.joblib"
    joblib.dump(
        {
            "dataset": "swat",
            "columns": common_cols,
            "scaler": scaler,
            "isolation_forest": iso,
            "random_forest": rf_model,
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
            "inference_ms_per_row": round(inf_ms, 4),
            "isolation_forest": iso_metrics,
            "random_forest": rf_metrics,
        },
    }
