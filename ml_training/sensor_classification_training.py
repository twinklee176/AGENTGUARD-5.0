"""Sensor & Predictive-Maintenance Classification Pipeline.

Used separately for:
- Dataset 7: AI4I 2020 Predictive Maintenance Dataset (ai4i)
- Dataset 9: Machine Failure Prediction Dataset (machine_failure_prediction)

Enforces strict target-leakage prevention, train-only preprocessing fit,
stratified splits, and explainable feature-importance contributions.
"""

from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_training.common import (
    CancelCheck,
    ProgressCallback,
    TrainingCancelledError,
    append_log,
    atomic_save_joblib,
    atomic_write_json,
    next_model_version,
    save_bar_plot_png,
    save_confusion_matrix_png,
    write_training_history_csv,
)


LEAKAGE_AND_ID_COLS = {
    "udi",
    "product id",
    "product_id",
    "id",
    "timestamp",
    "twf",
    "hdf",
    "pwf",
    "osf",
    "rnf",
}


def _detect_target_column(df: pd.DataFrame) -> str:
    candidates = ["Machine failure", "machine failure", "failure", "Failure", "Target", "target", "fail", "label"]
    for c in candidates:
        if c in df.columns:
            return c
    # Fallback: last binary integer column
    for c in reversed(df.columns.tolist()):
        if df[c].dropna().nunique() == 2:
            return c
    raise ValueError(f"Could not detect binary target column in CSV columns: {df.columns.tolist()}")


def train_sensor_classification(
    dataset_id: str,
    dataset_dir: Path,
    model_dir: Path,
    *,
    sample_limit: Optional[int] = None,
    seed: int = 42,
    overwrite: bool = True,
    progress_callback: ProgressCallback = None,
    cancel_check: CancelCheck = None,
    **_kwargs,
) -> Dict[str, Any]:
    t0 = time.time()
    model_dir.mkdir(parents=True, exist_ok=True)
    log_path = model_dir / "training.log"
    append_log(log_path, f"Starting sensor classification training for '{dataset_id}' from '{dataset_dir}'.")

    csvs = sorted([p for p in dataset_dir.rglob("*.csv") if p.is_file()])
    if not csvs:
        raise ValueError(f"No CSV files found in '{dataset_dir}'.")

    df = pd.read_csv(csvs[0])
    if sample_limit and sample_limit > 0 and len(df) > sample_limit:
        df = df.sample(n=sample_limit, random_state=seed).reset_index(drop=True)

    target_col = _detect_target_column(df)
    drop_cols = [c for c in df.columns if c.strip().lower() in LEAKAGE_AND_ID_COLS and c != target_col]
    feature_cols = [c for c in df.columns if c != target_col and c not in drop_cols]

    X = df[feature_cols].copy()
    y = df[target_col].astype(int).values

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, tmp_idx = next(sss1.split(X, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    v_rel, te_rel = next(sss2.split(X.iloc[tmp_idx], y[tmp_idx]))
    val_idx = tmp_idx[v_rel]
    te_idx = tmp_idx[te_rel]

    X_train, y_train = X.iloc[tr_idx], y[tr_idx]
    X_val, y_val = X.iloc[val_idx], y[val_idx]
    X_test, y_test = X.iloc[te_idx], y[te_idx]

    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols))
    pre = ColumnTransformer(transformers=transformers, remainder="drop")

    candidates: Dict[str, Any] = {
        "RandomForest": RandomForestClassifier(n_estimators=120, random_state=seed, class_weight="balanced", n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=seed, max_iter=120),
    }
    if importlib.util.find_spec("xgboost") is not None:
        from xgboost import XGBClassifier
        candidates["XGBoost"] = XGBClassifier(n_estimators=120, random_state=seed, eval_metric="logloss")

    results_by_model: Dict[str, Dict[str, Any]] = {}
    best_name = None
    best_f1 = -1.0
    best_pipe = None
    history_rows = []

    for idx, (mname, clf) in enumerate(candidates.items(), start=1):
        if cancel_check and cancel_check():
            raise TrainingCancelledError("Training cancelled by user.")
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        val_f1 = float(f1_score(y_val, val_pred, zero_division=0))
        results_by_model[mname] = {"val_f1": round(val_f1, 4)}
        history_rows.append({"step": idx, "model": mname, "val_f1": round(val_f1, 4), "elapsed_seconds": round(time.time() - t0, 2)})
        if val_f1 >= best_f1:
            best_f1 = val_f1
            best_name = mname
            best_pipe = pipe
        if progress_callback:
            progress_callback({"dataset_id": dataset_id, "epoch": idx, "total_epochs": len(candidates), "progress": round((idx / len(candidates)) * 85.0, 1)})

    test_pred = best_pipe.predict(X_test)
    test_probs = best_pipe.predict_proba(X_test)[:, 1] if hasattr(best_pipe, "predict_proba") else test_pred.astype(float)
    cm = confusion_matrix(y_test, test_pred, labels=[0, 1]).tolist()

    # Extract feature importances when available (or fit RF importance fallback)
    feat_imp: Dict[str, float] = {}
    try:
        feature_names_out = best_pipe.named_steps["pre"].get_feature_names_out().tolist()
        clf_step = best_pipe.named_steps["clf"]
        if hasattr(clf_step, "feature_importances_"):
            importances = clf_step.feature_importances_
        else:
            rf_ref = candidates["RandomForest"]
            importances = getattr(rf_ref, "feature_importances_", np.zeros(len(feature_names_out)))
        for fn, imp in sorted(zip(feature_names_out, importances), key=lambda x: x[1], reverse=True)[:15]:
            feat_imp[str(fn)] = round(float(imp), 4)
    except Exception:
        pass

    metrics = {
        "best_model": best_name,
        "accuracy": round(float(accuracy_score(y_test, test_pred)), 4),
        "precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4) if len(set(y_test)) == 2 else None,
        "confusion_matrix": cm,
        "feature_importance": feat_imp,
        "candidates": results_by_model,
        "dropped_leakage_columns": drop_cols,
    }

    duration = round(time.time() - t0, 2)
    version = next_model_version(model_dir, overwrite=overwrite)
    ckpt_path = model_dir / "model.joblib"
    atomic_save_joblib({"pipeline": best_pipe, "feature_columns": feature_cols, "target_col": target_col, "feature_importance": feat_imp, "version": version}, ckpt_path)
    save_confusion_matrix_png(cm, ["Normal (0)", "Failure (1)"], model_dir / "confusion_matrix.png", title=f"{dataset_id} Confusion Matrix")
    if feat_imp:
        save_bar_plot_png(list(feat_imp.keys()), list(feat_imp.values()), model_dir / "feature_importance.png", title=f"{dataset_id} Feature Importance", xlabel="Importance")
    write_training_history_csv(model_dir / "training_history.csv", history_rows)
    atomic_write_json(model_dir / "training_config.json", {"dataset_id": dataset_id, "dropped_leakage_columns": drop_cols, "sample_limit": sample_limit})
    atomic_write_json(model_dir / "dataset_metadata.json", {"dataset_id": dataset_id, "train_count": len(X_train), "val_count": len(X_val), "test_count": len(X_test), "num_features": len(feature_cols)})
    atomic_write_json(model_dir / "feature_columns.json", feature_cols)
    atomic_write_json(model_dir / "evaluation_results.json", {"dataset_id": dataset_id, "task": "sensor_classification", "metrics": metrics, "duration_seconds": duration})
    atomic_write_json(model_dir / "model_metadata.json", {"model_id": f"model_{dataset_id}", "dataset_id": dataset_id, "name": f"{dataset_id} Predictive Classifier", "algorithm": best_name, "version": version, "artifact_path": str(ckpt_path), "status": "COMPLETED", "last_trained_at": datetime.now(timezone.utc).isoformat()})
    append_log(log_path, f"{dataset_id} training COMPLETED in {duration}s. Best={best_name}, F1={metrics['f1_score']}.")
    return {"status": "COMPLETED", "artifact_path": str(ckpt_path), "version": version, "duration_seconds": duration, "metrics": metrics}


def predict_sensor_failure(sensor_row: Dict[str, Any], model_dir: Path) -> Dict[str, Any]:
    ckpt_path = model_dir / "model.joblib"
    if not ckpt_path.exists():
        return {"model_available": False, "status": "NOT EVALUATED", "message": "Sensor model not trained yet."}
    bundle = joblib.load(ckpt_path)
    pipe = bundle["pipeline"]
    cols = bundle["feature_columns"]
    row_df = pd.DataFrame([{c: sensor_row.get(c, np.nan) for c in cols}])
    prob = float(pipe.predict_proba(row_df)[0][1]) if hasattr(pipe, "predict_proba") else float(pipe.predict(row_df)[0])
    return {
        "model_available": True,
        "status": "EVALUATED",
        "failure_probability": round(prob, 4),
        "predicted_failure": prob >= 0.5,
        "top_contributing_features": bundle.get("feature_importance", {}),
        "model_version": bundle.get("version", "v1.0.0"),
    }
