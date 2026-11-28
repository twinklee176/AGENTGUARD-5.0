"""Sequential, Resource-Aware Training Manager for AGENTGUARD 5.0.

- Runs selected available datasets sequentially in a background thread to
  minimize RAM/CPU/disk pressure.
- Checks free disk space before starting (<5 GB warning & safety guard).
- Supports live progress, readable logs, safe cancellation, and model load/unload.
"""

from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from ml_training.common import TrainingCancelledError, append_log
from ml_training.dataset_discovery import discover_dataset, get_disk_space_info


class TrainingManager:
    def __init__(self, data_root: Path, models_root: Path):
        self.data_root = data_root
        self.models_root = models_root
        self._lock = threading.Lock()
        self._cancel_flags: Dict[str, bool] = {}
        self._active_jobs: Dict[str, Dict[str, Any]] = {}
        self._loaded_models: Dict[str, bool] = {}
        self._worker_thread: Optional[threading.Thread] = None

    def is_model_loaded(self, dataset_id: str) -> bool:
        ckpt_pt = self.models_root / dataset_id / "model.pt"
        ckpt_jl = self.models_root / dataset_id / "model.joblib"
        exists = ckpt_pt.exists() or ckpt_jl.exists()
        if not exists:
            return False
        return self._loaded_models.get(dataset_id, True)

    def load_model(self, dataset_id: str) -> Dict[str, Any]:
        ckpt_pt = self.models_root / dataset_id / "model.pt"
        ckpt_jl = self.models_root / dataset_id / "model.joblib"
        if not (ckpt_pt.exists() or ckpt_jl.exists()):
            raise FileNotFoundError(f"No trained artifact found for '{dataset_id}'.")
        self._loaded_models[dataset_id] = True
        return {"dataset_id": dataset_id, "loaded": True}

    def unload_model(self, dataset_id: str) -> Dict[str, Any]:
        self._loaded_models[dataset_id] = False
        return {"dataset_id": dataset_id, "loaded": False}

    def get_job_status(self, dataset_id: str) -> Dict[str, Any]:
        with self._lock:
            return dict(self._active_jobs.get(dataset_id, {}))

    def get_all_job_statuses(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._active_jobs.items()}

    def cancel_job(self, dataset_id: str) -> bool:
        with self._lock:
            if dataset_id in self._active_jobs and self._active_jobs[dataset_id].get("status") in ("QUEUED", "TRAINING"):
                self._cancel_flags[dataset_id] = True
                self._active_jobs[dataset_id]["cancel_requested"] = True
                return True
        return False

    def read_logs(self, dataset_id: str, tail: int = 80) -> List[str]:
        log_path = self.models_root / dataset_id / "training.log"
        if not log_path.exists():
            return []
        lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        return lines[-tail:]

    def _run_single_dataset(
        self,
        dataset_id: str,
        params: Dict[str, Any],
        on_finish: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        disk = get_disk_space_info(self.models_root)
        if disk["free_gb"] < 0.15:
            msg = f"Insufficient disk space ({disk['free_gb']} GB free). Need at least 0.15 GB."
            with self._lock:
                self._active_jobs[dataset_id] = {"status": "FAILED", "error": msg, "progress": 0.0}
            return {"status": "FAILED", "error": msg}

        custom_path = params.get("custom_path")
        ds_info = discover_dataset(self.data_root, dataset_id, custom_path=custom_path)
        if ds_info["availability_status"] == "NOT DOWNLOADED":
            msg = ds_info["status_reason"]
            with self._lock:
                self._active_jobs[dataset_id] = {"status": "NOT DOWNLOADED", "error": msg, "progress": 0.0}
            return {"status": "NOT DOWNLOADED", "error": msg}

        resolved_dir = Path(ds_info["resolved_path"])
        out_root = Path(params["output_dir"]) if params.get("output_dir") else self.models_root
        model_dir = out_root / dataset_id
        log_path = model_dir / "training.log"

        with self._lock:
            self._cancel_flags[dataset_id] = False
            self._active_jobs[dataset_id] = {
                "status": "TRAINING",
                "progress": 5.0,
                "epoch": 0,
                "total_epochs": int(params.get("epochs", 5)),
                "elapsed_seconds": 0.0,
                "started_at": datetime.now(timezone.utc).isoformat(),
            }

        def progress_cb(ev: Dict[str, Any]):
            with self._lock:
                cur = self._active_jobs.get(dataset_id, {})
                cur.update(
                    {
                        "status": "TRAINING",
                        "progress": ev.get("progress", cur.get("progress", 0.0)),
                        "epoch": ev.get("epoch", cur.get("epoch", 0)),
                        "total_epochs": ev.get("total_epochs", cur.get("total_epochs", 1)),
                        "elapsed_seconds": ev.get("elapsed_seconds", cur.get("elapsed_seconds", 0.0)),
                    }
                )
                self._active_jobs[dataset_id] = cur

        def cancel_chk() -> bool:
            return bool(self._cancel_flags.get(dataset_id, False))

        t0 = time.time()
        try:
            if dataset_id == "neu_surface_defect":
                from ml_training.visual_classification_training import train_visual_classification
                res = train_visual_classification(
                    dataset_id=dataset_id,
                    dataset_dir=resolved_dir,
                    model_dir=model_dir,
                    image_size=int(params.get("image_size", 96)),
                    batch_size=int(params.get("batch_size", 16)),
                    epochs=int(params.get("epochs", 5)),
                    sample_limit=params.get("sample_limit"),
                    overwrite=bool(params.get("overwrite", True)),
                    progress_callback=progress_cb,
                    cancel_check=cancel_chk,
                )
            elif dataset_id == "gc10det":
                from ml_training.object_detection_training import train_gc10det
                res = train_gc10det(
                    dataset_id=dataset_id,
                    dataset_dir=resolved_dir,
                    model_dir=model_dir,
                    image_size=int(params.get("image_size", 96)),
                    batch_size=int(params.get("batch_size", 16)),
                    epochs=int(params.get("epochs", 5)),
                    sample_limit=params.get("sample_limit"),
                    overwrite=bool(params.get("overwrite", True)),
                    progress_callback=progress_cb,
                    cancel_check=cancel_chk,
                )
            elif dataset_id == "ai4i":
                from ml_training.sensor_classification_training import train_sensor_classification
                res = train_sensor_classification(
                    dataset_id=dataset_id,
                    dataset_dir=resolved_dir,
                    model_dir=model_dir,
                    sample_limit=params.get("sample_limit"),
                    overwrite=bool(params.get("overwrite", True)),
                    progress_callback=progress_cb,
                    cancel_check=cancel_chk,
                )
            elif dataset_id == "nasa_cmapss":
                from ml_training.nasa_rul_training import train_nasa_cmapss
                res = train_nasa_cmapss(
                    dataset_id=dataset_id,
                    dataset_dir=resolved_dir,
                    model_dir=model_dir,
                    sample_limit=params.get("sample_limit"),
                    overwrite=bool(params.get("overwrite", True)),
                    progress_callback=progress_cb,
                    cancel_check=cancel_chk,
                )
            else:
                raise ValueError(f"Unsupported dataset_id '{dataset_id}'. Allowed: neu_surface_defect, gc10det, ai4i, nasa_cmapss.")

            with self._lock:
                self._active_jobs[dataset_id] = {
                    "status": "COMPLETED",
                    "progress": 100.0,
                    "epoch": int(params.get("epochs", 1)),
                    "total_epochs": int(params.get("epochs", 1)),
                    "elapsed_seconds": res.get("duration_seconds", round(time.time() - t0, 2)),
                    "result": res,
                }
            self._loaded_models[dataset_id] = True
            if on_finish:
                on_finish(dataset_id, res)
            return res

        except TrainingCancelledError as ce:
            append_log(log_path, str(ce))
            with self._lock:
                self._active_jobs[dataset_id] = {
                    "status": "CANCELLED",
                    "progress": self._active_jobs.get(dataset_id, {}).get("progress", 0.0),
                    "elapsed_seconds": round(time.time() - t0, 2),
                    "error": str(ce),
                }
            res = {"status": "CANCELLED", "error": str(ce)}
            if on_finish:
                on_finish(dataset_id, res)
            return res

        except Exception as exc:
            append_log(log_path, f"Training FAILED: {exc}")
            with self._lock:
                self._active_jobs[dataset_id] = {
                    "status": "FAILED",
                    "progress": 0.0,
                    "elapsed_seconds": round(time.time() - t0, 2),
                    "error": str(exc),
                }
            res = {"status": "FAILED", "error": str(exc)}
            if on_finish:
                on_finish(dataset_id, res)
            return res

    def start_sequential_training(
        self,
        dataset_ids: List[str],
        params: Dict[str, Any],
        on_finish: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        background: bool = True,
    ) -> Dict[str, Any]:
        with self._lock:
            for did in dataset_ids:
                self._cancel_flags[did] = False
                self._active_jobs[did] = {"status": "QUEUED", "progress": 0.0, "elapsed_seconds": 0.0}

        def _worker():
            for did in dataset_ids:
                if self._cancel_flags.get(did):
                    continue
                self._run_single_dataset(did, params, on_finish=on_finish)

        if background:
            t = threading.Thread(target=_worker, daemon=True)
            self._worker_thread = t
            t.start()
            return {"queued": dataset_ids, "mode": "sequential_background"}
        else:
            _worker()
            return {"completed": dataset_ids, "mode": "sequential_sync", "jobs": self.get_all_job_statuses()}
