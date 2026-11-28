import io
import json
import zipfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.config import runtime_policy, settings
from app.database import get_db
from app.ml.registry import (
    evaluate_saved_model,
    get_consolidated_report,
    get_disk_status,
    get_training_manager,
    load_unload_model,
    predict_predictive_maintenance,
    predict_visual_anomaly,
    start_training_jobs,
    sync_datasets_and_models,
)
from app.models.db_models import (
    Agent,
    AgentCredential,
    AuditLog,
    Command,
    DatasetMetadata,
    HumanApproval,
    Machine,
    MachinePermission,
    ModelMetadata,
    RiskAssessment,
    SecurityEvent,
    SensorReading,
)
from app.schemas.schemas import (
    AgentAuthRequest,
    AgentAuthResponse,
    ApprovalActionRequest,
    AttackSimRequest,
    CommandRequest,
    DatasetPathUpdateRequest,
    MachineLimitsUpdateRequest,
    MaintenancePredictRequest,
    PolicyUpdateRequest,
    RiskAnalysisRequest,
    SensorSimRequest,
    TrainDatasetsRequest,
    WhatIfRequest,
)
from app.security.auth import authenticate_agent, rate_limiter, replay_protector, verify_operator_token
from app.security.gateway import process_command_request, resolve_human_approval
from app.security.prompt_guard import inspect_agent_instruction
from app.security.risk_engine import compute_cyber_physical_risk, simulate_what_if
from app.services.ws_manager import ws_manager
from app.simulation.attacks import (
    ATTACK_CATALOG,
    run_attack_scenario,
    run_hackathon_demo_sequence,
)
from app.simulation.factory import (
    get_sim_mode,
    reset_factory_defaults,
    trigger_sensor_condition,
)

router = APIRouter(prefix="/api", tags=["AGENTGUARD 5.0"])


@router.get("/status")
def get_system_status(db: Session = Depends(get_db)):
    agents = db.query(Agent).all()
    machines = db.query(Machine).all()
    total_commands = db.query(Command).count()
    threats_detected = (
        db.query(SecurityEvent)
        .filter(SecurityEvent.decision.in_(["BLOCK", "ALERT"]))
        .count()
    )
    blocked_commands = (
        db.query(Command).filter(Command.decision == "BLOCK").count()
    )
    pending_approvals = (
        db.query(HumanApproval).filter(HumanApproval.status == "PENDING").count()
    )
    healthy_machines = sum(1 for m in machines if m.operating_condition == "NORMAL")
    avg_health = round(
        sum(max(0.0, 100.0 - m.anomaly_score * 100.0) for m in machines)
        / max(len(machines), 1),
        1,
    )
    return {
        "system": settings.APP_NAME,
        "tagline": settings.TAGLINE,
        "status": "OPERATIONAL",
        "simulation_notice": "All factory machines, sensors, and AI agents are simulated prototype entities.",
        "metrics": {
            "active_agents": sum(1 for a in agents if a.status == "ACTIVE"),
            "total_agents": len(agents),
            "connected_machines": len(machines),
            "healthy_machines": healthy_machines,
            "machine_health_pct": avg_health,
            "total_requests": total_commands,
            "threats_detected": threats_detected,
            "blocked_commands": blocked_commands,
            "pending_approvals": pending_approvals,
        },
    }


@router.get("/agents")
def list_agents(db: Session = Depends(get_db)):
    agents = db.query(Agent).order_by(Agent.agent_id).all()
    result = []
    for a in agents:
        perms = (
            db.query(MachinePermission)
            .filter(MachinePermission.agent_id == a.agent_id)
            .all()
        )
        cred = (
            db.query(AgentCredential)
            .filter(AgentCredential.agent_id == a.agent_id, AgentCredential.is_active == True)  # noqa: E712
            .first()
        )
        recent_cmds = (
            db.query(Command)
            .filter(Command.agent_id == a.agent_id)
            .order_by(desc(Command.created_at))
            .limit(5)
            .all()
        )
        result.append(
            {
                "agent_id": a.agent_id,
                "name": a.name,
                "role": a.role,
                "status": a.status,
                "behavior_risk_score": a.behavior_risk_score,
                "current_activity": a.current_activity,
                "authentication_status": "KEY_VERIFIED_ACTIVE" if cred else "NO_KEY",
                "key_prefix": cred.key_prefix if cred else None,
                "last_authenticated_at": cred.last_used_at.isoformat() if (cred and cred.last_used_at) else None,
                "authorized_machines": [p.machine_id for p in perms],
                "permissions": {
                    p.machine_id: json.loads(p.allowed_operations_json or "[]")
                    for p in perms
                },
                "recent_requests": [
                    {
                        "command_id": c.command_id,
                        "machine_id": c.machine_id,
                        "operation": c.operation,
                        "decision": c.decision,
                        "risk_score": c.risk_score,
                        "status": c.status,
                        "created_at": c.created_at.isoformat(),
                    }
                    for c in recent_cmds
                ],
            }
        )
    return {"agents": result}


@router.post("/agents/authenticate", response_model=AgentAuthResponse)
def authenticate_agent_endpoint(req: AgentAuthRequest, db: Session = Depends(get_db)):
    ok, agent, msg = authenticate_agent(db, req.agent_id, req.api_key)
    db.commit()
    if not ok:
        raise HTTPException(status_code=401, detail=msg)
    return AgentAuthResponse(
        authenticated=True,
        agent_id=agent.agent_id,
        name=agent.name,
        role=agent.role,
        message=msg,
    )


@router.get("/machines")
def list_machines(db: Session = Depends(get_db)):
    machines = db.query(Machine).order_by(Machine.machine_id).all()
    return {
        "policy_notice": "Operating limits shown are configurable simulation policies, not real industrial safety limits.",
        "machines": [
            {
                "machine_id": m.machine_id,
                "name": m.name,
                "machine_type": m.machine_type,
                "status": m.status,
                "temperature": m.temperature,
                "pressure": m.pressure,
                "vibration": m.vibration,
                "operating_condition": m.operating_condition,
                "temp_limit": m.temp_limit,
                "pressure_limit": m.pressure_limit,
                "vibration_limit": m.vibration_limit,
                "current_requested_operation": m.current_requested_operation,
                "is_tampered": m.is_tampered,
                "anomaly_score": m.anomaly_score,
                "sim_mode": get_sim_mode(m.machine_id),
                "updated_at": m.updated_at.isoformat() if m.updated_at else None,
            }
            for m in machines
        ],
    }


@router.put("/machines/{machine_id}/limits")
def update_machine_limits(
    machine_id: str, req: MachineLimitsUpdateRequest, db: Session = Depends(get_db)
):
    machine = db.query(Machine).filter(Machine.machine_id == machine_id).first()
    if not machine:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found.")
    if req.temp_limit is not None:
        machine.temp_limit = req.temp_limit
    if req.pressure_limit is not None:
        machine.pressure_limit = req.pressure_limit
    if req.vibration_limit is not None:
        machine.vibration_limit = req.vibration_limit
    db.commit()
    return {"status": "UPDATED", "machine_id": machine_id}


@router.get("/sensors")
def get_sensors(
    machine_id: Optional[str] = Query(default=None),
    limit: int = Query(default=60, ge=1, le=500),
    db: Session = Depends(get_db),
):
    q = db.query(SensorReading)
    if machine_id:
        q = q.filter(SensorReading.machine_id == machine_id)
    rows = q.order_by(desc(SensorReading.timestamp)).limit(limit).all()
    rows.reverse()
    return {
        "readings": [
            {
                "id": r.id,
                "machine_id": r.machine_id,
                "timestamp": r.timestamp.isoformat(),
                "temperature": r.temperature,
                "pressure": r.pressure,
                "vibration": r.vibration,
                "anomaly_score": r.anomaly_score,
                "is_anomalous": r.is_anomalous,
                "is_tampered": r.is_tampered,
                "source": r.source,
            }
            for r in rows
        ]
    }


@router.post("/sensors/simulate")
async def simulate_sensor_endpoint(req: SensorSimRequest, db: Session = Depends(get_db)):
    try:
        res = trigger_sensor_condition(
            db,
            machine_id=req.machine_id,
            mode=req.mode,
            temperature=req.temperature,
            pressure=req.pressure,
            vibration=req.vibration,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    await ws_manager.broadcast("sensor_alert", res)
    return res


@router.post("/command")
async def submit_command(req: CommandRequest, db: Session = Depends(get_db)):
    res = process_command_request(db, req)
    await ws_manager.broadcast("gateway_decision", res)
    return res


@router.get("/threats")
def list_threats(limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db)):
    events = (
        db.query(SecurityEvent)
        .order_by(desc(SecurityEvent.created_at))
        .limit(limit)
        .all()
    )
    return {
        "threats": [
            {
                "event_id": e.event_id,
                "event_type": e.event_type,
                "category": e.category,
                "severity": e.severity,
                "agent_id": e.agent_id,
                "machine_id": e.machine_id,
                "command_id": e.command_id,
                "title": e.title,
                "description": e.description,
                "evidence": json.loads(e.evidence_json or "[]"),
                "risk_score": e.risk_score,
                "decision": e.decision,
                "is_simulated": e.is_simulated,
                "detection_source": e.detection_source,
                "created_at": e.created_at.isoformat(),
            }
            for e in events
        ]
    }


@router.get("/approvals")
def list_approvals(db: Session = Depends(get_db)):
    rows = (
        db.query(HumanApproval)
        .order_by(desc(HumanApproval.created_at))
        .limit(100)
        .all()
    )
    return {
        "approvals": [
            {
                "id": a.id,
                "command_id": a.command_id,
                "agent_id": a.agent_id,
                "machine_id": a.machine_id,
                "operation": a.operation,
                "parameters": json.loads(a.parameters_json or "{}"),
                "machine_snapshot": json.loads(a.machine_snapshot_json or "{}"),
                "risk_score": a.risk_score,
                "evidence": json.loads(a.evidence_json or "[]"),
                "status": a.status,
                "operator_id": a.operator_id,
                "decision_reason": a.decision_reason,
                "created_at": a.created_at.isoformat(),
                "resolved_at": a.resolved_at.isoformat() if a.resolved_at else None,
            }
            for a in rows
        ]
    }


@router.post("/approvals/{approval_id}/approve")
async def approve_command(
    approval_id: int, req: ApprovalActionRequest, db: Session = Depends(get_db)
):
    try:
        res = resolve_human_approval(
            db,
            approval_id=approval_id,
            approve=True,
            operator_id=req.operator_id,
            operator_token=req.operator_token,
            reason=req.reason,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    await ws_manager.broadcast("approval_resolved", res)
    return res


@router.post("/approvals/{approval_id}/reject")
async def reject_command(
    approval_id: int, req: ApprovalActionRequest, db: Session = Depends(get_db)
):
    try:
        res = resolve_human_approval(
            db,
            approval_id=approval_id,
            approve=False,
            operator_id=req.operator_id,
            operator_token=req.operator_token,
            reason=req.reason,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    await ws_manager.broadcast("approval_resolved", res)
    return res


@router.get("/logs")
def get_audit_logs(
    agent_id: Optional[str] = Query(default=None),
    machine_id: Optional[str] = Query(default=None),
    decision: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=150, ge=1, le=500),
    db: Session = Depends(get_db),
):
    q = db.query(AuditLog)
    if agent_id:
        q = q.filter(AuditLog.agent_id == agent_id)
    if machine_id:
        q = q.filter(AuditLog.machine_id == machine_id)
    if decision:
        q = q.filter(AuditLog.decision == decision)
    rows = q.order_by(desc(AuditLog.timestamp)).limit(limit).all()

    logs = []
    for r in rows:
        ev = json.loads(r.evidence_json or "[]")
        item = {
            "id": r.id,
            "timestamp": r.timestamp.isoformat(),
            "event_id": r.event_id,
            "agent_id": r.agent_id,
            "machine_id": r.machine_id,
            "operation": r.operation,
            "risk_score": r.risk_score,
            "decision": r.decision,
            "evidence": ev,
            "operator_id": r.operator_id,
            "approval_status": r.approval_status,
            "details": r.details,
        }
        if search:
            blob = json.dumps(item).lower()
            if search.lower() not in blob:
                continue
        logs.append(item)
    return {"logs": logs}


@router.get("/attacks/catalog")
def get_attack_catalog():
    return {"scenarios": ATTACK_CATALOG}


@router.post("/attacks/simulate")
async def simulate_attack(req: AttackSimRequest, db: Session = Depends(get_db)):
    try:
        res = run_attack_scenario(
            db,
            scenario=req.scenario,
            agent_id=req.agent_id,
            machine_id=req.machine_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    await ws_manager.broadcast("attack_simulated", res)
    return res


@router.post("/demo/run")
async def run_demo_endpoint(db: Session = Depends(get_db)):
    res = run_hackathon_demo_sequence(db, operator_token=settings.OPERATOR_TOKEN)
    await ws_manager.broadcast("demo_completed", {"steps_executed": res["steps_executed"]})
    return res


@router.post("/factory/reset")
async def reset_factory_endpoint(db: Session = Depends(get_db)):
    reset_factory_defaults(db)
    rate_limiter.reset()
    replay_protector.reset()
    for a in db.query(Agent).all():
        a.behavior_risk_score = 5.0
        a.current_activity = "Idle monitoring"
    db.commit()
    await ws_manager.broadcast("factory_reset", {"status": "RESET"})
    return {"status": "FACTORY_RESET"}


@router.post("/risk/analyze")
def analyze_risk(req: RiskAnalysisRequest, db: Session = Depends(get_db)):
    agent = db.query(Agent).filter(Agent.agent_id == req.agent_id).first()
    machine = db.query(Machine).filter(Machine.machine_id == req.machine_id).first()
    if not machine:
        raise HTTPException(status_code=404, detail=f"Machine '{req.machine_id}' not found.")

    perm = (
        db.query(MachinePermission)
        .filter(
            MachinePermission.agent_id == req.agent_id,
            MachinePermission.machine_id == req.machine_id,
        )
        .first()
    )
    auth_m = perm is not None
    auth_o = bool(perm and req.operation in json.loads(perm.allowed_operations_json or "[]"))
    pg = inspect_agent_instruction(req.prompt_context, None, req.operation, req.parameters)

    return compute_cyber_physical_risk(
        authenticated=agent is not None,
        authorized_machine=auth_m,
        authorized_operation=auth_o,
        replay_valid=True,
        rate_ok=True,
        prompt_guard_result=pg,
        agent=agent,
        machine=machine,
        operation=req.operation,
        parameters=req.parameters,
    )


@router.post("/simulation/what-if")
def what_if_endpoint(req: WhatIfRequest, db: Session = Depends(get_db)):
    agent = db.query(Agent).filter(Agent.agent_id == req.agent_id).first()
    machine = db.query(Machine).filter(Machine.machine_id == req.machine_id).first()
    if not machine:
        raise HTTPException(status_code=404, detail=f"Machine '{req.machine_id}' not found.")

    perm = (
        db.query(MachinePermission)
        .filter(
            MachinePermission.agent_id == req.agent_id,
            MachinePermission.machine_id == req.machine_id,
        )
        .first()
    )
    auth_m = perm is not None
    auth_o = bool(perm and req.operation in json.loads(perm.allowed_operations_json or "[]"))

    return simulate_what_if(
        agent=agent,
        authorized_machine=auth_m,
        authorized_operation=auth_o,
        machine=machine,
        operation=req.operation,
        parameters=req.parameters,
    )


@router.get("/datasets")
def list_datasets(db: Session = Depends(get_db)):
    sync_datasets_and_models(db)
    rows = db.query(DatasetMetadata).order_by(DatasetMetadata.dataset_id).all()
    models_by_ds = {m.dataset_id: m for m in db.query(ModelMetadata).all()}
    tm = get_training_manager()
    jobs = tm.get_all_job_statuses()
    disk = get_disk_status()

    return {
        "disk_space": disk,
        "datasets": [
            {
                "dataset_id": d.dataset_id,
                "name": d.name,
                "dataset_type": d.dataset_type,
                "category": d.category,
                "official_source": d.official_source,
                "path": d.path,
                "resolved_path": d.resolved_path,
                "availability_status": d.availability_status,
                "status_reason": d.status_reason,
                "next_action": d.next_action,
                "size_mb": d.size_mb,
                "num_samples": d.num_samples,
                "num_classes": d.num_classes,
                "class_distribution": json.loads(d.class_distribution_json or "{}"),
                "num_features": d.num_features,
                "train_count": d.train_count,
                "val_count": d.val_count,
                "test_count": d.test_count,
                "annotations_available": d.annotations_available,
                "annotation_detail": d.annotation_detail,
                "categories": json.loads(d.categories_json or "[]"),
                "preprocessing_status": d.preprocessing_status,
                "selected_model": d.selected_model,
                "training_status": d.training_status,
                "model_status": d.model_status,
                "is_sampled": d.is_sampled,
                "evaluation_results": json.loads(d.evaluation_json or '{"status": "NOT EVALUATED"}'),
                "job_status": jobs.get(d.dataset_id, {}),
                "model_version": models_by_ds[d.dataset_id].version if d.dataset_id in models_by_ds else None,
                "artifact_path": models_by_ds[d.dataset_id].artifact_path if d.dataset_id in models_by_ds else None,
                "is_loaded": models_by_ds[d.dataset_id].is_loaded if d.dataset_id in models_by_ds else False,
                "last_trained_at": (
                    models_by_ds[d.dataset_id].last_trained_at.isoformat()
                    if d.dataset_id in models_by_ds and models_by_ds[d.dataset_id].last_trained_at
                    else None
                ),
                "updated_at": d.updated_at.isoformat() if d.updated_at else None,
            }
            for d in rows
        ],
    }


@router.post("/datasets/scan")
@router.post("/datasets/refresh")
def rescan_datasets(db: Session = Depends(get_db)):
    return list_datasets(db)


@router.get("/datasets/disk-space")
def dataset_disk_space():
    return get_disk_status()


@router.put("/datasets/{dataset_id}/path")
def update_dataset_path(
    dataset_id: str, req: DatasetPathUpdateRequest, db: Session = Depends(get_db)
):
    ds = db.query(DatasetMetadata).filter(DatasetMetadata.dataset_id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    ds.path = str(Path(req.path).resolve())
    db.commit()
    sync_datasets_and_models(db)
    return {"status": "UPDATED", "dataset_id": dataset_id, "path": ds.path}


@router.post("/datasets/{dataset_id}/upload")
async def upload_dataset_files(
    dataset_id: str,
    file: UploadFile = File(...),
    category: Optional[str] = Form(default=None),
    split: Optional[str] = Form(default="train"),
    db: Session = Depends(get_db),
):
    ds = db.query(DatasetMetadata).filter(DatasetMetadata.dataset_id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")

    disk = get_disk_status()
    raw = await file.read()
    needed_mb = (len(raw) * 3) / (1024 ** 2)
    if disk["free_gb"] * 1024 < needed_mb + 100:
        raise HTTPException(
            status_code=400,
            detail=f"Insufficient disk space ({disk['free_gb']} GB free) for upload/extraction.",
        )

    target_root = Path(ds.path)
    target_root.mkdir(parents=True, exist_ok=True)
    filename = Path(file.filename or "upload.bin").name

    if filename.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            for member in zf.infolist():
                dest = (target_root / member.filename).resolve()
                if not str(dest).startswith(str(target_root.resolve())):
                    raise HTTPException(status_code=400, detail="Unsafe zip archive path.")
            zf.extractall(target_root)
    else:
        dest_dir = target_root / category / split if category else target_root
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / filename).write_bytes(raw)

    sync_datasets_and_models(db)
    return {"status": "UPLOADED", "dataset_id": dataset_id, "filename": filename}


@router.post("/datasets/train")
def train_multiple_datasets(req: TrainDatasetsRequest):
    return start_training_jobs(
        req.dataset_ids,
        {
            "sample_limit": req.sample_limit,
            "image_size": req.image_size,
            "batch_size": req.batch_size,
            "epochs": req.epochs,
            "output_dir": req.output_dir,
            "overwrite": req.overwrite,
        },
        background=req.background,
    )


@router.post("/datasets/{dataset_id}/train")
def train_dataset_endpoint(
    dataset_id: str,
    sample_limit: Optional[int] = Query(default=None),
    image_size: int = Query(default=96),
    batch_size: int = Query(default=16),
    epochs: int = Query(default=5),
    background: bool = Query(default=True),
    db: Session = Depends(get_db),
):
    ds = db.query(DatasetMetadata).filter(DatasetMetadata.dataset_id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return start_training_jobs(
        [dataset_id],
        {
            "sample_limit": sample_limit,
            "image_size": image_size,
            "batch_size": batch_size,
            "epochs": epochs,
            "overwrite": True,
        },
        background=background,
    )


@router.post("/datasets/{dataset_id}/cancel")
def cancel_dataset_training(dataset_id: str):
    tm = get_training_manager()
    cancelled = tm.cancel_job(dataset_id)
    return {"dataset_id": dataset_id, "cancel_requested": cancelled}


@router.get("/datasets/{dataset_id}/logs")
def get_dataset_training_logs(dataset_id: str, tail: int = Query(default=80, ge=1, le=500)):
    tm = get_training_manager()
    return {
        "dataset_id": dataset_id,
        "job_status": tm.get_job_status(dataset_id),
        "lines": tm.read_logs(dataset_id, tail=tail),
    }


@router.get("/datasets/{dataset_id}/plot/{plot_name}")
def get_dataset_plot(dataset_id: str, plot_name: str):
    allowed = {"confusion_matrix.png", "feature_importance.png", "sensor_importance.png"}
    if plot_name not in allowed:
        raise HTTPException(status_code=400, detail="Invalid plot name.")
    p = settings.MODELS_DIR / dataset_id / plot_name
    if not p.exists():
        raise HTTPException(status_code=404, detail="Plot not generated yet.")
    return FileResponse(str(p), media_type="image/png")


@router.get("/models")
def list_models(db: Session = Depends(get_db)):
    sync_datasets_and_models(db)
    rows = db.query(ModelMetadata).order_by(ModelMetadata.model_id).all()
    return {
        "models": [
            {
                "model_id": m.model_id,
                "dataset_id": m.dataset_id,
                "name": m.name,
                "algorithm": m.algorithm,
                "version": m.version,
                "artifact_path": m.artifact_path,
                "confusion_matrix_path": m.confusion_matrix_path,
                "status": m.status,
                "is_loaded": m.is_loaded,
                "is_sampled": m.is_sampled,
                "duration_seconds": m.duration_seconds,
                "metrics": json.loads(m.metrics_json or '{"status": "NOT EVALUATED"}'),
                "last_trained_at": m.last_trained_at.isoformat() if m.last_trained_at else None,
            }
            for m in rows
        ]
    }


@router.post("/models/{dataset_id}/evaluate")
def evaluate_model_endpoint(dataset_id: str, db: Session = Depends(get_db)):
    return evaluate_saved_model(db, dataset_id)


@router.post("/models/{dataset_id}/load")
def load_model_endpoint(dataset_id: str, db: Session = Depends(get_db)):
    try:
        return load_unload_model(db, dataset_id, load=True)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/models/{dataset_id}/unload")
def unload_model_endpoint(dataset_id: str, db: Session = Depends(get_db)):
    return load_unload_model(db, dataset_id, load=False)


@router.get("/reports/training")
def consolidated_training_report():
    return get_consolidated_report()


@router.post("/inspection/predict")
async def predict_inspection(
    dataset_id: str = Form(default="neu_surface_defect"),
    category: Optional[str] = Form(default=None),
    file: UploadFile = File(...),
):
    image_bytes = await file.read()
    try:
        res = predict_visual_anomaly(dataset_id, image_bytes, category=category)
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/maintenance/predict")
def predict_maintenance(req: MaintenancePredictRequest):
    try:
        return predict_predictive_maintenance(req.dataset_id, req.sensor_data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/policy")
def get_policy():
    return {
        "policy": runtime_policy.model_dump(),
        "notice": "Configurable simulation policies for AGENTGUARD 5.0 prototype.",
    }


@router.put("/policy")
def update_policy(req: PolicyUpdateRequest):
    if req.allow_threshold is not None:
        runtime_policy.allow_threshold = req.allow_threshold
    if req.block_threshold is not None:
        runtime_policy.block_threshold = req.block_threshold
    if req.replay_window_seconds is not None:
        runtime_policy.replay_window_seconds = req.replay_window_seconds
    if req.rate_limit_max_commands is not None:
        runtime_policy.rate_limit_max_commands = req.rate_limit_max_commands
    if req.rate_limit_window_seconds is not None:
        runtime_policy.rate_limit_window_seconds = req.rate_limit_window_seconds
    if req.weights:
        for k, v in req.weights.items():
            if hasattr(runtime_policy.weights, k):
                setattr(runtime_policy.weights, k, float(v))
    return {"status": "UPDATED", "policy": runtime_policy.model_dump()}
