import io
import json
import zipfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.config import runtime_policy, settings
from app.database import get_db
from app.ml.registry import (
    predict_visual_anomaly,
    sync_datasets_and_models,
    train_dataset_model,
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
    PolicyUpdateRequest,
    RiskAnalysisRequest,
    SensorSimRequest,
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
    return {
        "datasets": [
            {
                "dataset_id": d.dataset_id,
                "name": d.name,
                "category": d.category,
                "official_source": d.official_source,
                "path": d.path,
                "availability_status": d.availability_status,
                "num_samples": d.num_samples,
                "num_features": d.num_features,
                "categories": json.loads(d.categories_json or "[]"),
                "preprocessing_status": d.preprocessing_status,
                "training_status": d.training_status,
                "model_status": d.model_status,
                "evaluation_results": json.loads(d.evaluation_json or '{"status": "NOT EVALUATED"}'),
                "updated_at": d.updated_at.isoformat() if d.updated_at else None,
            }
            for d in rows
        ]
    }


@router.post("/datasets/scan")
def rescan_datasets(db: Session = Depends(get_db)):
    sync_datasets_and_models(db)
    return list_datasets(db)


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
    split: Optional[str] = Form(default="train/good"),
    db: Session = Depends(get_db),
):
    ds = db.query(DatasetMetadata).filter(DatasetMetadata.dataset_id == dataset_id).first()
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")

    target_root = Path(ds.path)
    target_root.mkdir(parents=True, exist_ok=True)
    raw = await file.read()
    filename = Path(file.filename or "upload.bin").name

    if filename.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            for member in zf.infolist():
                # Prevent zip-slip path traversal
                dest = (target_root / member.filename).resolve()
                if not str(dest).startswith(str(target_root.resolve())):
                    raise HTTPException(status_code=400, detail="Unsafe zip archive path.")
            zf.extractall(target_root)
    else:
        dest_dir = target_root
        if dataset_id in ("mvtec_ad", "visa", "mvtec_loco") and category:
            dest_dir = target_root / category / split
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / filename).write_bytes(raw)

    sync_datasets_and_models(db)
    return {"status": "UPLOADED", "dataset_id": dataset_id, "filename": filename}


@router.post("/datasets/{dataset_id}/train")
def train_dataset_endpoint(
    dataset_id: str,
    category: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    try:
        res = train_dataset_model(db, dataset_id, category=category)
        return {"status": "TRAINED", "dataset_id": dataset_id, **res}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}")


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
                "status": m.status,
                "metrics": json.loads(m.metrics_json or '{"status": "NOT EVALUATED"}'),
                "last_trained_at": m.last_trained_at.isoformat() if m.last_trained_at else None,
            }
            for m in rows
        ]
    }


@router.post("/inspection/predict")
async def predict_inspection(
    dataset_id: str = Form(default="mvtec_ad"),
    category: Optional[str] = Form(default=None),
    file: UploadFile = File(...),
):
    image_bytes = await file.read()
    try:
        res = predict_visual_anomaly(dataset_id, image_bytes, category=category)
        return res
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
