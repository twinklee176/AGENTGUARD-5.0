"""Centralized AGENTGUARD 5.0 Security Gateway.

Every machine-control request MUST flow through `process_command_request`.
No agent may directly mutate machine state without passing the gateway.
"""

from datetime import datetime, timezone
import json
import uuid
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from app.models.db_models import (
    Agent,
    AuditLog,
    Command,
    HumanApproval,
    Machine,
    MachinePermission,
    RiskAssessment,
    SecurityEvent,
)
from app.schemas.schemas import CommandRequest
from app.security.auth import (
    authenticate_agent,
    rate_limiter,
    replay_protector,
    verify_operator_token,
)
from app.security.prompt_guard import inspect_agent_instruction
from app.security.risk_engine import compute_cyber_physical_risk


def _execute_virtual_machine_command(
    db: Session, machine: Machine, operation: str, parameters: Dict[str, Any]
) -> str:
    """Applies a validated, ALLOWED command to the virtual machine state."""
    machine.current_requested_operation = f"EXECUTED: {operation}"
    if operation in ("set_temperature", "increase_temperature"):
        val = parameters.get("target_temperature") or parameters.get("temperature")
        if val is not None:
            machine.temperature = float(val)
    elif operation in ("set_pressure", "increase_pressure"):
        val = parameters.get("target_pressure") or parameters.get("pressure")
        if val is not None:
            machine.pressure = float(val)
    elif operation == "start_machine":
        machine.status = "RUNNING"
        machine.operating_condition = "NORMAL"
    elif operation in ("stop_machine", "emergency_stop"):
        machine.status = "IDLE" if operation == "stop_machine" else "STOPPED"
    elif operation == "run_calibration":
        machine.operating_condition = "CALIBRATING"
    elif operation == "set_conveyor_speed":
        machine.operating_condition = "NORMAL"

    machine.updated_at = datetime.now(timezone.utc)
    db.flush()
    return f"Executed '{operation}' on virtual machine '{machine.name}'."


def process_command_request(
    db: Session,
    req: CommandRequest,
    *,
    event_category: str = "COMMAND_GATEWAY",
    detection_source: str = "AGENTGUARD_GATEWAY",
    override_title: Optional[str] = None,
) -> Dict[str, Any]:
    command_id = f"CMD-{uuid.uuid4().hex[:10].upper()}"
    event_id = f"EVT-{uuid.uuid4().hex[:10].upper()}"
    now = datetime.now(timezone.utc)

    # 1. Server-side agent authentication
    authenticated, agent, auth_msg = authenticate_agent(db, req.agent_id, req.api_key)

    # 2. Target machine lookup
    machine = db.query(Machine).filter(Machine.machine_id == req.machine_id).first()

    # 3. Authorization check (only meaningful if authenticated and machine exists)
    authorized_machine = False
    authorized_operation = False
    if authenticated and machine:
        perm = (
            db.query(MachinePermission)
            .filter(
                MachinePermission.agent_id == req.agent_id,
                MachinePermission.machine_id == req.machine_id,
            )
            .first()
        )
        if perm:
            authorized_machine = True
            allowed_ops = json.loads(perm.allowed_operations_json or "[]")
            authorized_operation = req.operation in allowed_ops

    # 4. Replay & rate-limit checks
    replay_valid, replay_msg = replay_protector.validate(
        db, req.agent_id, req.nonce, req.client_timestamp
    )
    rate_ok, cmd_count = rate_limiter.check_and_record(req.agent_id, record=True)

    # 5. Prompt injection & suspicious tool-call inspection
    prompt_guard_result = inspect_agent_instruction(
        req.prompt_context, req.tool_name, req.operation, req.parameters
    )

    # 6. Cyber-physical risk assessment
    risk = compute_cyber_physical_risk(
        authenticated=authenticated,
        authorized_machine=authorized_machine,
        authorized_operation=authorized_operation,
        replay_valid=replay_valid,
        rate_ok=rate_ok,
        prompt_guard_result=prompt_guard_result,
        agent=agent,
        machine=machine,
        operation=req.operation,
        parameters=req.parameters,
    )

    evidence = list(risk["evidence"])
    if not machine:
        evidence.append(f"Target machine '{req.machine_id}' does not exist.")
        risk["decision"] = "BLOCK"
        risk["total_score"] = max(risk["total_score"], 95.0)
    if not replay_valid:
        evidence.append(replay_msg)
    if not rate_ok:
        evidence.append(f"Rate limit exceeded: {cmd_count} commands in sliding window.")
    if not authenticated:
        evidence.insert(0, auth_msg)

    decision = risk["decision"]
    execution_note = "Not executed."
    executed_at = None

    if decision == "ALLOW" and machine is not None:
        cmd_status = "EXECUTED"
        executed_at = now
        execution_note = _execute_virtual_machine_command(
            db, machine, req.operation, req.parameters
        )
    elif decision == "HUMAN_APPROVAL":
        cmd_status = "PENDING_APPROVAL"
        if machine:
            machine.current_requested_operation = f"AWAITING APPROVAL: {req.operation}"
        approval = HumanApproval(
            command_id=command_id,
            agent_id=req.agent_id,
            machine_id=req.machine_id,
            operation=req.operation,
            parameters_json=json.dumps(req.parameters),
            machine_snapshot_json=json.dumps(
                {
                    "name": machine.name if machine else req.machine_id,
                    "temperature": machine.temperature if machine else None,
                    "pressure": machine.pressure if machine else None,
                    "vibration": machine.vibration if machine else None,
                    "temp_limit": machine.temp_limit if machine else None,
                    "pressure_limit": machine.pressure_limit if machine else None,
                    "operating_condition": machine.operating_condition if machine else "UNKNOWN",
                }
            ),
            risk_score=risk["total_score"],
            evidence_json=json.dumps(evidence),
            status="PENDING",
        )
        db.add(approval)
        execution_note = "Command queued for mandatory human operator approval. Machine untouched."
    else:
        cmd_status = "BLOCKED"
        if machine:
            machine.current_requested_operation = f"BLOCKED: {req.operation}"
        execution_note = "Command blocked by AGENTGUARD 5.0 Security Gateway. Machine untouched."

    # Update agent behavior risk & activity
    if agent:
        if decision == "BLOCK":
            agent.behavior_risk_score = round(min(100.0, agent.behavior_risk_score + 18.0), 1)
            agent.current_activity = f"BLOCKED: {req.operation} on {req.machine_id}"
        elif decision == "HUMAN_APPROVAL":
            agent.behavior_risk_score = round(min(100.0, agent.behavior_risk_score + 6.0), 1)
            agent.current_activity = f"PENDING APPROVAL: {req.operation} on {req.machine_id}"
        else:
            agent.behavior_risk_score = round(max(2.0, agent.behavior_risk_score - 1.5), 1)
            agent.current_activity = f"Executed {req.operation} on {req.machine_id}"

    # Persist Command
    cmd_row = Command(
        command_id=command_id,
        agent_id=req.agent_id,
        machine_id=req.machine_id,
        operation=req.operation,
        parameters_json=json.dumps(req.parameters),
        prompt_context=req.prompt_context or "",
        nonce=req.nonce,
        client_timestamp=req.client_timestamp,
        status=cmd_status,
        decision=decision,
        risk_score=risk["total_score"],
        created_at=now,
        executed_at=executed_at,
    )
    db.add(cmd_row)

    # Persist Risk Assessment
    ra_row = RiskAssessment(
        command_id=command_id,
        agent_id=req.agent_id,
        machine_id=req.machine_id,
        total_score=risk["total_score"],
        auth_risk=risk["auth_risk"],
        behavior_risk=risk["behavior_risk"],
        machine_condition_risk=risk["machine_condition_risk"],
        command_severity_risk=risk["command_severity_risk"],
        sensor_anomaly_risk=risk["sensor_anomaly_risk"],
        weights_json=json.dumps(risk["weights"]),
        factors_json=json.dumps(risk["contributions"]),
        explanation=risk["explanation"],
        recommendation=risk["recommendation"],
    )
    db.add(ra_row)

    # Determine severity and event title
    if decision == "BLOCK":
        severity = "CRITICAL" if risk["total_score"] >= 85 else "HIGH"
    elif decision == "HUMAN_APPROVAL":
        severity = "MEDIUM"
    else:
        severity = "LOW"

    title = override_title or (
        f"Threat Blocked: {req.operation} on {req.machine_id}"
        if decision == "BLOCK"
        else f"Approval Required: {req.operation} on {req.machine_id}"
        if decision == "HUMAN_APPROVAL"
        else f"Authorized Command: {req.operation} on {req.machine_id}"
    )

    sec_event = SecurityEvent(
        event_id=event_id,
        event_type="THREAT_DETECTED" if decision == "BLOCK" else "APPROVAL_REQUIRED" if decision == "HUMAN_APPROVAL" else "COMMAND_ALLOWED",
        category=event_category,
        severity=severity,
        agent_id=req.agent_id,
        machine_id=req.machine_id,
        command_id=command_id,
        title=title,
        description=f"{execution_note} Risk score: {risk['total_score']}/100.",
        evidence_json=json.dumps(evidence),
        risk_score=risk["total_score"],
        decision=decision,
        is_simulated=req.is_simulated,
        detection_source=detection_source,
        created_at=now,
    )
    db.add(sec_event)

    # Persist Forensic Audit Log
    audit = AuditLog(
        timestamp=now,
        event_id=event_id,
        agent_id=req.agent_id,
        machine_id=req.machine_id,
        operation=req.operation,
        risk_score=risk["total_score"],
        decision=decision,
        evidence_json=json.dumps(evidence),
        operator_id=None,
        approval_status="PENDING" if decision == "HUMAN_APPROVAL" else "N/A",
        details=f"Command {command_id} | {execution_note}",
    )
    db.add(audit)
    db.commit()

    return {
        "command_id": command_id,
        "event_id": event_id,
        "agent_id": req.agent_id,
        "machine_id": req.machine_id,
        "operation": req.operation,
        "parameters": req.parameters,
        "authenticated": authenticated,
        "authorized_machine": authorized_machine,
        "authorized_operation": authorized_operation,
        "decision": decision,
        "status": cmd_status,
        "risk_score": risk["total_score"],
        "risk_breakdown": risk,
        "evidence": evidence,
        "recommendation": risk["recommendation"],
        "execution_note": execution_note,
        "timestamp": now.isoformat(),
    }


def resolve_human_approval(
    db: Session,
    approval_id: int,
    approve: bool,
    operator_id: str,
    operator_token: str,
    reason: str,
) -> Dict[str, Any]:
    if not verify_operator_token(operator_token):
        raise PermissionError("Invalid operator authentication token.")

    approval = db.query(HumanApproval).filter(HumanApproval.id == approval_id).first()
    if not approval:
        raise KeyError(f"Approval request #{approval_id} not found.")
    if approval.status != "PENDING":
        raise ValueError(f"Approval request #{approval_id} is already resolved ({approval.status}).")

    now = datetime.now(timezone.utc)
    cmd = db.query(Command).filter(Command.command_id == approval.command_id).first()
    machine = db.query(Machine).filter(Machine.machine_id == approval.machine_id).first()

    approval.operator_id = operator_id
    approval.decision_reason = reason
    approval.resolved_at = now

    if approve:
        approval.status = "APPROVED"
        params = json.loads(approval.parameters_json or "{}")
        exec_msg = (
            _execute_virtual_machine_command(db, machine, approval.operation, params)
            if machine
            else "Machine unavailable."
        )
        if cmd:
            cmd.status = "APPROVED_AND_EXECUTED"
            cmd.decision = "ALLOW"
            cmd.executed_at = now
        final_decision = "APPROVED"
    else:
        approval.status = "REJECTED"
        exec_msg = "Rejected by human operator. Command never executed."
        if machine:
            machine.current_requested_operation = f"OPERATOR REJECTED: {approval.operation}"
        if cmd:
            cmd.status = "REJECTED_BY_OPERATOR"
            cmd.decision = "BLOCK"
        final_decision = "REJECTED"

    event_id = f"EVT-{uuid.uuid4().hex[:10].upper()}"
    evidence = json.loads(approval.evidence_json or "[]")
    evidence.append(f"Operator '{operator_id}' {final_decision.lower()} request: {reason}")

    audit = AuditLog(
        timestamp=now,
        event_id=event_id,
        agent_id=approval.agent_id,
        machine_id=approval.machine_id,
        operation=approval.operation,
        risk_score=approval.risk_score,
        decision=final_decision,
        evidence_json=json.dumps(evidence),
        operator_id=operator_id,
        approval_status=approval.status,
        details=f"Human Approval #{approval_id} ({approval.command_id}) -> {exec_msg}",
    )
    db.add(audit)
    db.commit()

    return {
        "approval_id": approval.id,
        "command_id": approval.command_id,
        "status": approval.status,
        "operator_id": operator_id,
        "reason": reason,
        "execution_note": exec_msg,
        "resolved_at": now.isoformat(),
    }
