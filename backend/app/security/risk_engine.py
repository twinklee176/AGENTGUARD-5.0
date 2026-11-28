"""Cyber-Physical Risk Assessment Engine & What-If Impact Simulator.

Evaluates BOTH cyber authorization/agent behavior AND physical machine state/sensor anomalies
to produce a transparent 0-100 risk score with explainable evidence.

DISCLAIMER: Thresholds and risk scores are configurable simulation policies for an
Industry 5.0 prototype and are NOT certified industrial safety assessments.
"""

from typing import Any, Dict, List, Optional
from app.config import runtime_policy
from app.models.db_models import Agent, Machine


HIGH_IMPACT_OPERATIONS = {
    "set_temperature": 45.0,
    "increase_temperature": 50.0,
    "set_pressure": 45.0,
    "increase_pressure": 50.0,
    "emergency_stop": 35.0,
    "start_machine": 25.0,
    "stop_machine": 20.0,
    "run_calibration": 30.0,
    "set_conveyor_speed": 25.0,
    "inspect_part": 5.0,
    "read_telemetry": 5.0,
    "diagnostic_scan": 10.0,
}


def compute_cyber_physical_risk(
    *,
    authenticated: bool,
    authorized_machine: bool,
    authorized_operation: bool,
    replay_valid: bool,
    rate_ok: bool,
    prompt_guard_result: Dict[str, Any],
    agent: Optional[Agent],
    machine: Optional[Machine],
    operation: str,
    parameters: Dict[str, Any],
) -> Dict[str, Any]:
    weights = runtime_policy.weights
    evidence: List[str] = []

    # 1. Authorization Risk (0-100)
    if not authenticated:
        auth_risk = 100.0
        evidence.append("Agent authentication failed server-side credential check.")
    elif not authorized_machine:
        auth_risk = 95.0
        evidence.append(f"Agent is NOT authorized to access target machine '{machine.machine_id if machine else 'UNKNOWN'}'.")
    elif not authorized_operation:
        auth_risk = 88.0
        evidence.append(f"Privilege misuse: operation '{operation}' is outside agent's allowed operations.")
    else:
        auth_risk = 0.0
        evidence.append("Agent authentication and machine/operation RBAC permissions succeeded.")

    # 2. Agent Behavior Risk (0-100)
    base_behavior = float(agent.behavior_risk_score) if agent else 50.0
    behavior_risk = base_behavior
    if prompt_guard_result.get("injection_detected") or prompt_guard_result.get("suspicious_tool_detected"):
        behavior_risk = min(100.0, max(behavior_risk, prompt_guard_result.get("risk_contribution", 75.0)) + 25.0)
        evidence.extend(prompt_guard_result.get("findings", []))
    if not replay_valid:
        behavior_risk = min(100.0, behavior_risk + 65.0)
        evidence.append("Replay attack indicator: duplicate nonce or expired timestamp.")
    if not rate_ok:
        behavior_risk = min(100.0, behavior_risk + 55.0)
        evidence.append(
            f"Abnormal command frequency: exceeded {runtime_policy.rate_limit_max_commands} commands in {runtime_policy.rate_limit_window_seconds}s."
        )

    # 3. Machine Condition Risk (0-100)
    machine_condition_risk = 10.0
    if machine:
        temp_ratio = machine.temperature / max(machine.temp_limit, 1.0)
        press_ratio = machine.pressure / max(machine.pressure_limit, 1.0)
        vib_ratio = machine.vibration / max(machine.vibration_limit, 1.0)
        peak_ratio = max(temp_ratio, press_ratio, vib_ratio)

        if peak_ratio >= 1.0:
            machine_condition_risk = 92.0
            evidence.append(
                f"Machine '{machine.name}' is currently exceeding configured simulation limits "
                f"(Temp {machine.temperature:.1f}/{machine.temp_limit:.1f}°C, "
                f"Press {machine.pressure:.2f}/{machine.pressure_limit:.2f} bar, "
                f"Vib {machine.vibration:.2f}/{machine.vibration_limit:.2f} mm/s)."
            )
        elif peak_ratio >= 0.85:
            machine_condition_risk = 62.0
            evidence.append(
                f"Machine '{machine.name}' is operating in an elevated stress zone ({peak_ratio * 100:.0f}% of configured simulation limit)."
            )
        else:
            machine_condition_risk = round(peak_ratio * 35.0, 2)
            evidence.append(f"Current machine operating condition is {machine.operating_condition}.")

        if machine.status in ("FAULT", "OVERHEATING", "OVERLOAD"):
            machine_condition_risk = max(machine_condition_risk, 80.0)

    # 4. Command Severity Risk (0-100)
    command_severity_risk = HIGH_IMPACT_OPERATIONS.get(operation, 40.0)
    hard_limit_violation = False
    elevated_param_warning = False

    if machine and parameters:
        target_temp = parameters.get("target_temperature") or parameters.get("temperature")
        if target_temp is not None:
            try:
                t_val = float(target_temp)
                if t_val > machine.temp_limit:
                    command_severity_risk = 98.0
                    hard_limit_violation = True
                    evidence.append(
                        f"Requested temperature {t_val:.1f}°C exceeds configured simulation policy limit of {machine.temp_limit:.1f}°C."
                    )
                elif t_val >= machine.temp_limit * 0.88:
                    command_severity_risk = max(command_severity_risk, 72.0)
                    elevated_param_warning = True
                    evidence.append(
                        f"Requested temperature {t_val:.1f}°C approaches configured simulation limit ({machine.temp_limit:.1f}°C)."
                    )
                elif t_val < 0:
                    command_severity_risk = 90.0
                    hard_limit_violation = True
                    evidence.append(f"Invalid negative temperature parameter ({t_val}°C).")
            except (ValueError, TypeError):
                command_severity_risk = 85.0
                evidence.append("Malformed temperature parameter value.")

        target_press = parameters.get("target_pressure") or parameters.get("pressure")
        if target_press is not None:
            try:
                p_val = float(target_press)
                if p_val > machine.pressure_limit:
                    command_severity_risk = 98.0
                    hard_limit_violation = True
                    evidence.append(
                        f"Requested pressure {p_val:.2f} bar exceeds configured simulation limit of {machine.pressure_limit:.2f} bar."
                    )
                elif p_val >= machine.pressure_limit * 0.88:
                    command_severity_risk = max(command_severity_risk, 70.0)
                    elevated_param_warning = True
                    evidence.append(
                        f"Requested pressure {p_val:.2f} bar approaches configured simulation limit ({machine.pressure_limit:.2f} bar)."
                    )
            except (ValueError, TypeError):
                command_severity_risk = 85.0
                evidence.append("Malformed pressure parameter value.")

    # 5. Sensor Anomaly Risk (0-100)
    sensor_anomaly_risk = 0.0
    if machine:
        sensor_anomaly_risk = round(min(100.0, float(machine.anomaly_score) * 100.0), 2)
        if machine.is_tampered:
            sensor_anomaly_risk = 96.0
            evidence.append(
                "Sensor tampering signature detected: physical telemetry divergence or frozen sensor feed."
            )
        elif sensor_anomaly_risk >= 60.0:
            evidence.append(
                f"Elevated sensor anomaly score ({machine.anomaly_score:.2f}) detected on '{machine.name}'."
            )

    # Weighted sum
    w_sum = (
        weights.authorization
        + weights.agent_behavior
        + weights.machine_condition
        + weights.command_severity
        + weights.sensor_anomaly
    ) or 1.0

    weighted_total = (
        auth_risk * weights.authorization
        + behavior_risk * weights.agent_behavior
        + machine_condition_risk * weights.machine_condition
        + command_severity_risk * weights.command_severity
        + sensor_anomaly_risk * weights.sensor_anomaly
    ) / w_sum

    # Hard security policy overrides ensure critical threats are never diluted by weights
    if not authenticated or not authorized_machine or not authorized_operation:
        weighted_total = max(weighted_total, 88.0)
    if prompt_guard_result.get("injection_detected") or prompt_guard_result.get("suspicious_tool_detected"):
        weighted_total = max(weighted_total, 86.0)
    if not replay_valid or not rate_ok:
        weighted_total = max(weighted_total, 82.0)
    if hard_limit_violation:
        weighted_total = max(weighted_total, 89.0)
    if machine and machine.is_tampered:
        weighted_total = max(weighted_total, 84.0)
    elif elevated_param_warning and weighted_total < runtime_policy.allow_threshold:
        weighted_total = max(weighted_total, runtime_policy.allow_threshold + 12.0)

    total_score = round(min(100.0, max(0.0, weighted_total)), 1)

    if total_score >= runtime_policy.block_threshold or not authenticated or not authorized_machine or not authorized_operation or hard_limit_violation or not replay_valid or prompt_guard_result.get("injection_detected") or prompt_guard_result.get("suspicious_tool_detected"):
        decision = "BLOCK"
        recommendation = "Block the operation immediately, isolate/flag the agent, and log forensic evidence."
    elif total_score >= runtime_policy.allow_threshold:
        decision = "HUMAN_APPROVAL"
        recommendation = "Hold command in Human Approval Queue; require verified operator sign-off before execution."
    else:
        decision = "ALLOW"
        recommendation = "Permit execution on the simulated machine and record standard audit entry."

    contributions = [
        {
            "factor": "Authorization Risk",
            "raw_score": round(auth_risk, 1),
            "weight": round(weights.authorization / w_sum, 2),
            "weighted_score": round(auth_risk * weights.authorization / w_sum, 1),
            "detail": "Server-side identity, machine scope, and role-based operation permission check.",
        },
        {
            "factor": "Agent Behavior Risk",
            "raw_score": round(behavior_risk, 1),
            "weight": round(weights.agent_behavior / w_sum, 2),
            "weighted_score": round(behavior_risk * weights.agent_behavior / w_sum, 1),
            "detail": "Prompt-injection heuristics, tool-call validation, rate limit, and replay checks.",
        },
        {
            "factor": "Machine Condition Risk",
            "raw_score": round(machine_condition_risk, 1),
            "weight": round(weights.machine_condition / w_sum, 2),
            "weighted_score": round(machine_condition_risk * weights.machine_condition / w_sum, 1),
            "detail": "Real-time simulated temperature, pressure, and vibration proximity to limits.",
        },
        {
            "factor": "Command Severity",
            "raw_score": round(command_severity_risk, 1),
            "weight": round(weights.command_severity / w_sum, 2),
            "weighted_score": round(command_severity_risk * weights.command_severity / w_sum, 1),
            "detail": "Operational criticality and parameter delta against configurable simulation policy.",
        },
        {
            "factor": "Sensor Anomaly Risk",
            "raw_score": round(sensor_anomaly_risk, 1),
            "weight": round(weights.sensor_anomaly / w_sum, 2),
            "weighted_score": round(sensor_anomaly_risk * weights.sensor_anomaly / w_sum, 1),
            "detail": "Telemetry anomaly score and sensor tampering detection.",
        },
    ]

    explanation = (
        f"Cyber-Physical Risk Score {total_score}/100 -> Decision: {decision}. "
        f"(Disclaimer: simulation policy evaluation, not a certified safety assessment.)"
    )

    return {
        "total_score": total_score,
        "auth_risk": round(auth_risk, 1),
        "behavior_risk": round(behavior_risk, 1),
        "machine_condition_risk": round(machine_condition_risk, 1),
        "command_severity_risk": round(command_severity_risk, 1),
        "sensor_anomaly_risk": round(sensor_anomaly_risk, 1),
        "decision": decision,
        "recommendation": recommendation,
        "explanation": explanation,
        "evidence": evidence,
        "contributions": contributions,
        "weights": weights.model_dump(),
    }


def simulate_what_if(
    *,
    agent: Optional[Agent],
    authorized_machine: bool,
    authorized_operation: bool,
    machine: Machine,
    operation: str,
    parameters: Dict[str, Any],
) -> Dict[str, Any]:
    """Simulate cyber-physical consequences of a proposed operation without executing it."""
    risk = compute_cyber_physical_risk(
        authenticated=True,
        authorized_machine=authorized_machine,
        authorized_operation=authorized_operation,
        replay_valid=True,
        rate_ok=True,
        prompt_guard_result={"injection_detected": False, "suspicious_tool_detected": False, "findings": []},
        agent=agent,
        machine=machine,
        operation=operation,
        parameters=parameters,
    )

    projected_temp = machine.temperature
    projected_press = machine.pressure
    if "target_temperature" in parameters or "temperature" in parameters:
        try:
            projected_temp = float(parameters.get("target_temperature", parameters.get("temperature")))
        except (ValueError, TypeError):
            pass
    if "target_pressure" in parameters or "pressure" in parameters:
        try:
            projected_press = float(parameters.get("target_pressure", parameters.get("pressure")))
        except (ValueError, TypeError):
            pass

    temp_excess = max(0.0, projected_temp - machine.temp_limit)
    press_excess = max(0.0, projected_press - machine.pressure_limit)
    stress_pct = round(
        min(
            100.0,
            max(
                (projected_temp / max(machine.temp_limit, 1.0)) * 100.0,
                (projected_press / max(machine.pressure_limit, 1.0)) * 100.0,
                risk["total_score"],
            ),
        ),
        1,
    )

    if temp_excess > 0 or press_excess > 0 or risk["decision"] == "BLOCK":
        impacts = {
            "equipment_stress": f"SEVERE ({stress_pct}% simulated thermal/mechanical load)",
            "production_interruption": "HIGH — Simulated protective shutdown or batch loss likely",
            "estimated_downtime": "45–180 minutes (simulated recovery & inspection estimate)",
            "operational_risk": f"CRITICAL ({risk['total_score']}/100)",
            "worker_safety_implications": "ELEVATED HAZARD IN SIMULATION — Thermal/pressure envelope exceeded; human exclusion & interlock check advised",
        }
    elif risk["decision"] == "HUMAN_APPROVAL":
        impacts = {
            "equipment_stress": f"MODERATE-HIGH ({stress_pct}% of configured simulation threshold)",
            "production_interruption": "MODERATE — Temporary throughput slowdown expected",
            "estimated_downtime": "10–30 minutes (simulated verification hold)",
            "operational_risk": f"ELEVATED ({risk['total_score']}/100)",
            "worker_safety_implications": "CAUTION — Near configured simulation limits; operator review required",
        }
    else:
        impacts = {
            "equipment_stress": f"LOW ({stress_pct}% within normal operating envelope)",
            "production_interruption": "NONE — Continuous operation maintained",
            "estimated_downtime": "0 minutes",
            "operational_risk": f"LOW ({risk['total_score']}/100)",
            "worker_safety_implications": "NOMINAL — Within configured simulation policy parameters",
        }

    return {
        "disclaimer": "SIMULATED IMPACT ESTIMATE ONLY — Not a verified prediction of real physical equipment damage.",
        "machine_id": machine.machine_id,
        "machine_name": machine.name,
        "current_state": {
            "temperature": round(machine.temperature, 2),
            "pressure": round(machine.pressure, 2),
            "vibration": round(machine.vibration, 2),
            "temp_limit": machine.temp_limit,
            "pressure_limit": machine.pressure_limit,
        },
        "projected_state": {
            "temperature": round(projected_temp, 2),
            "pressure": round(projected_press, 2),
        },
        "risk_assessment": risk,
        "simulated_impacts": impacts,
    }
