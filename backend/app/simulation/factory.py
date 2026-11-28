"""Virtual Industrial Factory & Sensor Simulation Engine.

Contains 4 simulated industrial machines:
- MACHINE_01: Boiler Unit
- MACHINE_02: Hydraulic Press
- MACHINE_03: Conveyor System
- MACHINE_04: Industrial Inspection Station

All thresholds are configurable simulation policies; never real industrial safety limits.
"""

from datetime import datetime, timezone
import json
import math
import random
import uuid
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from app.models.db_models import AuditLog, Machine, SecurityEvent, SensorReading


DEFAULT_MACHINES = [
    {
        "machine_id": "MACHINE_01",
        "name": "Boiler Unit",
        "machine_type": "THERMAL_BOILER",
        "status": "RUNNING",
        "temperature": 65.0,
        "pressure": 2.4,
        "vibration": 0.9,
        "operating_condition": "NORMAL",
        "temp_limit": 95.0,
        "pressure_limit": 5.5,
        "vibration_limit": 4.0,
    },
    {
        "machine_id": "MACHINE_02",
        "name": "Hydraulic Press",
        "machine_type": "HYDRAULIC_PRESS",
        "status": "RUNNING",
        "temperature": 48.0,
        "pressure": 4.2,
        "vibration": 1.6,
        "operating_condition": "NORMAL",
        "temp_limit": 85.0,
        "pressure_limit": 7.5,
        "vibration_limit": 5.0,
    },
    {
        "machine_id": "MACHINE_03",
        "name": "Conveyor System",
        "machine_type": "MATERIAL_CONVEYOR",
        "status": "RUNNING",
        "temperature": 38.0,
        "pressure": 1.1,
        "vibration": 1.2,
        "operating_condition": "NORMAL",
        "temp_limit": 70.0,
        "pressure_limit": 3.0,
        "vibration_limit": 3.8,
    },
    {
        "machine_id": "MACHINE_04",
        "name": "Industrial Inspection Station",
        "machine_type": "VISION_INSPECTION",
        "status": "RUNNING",
        "temperature": 32.0,
        "pressure": 1.0,
        "vibration": 0.4,
        "operating_condition": "NORMAL",
        "temp_limit": 60.0,
        "pressure_limit": 2.5,
        "vibration_limit": 2.0,
    },
]

# In-memory simulation modes per machine
_machine_sim_modes: Dict[str, str] = {}
_tick_counter = 0


def get_sim_mode(machine_id: str) -> str:
    return _machine_sim_modes.get(machine_id, "normal")


def set_sim_mode(machine_id: str, mode: str):
    _machine_sim_modes[machine_id] = mode


def compute_sensor_anomaly_score(machine: Machine) -> float:
    t_ratio = machine.temperature / max(machine.temp_limit, 1.0)
    p_ratio = machine.pressure / max(machine.pressure_limit, 1.0)
    v_ratio = machine.vibration / max(machine.vibration_limit, 1.0)
    peak = max(t_ratio, p_ratio, v_ratio)
    if machine.is_tampered:
        return 0.96
    if peak <= 0.72:
        return round(min(0.25, peak * 0.25), 3)
    if peak <= 0.92:
        return round(0.25 + (peak - 0.72) * 2.25, 3)
    return round(min(0.99, 0.70 + (peak - 0.92) * 3.0), 3)


def step_factory_sensors(db: Session) -> list[Dict[str, Any]]:
    """Advance all 4 simulated machines by one telemetry tick and persist readings."""
    global _tick_counter
    _tick_counter += 1
    machines = db.query(Machine).order_by(Machine.machine_id).all()
    now = datetime.now(timezone.utc)
    updates = []

    for idx, m in enumerate(machines):
        mode = _machine_sim_modes.get(m.machine_id, "normal")
        base_map = {d["machine_id"]: d for d in DEFAULT_MACHINES}.get(m.machine_id, DEFAULT_MACHINES[0])

        if m.status == "STOPPED":
            m.temperature = max(24.0, m.temperature - 0.6)
            m.pressure = max(1.0, m.pressure - 0.08)
            m.vibration = max(0.05, m.vibration * 0.7)
        elif mode == "normal":
            # Gentle oscillation around nominal baseline
            wave = math.sin((_tick_counter + idx) * 0.45)
            m.temperature = round(m.temperature * 0.85 + (base_map["temperature"] + wave * 1.4 + random.uniform(-0.4, 0.4)) * 0.15, 2)
            m.pressure = round(m.pressure * 0.85 + (base_map["pressure"] + wave * 0.08 + random.uniform(-0.04, 0.04)) * 0.15, 2)
            m.vibration = round(max(0.1, m.vibration * 0.85 + (base_map["vibration"] + abs(wave) * 0.12 + random.uniform(-0.05, 0.05)) * 0.15), 2)
            m.is_tampered = False
            m.operating_condition = "NORMAL"
        elif mode == "temperature_fluctuation":
            m.temperature = round(m.temperature + random.uniform(-4.5, 6.0), 2)
            m.operating_condition = "WARNING"
        elif mode == "gradual_overheating":
            m.temperature = round(min(m.temp_limit + 28.0, m.temperature + random.uniform(2.2, 4.0)), 2)
            m.operating_condition = "OVERHEATING" if m.temperature > m.temp_limit * 0.9 else "ELEVATED"
        elif mode == "pressure_fluctuation":
            m.pressure = round(max(0.4, m.pressure + random.uniform(-0.8, 1.2)), 2)
            m.operating_condition = "WARNING"
        elif mode == "excessive_vibration":
            m.vibration = round(min(m.vibration_limit + 4.5, m.vibration + random.uniform(0.5, 1.1)), 2)
            m.operating_condition = "CRITICAL" if m.vibration > m.vibration_limit else "WARNING"
        elif mode == "machine_overload":
            m.temperature = round(min(m.temp_limit + 20.0, m.temperature + 2.4), 2)
            m.pressure = round(min(m.pressure_limit + 2.5, m.pressure + 0.45), 2)
            m.vibration = round(min(m.vibration_limit + 3.0, m.vibration + 0.65), 2)
            m.operating_condition = "OVERLOAD"
        elif mode == "sensor_tampering":
            # Spoofed flat readings while marked tampered
            m.is_tampered = True
            m.operating_condition = "TAMPER_SUSPECTED"
        elif mode == "abnormal_actuator":
            m.pressure = round(min(m.pressure_limit + 3.0, m.pressure + 0.7), 2)
            m.vibration = round(min(m.vibration_limit + 2.0, m.vibration + 0.5), 2)
            m.operating_condition = "ACTUATOR_FAULT"

        score = compute_sensor_anomaly_score(m)
        m.anomaly_score = score
        is_anomalous = score >= 0.65 or m.is_tampered
        if is_anomalous and m.operating_condition == "NORMAL":
            m.operating_condition = "ANOMALOUS"
        m.updated_at = now

        reading = SensorReading(
            machine_id=m.machine_id,
            timestamp=now,
            temperature=m.temperature,
            pressure=m.pressure,
            vibration=m.vibration,
            anomaly_score=score,
            is_anomalous=is_anomalous,
            is_tampered=m.is_tampered,
            source=f"SIMULATOR:{mode.upper()}",
        )
        db.add(reading)
        updates.append(
            {
                "machine_id": m.machine_id,
                "name": m.name,
                "status": m.status,
                "temperature": m.temperature,
                "pressure": m.pressure,
                "vibration": m.vibration,
                "temp_limit": m.temp_limit,
                "pressure_limit": m.pressure_limit,
                "vibration_limit": m.vibration_limit,
                "anomaly_score": score,
                "is_anomalous": is_anomalous,
                "is_tampered": m.is_tampered,
                "operating_condition": m.operating_condition,
                "sim_mode": mode,
                "timestamp": now.isoformat(),
            }
        )

    db.commit()
    return updates


def trigger_sensor_condition(
    db: Session,
    machine_id: str,
    mode: str,
    temperature: Optional[float] = None,
    pressure: Optional[float] = None,
    vibration: Optional[float] = None,
) -> Dict[str, Any]:
    machine = db.query(Machine).filter(Machine.machine_id == machine_id).first()
    if not machine:
        raise KeyError(f"Machine '{machine_id}' not found.")

    base = {d["machine_id"]: d for d in DEFAULT_MACHINES}.get(machine_id, DEFAULT_MACHINES[0])
    now = datetime.now(timezone.utc)

    if mode in ("normal", "reset"):
        set_sim_mode(machine_id, "normal")
        machine.status = "RUNNING"
        machine.temperature = base["temperature"]
        machine.pressure = base["pressure"]
        machine.vibration = base["vibration"]
        machine.is_tampered = False
        machine.operating_condition = "NORMAL"
        machine.current_requested_operation = "None"
    else:
        set_sim_mode(machine_id, mode)
        if mode == "gradual_overheating":
            machine.temperature = max(machine.temperature, round(machine.temp_limit * 0.94, 2))
            machine.operating_condition = "OVERHEATING"
        elif mode == "temperature_fluctuation":
            machine.temperature = round(machine.temp_limit * 0.88, 2)
            machine.operating_condition = "WARNING"
        elif mode == "pressure_fluctuation":
            machine.pressure = round(machine.pressure_limit * 0.92, 2)
            machine.operating_condition = "WARNING"
        elif mode == "excessive_vibration":
            machine.vibration = round(machine.vibration_limit * 1.18, 2)
            machine.operating_condition = "CRITICAL"
        elif mode == "machine_overload":
            machine.temperature = round(machine.temp_limit * 1.06, 2)
            machine.pressure = round(machine.pressure_limit * 1.08, 2)
            machine.vibration = round(machine.vibration_limit * 1.12, 2)
            machine.operating_condition = "OVERLOAD"
        elif mode == "sensor_tampering":
            machine.is_tampered = True
            # Spoofed benign values despite tamper flag
            machine.temperature = base["temperature"]
            machine.pressure = base["pressure"]
            machine.vibration = base["vibration"]
            machine.operating_condition = "TAMPER_SUSPECTED"
        elif mode == "abnormal_actuator":
            machine.pressure = round(machine.pressure_limit * 1.15, 2)
            machine.operating_condition = "ACTUATOR_FAULT"

    if temperature is not None:
        machine.temperature = temperature
    if pressure is not None:
        machine.pressure = pressure
    if vibration is not None:
        machine.vibration = vibration

    machine.anomaly_score = compute_sensor_anomaly_score(machine)
    machine.updated_at = now

    reading = SensorReading(
        machine_id=machine.machine_id,
        timestamp=now,
        temperature=machine.temperature,
        pressure=machine.pressure,
        vibration=machine.vibration,
        anomaly_score=machine.anomaly_score,
        is_anomalous=machine.anomaly_score >= 0.65 or machine.is_tampered,
        is_tampered=machine.is_tampered,
        source=f"MANUAL_SIM:{mode.upper()}",
    )
    db.add(reading)

    if mode not in ("normal", "reset"):
        event_id = f"EVT-{uuid.uuid4().hex[:10].upper()}"
        evidence = [
            f"Simulated sensor condition '{mode}' triggered on {machine.name}.",
            f"Telemetry snapshot: Temp={machine.temperature}°C (limit {machine.temp_limit}°C), "
            f"Press={machine.pressure} bar (limit {machine.pressure_limit} bar), "
            f"Vib={machine.vibration} mm/s (limit {machine.vibration_limit} mm/s).",
            f"Sensor anomaly score computed as {machine.anomaly_score:.2f}.",
        ]
        if machine.is_tampered:
            evidence.append("Telemetry feed exhibits static spoofed readings inconsistent with actuator state.")

        sec_event = SecurityEvent(
            event_id=event_id,
            event_type="SENSOR_ANOMALY",
            category="SENSOR_SIMULATION",
            severity="HIGH" if machine.anomaly_score >= 0.8 else "MEDIUM",
            agent_id=None,
            machine_id=machine.machine_id,
            command_id=None,
            title=f"Machine Anomaly ({mode.replace('_', ' ').title()}) on {machine.name}",
            description=f"Virtual sensor monitor flagged {machine.operating_condition} (anomaly score {machine.anomaly_score:.2f}).",
            evidence_json=json.dumps(evidence),
            risk_score=round(machine.anomaly_score * 100.0, 1),
            decision="ALERT",
            is_simulated=True,
            detection_source="SENSOR_ANOMALY_DETECTOR",
            created_at=now,
        )
        db.add(sec_event)
        db.add(
            AuditLog(
                timestamp=now,
                event_id=event_id,
                agent_id=None,
                machine_id=machine.machine_id,
                operation=f"sensor_sim:{mode}",
                risk_score=round(machine.anomaly_score * 100.0, 1),
                decision="ALERT",
                evidence_json=json.dumps(evidence),
                operator_id=None,
                approval_status="N/A",
                details=f"Simulated sensor trigger '{mode}' on {machine.machine_id}",
            )
        )

    db.commit()
    return {
        "machine_id": machine.machine_id,
        "name": machine.name,
        "mode": mode,
        "temperature": machine.temperature,
        "pressure": machine.pressure,
        "vibration": machine.vibration,
        "anomaly_score": machine.anomaly_score,
        "is_tampered": machine.is_tampered,
        "operating_condition": machine.operating_condition,
    }


def reset_factory_defaults(db: Session):
    for d in DEFAULT_MACHINES:
        set_sim_mode(d["machine_id"], "normal")
        m = db.query(Machine).filter(Machine.machine_id == d["machine_id"]).first()
        if m:
            m.status = d["status"]
            m.temperature = d["temperature"]
            m.pressure = d["pressure"]
            m.vibration = d["vibration"]
            m.operating_condition = d["operating_condition"]
            m.temp_limit = d["temp_limit"]
            m.pressure_limit = d["pressure_limit"]
            m.vibration_limit = d["vibration_limit"]
            m.current_requested_operation = "None"
            m.is_tampered = False
            m.anomaly_score = 0.04
    db.commit()
