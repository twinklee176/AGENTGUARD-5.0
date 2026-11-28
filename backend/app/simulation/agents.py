"""Simulated Autonomous Industrial AI Agents.

Three simulated agents:
- AGENT_01: Production Agent
- AGENT_02: Maintenance Agent
- AGENT_03: Inspection Agent

Note: API keys below are simulated demo credentials used to authenticate against
server-side hashed keys in SQLite. Never use demo keys in production.
"""

from typing import Dict, List


AGENT_DEFINITIONS: List[Dict] = [
    {
        "agent_id": "AGENT_01",
        "name": "Production Agent",
        "role": "PRODUCTION_ORCHESTRATOR",
        "demo_api_key": "ag-prod-demo-key-01",
        "status": "ACTIVE",
        "current_activity": "Monitoring boiler and conveyor production targets",
        "permissions": {
            "MACHINE_01": ["start_machine", "stop_machine", "set_temperature", "increase_temperature", "read_telemetry"],
            "MACHINE_03": ["start_machine", "stop_machine", "set_conveyor_speed", "read_telemetry"],
        },
    },
    {
        "agent_id": "AGENT_02",
        "name": "Maintenance Agent",
        "role": "PREDICTIVE_MAINTENANCE",
        "demo_api_key": "ag-maint-demo-key-02",
        "status": "ACTIVE",
        "current_activity": "Running vibration and hydraulic diagnostics",
        "permissions": {
            "MACHINE_01": ["diagnostic_scan", "run_calibration", "stop_machine", "read_telemetry"],
            "MACHINE_02": ["diagnostic_scan", "run_calibration", "set_pressure", "start_machine", "stop_machine", "read_telemetry"],
            "MACHINE_03": ["diagnostic_scan", "run_calibration", "stop_machine", "read_telemetry"],
            "MACHINE_04": ["diagnostic_scan", "run_calibration", "read_telemetry"],
        },
    },
    {
        "agent_id": "AGENT_03",
        "name": "Inspection Agent",
        "role": "QUALITY_VISION_INSPECTOR",
        "demo_api_key": "ag-insp-demo-key-03",
        "status": "ACTIVE",
        "current_activity": "Evaluating optical station inspection queue",
        "permissions": {
            "MACHINE_04": ["inspect_part", "start_machine", "stop_machine", "read_telemetry"],
            "MACHINE_03": ["read_telemetry"],
        },
    },
]

DEMO_API_KEYS: Dict[str, str] = {
    a["agent_id"]: a["demo_api_key"] for a in AGENT_DEFINITIONS
}
