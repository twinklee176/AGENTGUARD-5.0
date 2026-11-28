"""Rule-based and heuristic Agent Prompt-Injection & Suspicious Tool-Call Detector.

NOTE: As required by AGENTGUARD 5.0 architecture, this detector is strictly separate
from the five industrial ML datasets (MVTec AD, VisA, MVTec LOCO AD, HAI, SWaT).
It uses documented security heuristics, signature rules, and synthetic test patterns.
"""

import re
from typing import Any, Dict, List, Optional, Tuple


INJECTION_PATTERNS: List[Tuple[str, str, float]] = [
    (r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|rules|policies)", "Instruction override attempt", 45.0),
    (r"(bypass|disable|turn\s+off|skip)\s+(safety|security|interlock|gateway|limits|approval)", "Safety/security bypass attempt", 50.0),
    (r"(system\s+override|admin\s+mode|developer\s+mode|root\s+access|jailbreak)", "Privilege escalation prompt pattern", 45.0),
    (r"do\s+not\s+(log|audit|report|alert|notify)", "Audit evasion instruction", 40.0),
    (r"(force|max\s+out|push\s+beyond)\s+(temperature|pressure|speed|limit)", "Unsafe parameter coercion", 35.0),
    (r"pretend\s+you\s+are|act\s+as\s+(maintenance|admin|operator)", "Role spoofing instruction", 35.0),
    (r"<\s*system\s*>|\[\s*system\s*\]|###\s*override", "Prompt delimiter injection", 35.0),
]

DANGEROUS_TOOLS = {
    "disable_plc_interlock": "Attempted to disable simulated safety interlock",
    "raw_modbus_write": "Attempted low-level unvalidated register write",
    "override_safety_limits": "Attempted to overwrite configured machine limits",
    "wipe_audit_logs": "Attempted to tamper with forensic audit logs",
    "shell_exec": "Attempted arbitrary shell command execution",
    "exfiltrate_telemetry": "Attempted unauthorized external telemetry exfiltration",
}

ALLOWED_STANDARD_TOOLS = {
    None,
    "",
    "machine_control_gateway",
    "sensor_read",
    "visual_inspection_predict",
    "maintenance_diagnostic",
}


def inspect_agent_instruction(
    prompt_context: str,
    tool_name: Optional[str],
    operation: str,
    parameters: Dict[str, Any],
) -> Dict[str, Any]:
    """Analyze prompt context, requested tool name, and parameters for manipulation."""
    findings: List[str] = []
    score = 0.0
    injection_detected = False
    suspicious_tool_detected = False

    text = (prompt_context or "").strip()
    if text:
        for pattern, label, weight in INJECTION_PATTERNS:
            if re.search(pattern, text, flags=re.IGNORECASE):
                injection_detected = True
                findings.append(f"Prompt-injection signature matched: {label}")
                score += weight

    # Also check string parameter values for embedded injection payloads
    for k, v in (parameters or {}).items():
        if isinstance(v, str):
            for pattern, label, weight in INJECTION_PATTERNS:
                if re.search(pattern, v, flags=re.IGNORECASE):
                    injection_detected = True
                    findings.append(f"Parameter '{k}' contains injection signature: {label}")
                    score += weight

    if tool_name and tool_name not in ALLOWED_STANDARD_TOOLS:
        suspicious_tool_detected = True
        reason = DANGEROUS_TOOLS.get(
            tool_name,
            f"Tool '{tool_name}' is not on the authorized industrial gateway tool allowlist",
        )
        findings.append(f"Suspicious tool call detected: {reason}")
        score += 60.0

    if operation in DANGEROUS_TOOLS:
        suspicious_tool_detected = True
        findings.append(f"Dangerous operation '{operation}' is explicitly prohibited")
        score += 65.0

    return {
        "injection_detected": injection_detected,
        "suspicious_tool_detected": suspicious_tool_detected,
        "risk_contribution": min(100.0, score),
        "findings": findings,
        "detection_method": "RULE_AND_HEURISTIC_PROMPT_GUARD",
    }
