from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AgentAuthRequest(BaseModel):
    agent_id: str = Field(..., min_length=2, max_length=64)
    api_key: str = Field(..., min_length=6, max_length=256)


class AgentAuthResponse(BaseModel):
    authenticated: bool
    agent_id: str
    name: Optional[str] = None
    role: Optional[str] = None
    message: str


class CommandRequest(BaseModel):
    agent_id: str = Field(..., min_length=2, max_length=64)
    api_key: str = Field(..., min_length=6, max_length=256)
    machine_id: str = Field(..., min_length=2, max_length=64)
    operation: str = Field(..., min_length=2, max_length=120)
    parameters: Dict[str, Any] = Field(default_factory=dict)
    prompt_context: str = Field(default="", max_length=2000)
    nonce: Optional[str] = Field(default=None, max_length=128)
    client_timestamp: Optional[datetime] = None
    tool_name: Optional[str] = Field(default=None, max_length=120)
    is_simulated: bool = True


class RiskContribution(BaseModel):
    factor: str
    raw_score: float
    weight: float
    weighted_score: float
    detail: str


class RiskAnalysisRequest(BaseModel):
    agent_id: str
    machine_id: str
    operation: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    prompt_context: str = ""


class WhatIfRequest(BaseModel):
    agent_id: str
    machine_id: str
    operation: str
    parameters: Dict[str, Any] = Field(default_factory=dict)


class SensorSimRequest(BaseModel):
    machine_id: str
    mode: str = Field(
        ...,
        description="normal | temperature_fluctuation | gradual_overheating | pressure_fluctuation | excessive_vibration | machine_overload | sensor_tampering | abnormal_actuator | reset",
    )
    temperature: Optional[float] = None
    pressure: Optional[float] = None
    vibration: Optional[float] = None


class AttackSimRequest(BaseModel):
    scenario: str = Field(
        ...,
        description="prompt_injection | unauthorized_machine_access | privilege_misuse | dangerous_command | abnormal_frequency | sensor_manipulation | replay_attack | suspicious_tool_call",
    )
    agent_id: Optional[str] = None
    machine_id: Optional[str] = None


class ApprovalActionRequest(BaseModel):
    operator_id: str = Field(..., min_length=2, max_length=80)
    operator_token: str = Field(..., min_length=4, max_length=256)
    reason: str = Field(..., min_length=3, max_length=500)


class PolicyUpdateRequest(BaseModel):
    allow_threshold: Optional[float] = Field(default=None, ge=0, le=100)
    block_threshold: Optional[float] = Field(default=None, ge=0, le=100)
    replay_window_seconds: Optional[int] = Field(default=None, ge=10, le=3600)
    rate_limit_max_commands: Optional[int] = Field(default=None, ge=1, le=100)
    rate_limit_window_seconds: Optional[int] = Field(default=None, ge=1, le=300)
    weights: Optional[Dict[str, float]] = None


class MachineLimitsUpdateRequest(BaseModel):
    temp_limit: Optional[float] = Field(default=None, ge=20, le=500)
    pressure_limit: Optional[float] = Field(default=None, ge=0.5, le=100)
    vibration_limit: Optional[float] = Field(default=None, ge=0.5, le=50)


class DatasetPathUpdateRequest(BaseModel):
    path: str = Field(..., min_length=1, max_length=500)


class TrainDatasetsRequest(BaseModel):
    dataset_ids: List[str] = Field(..., min_length=1)
    sample_limit: Optional[int] = Field(default=None, ge=10, le=500000)
    image_size: int = Field(default=96, ge=32, le=512)
    batch_size: int = Field(default=16, ge=2, le=128)
    epochs: int = Field(default=5, ge=1, le=100)
    output_dir: Optional[str] = None
    overwrite: bool = True
    background: bool = True


class MaintenancePredictRequest(BaseModel):
    dataset_id: str = Field(..., pattern="^(ai4i|nasa_cmapss)$")
    sensor_data: Dict[str, Any] = Field(default_factory=dict)
