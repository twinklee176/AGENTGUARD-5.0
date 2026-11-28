from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from app.database import Base


def utcnow():
    return datetime.now(timezone.utc)


class Agent(Base):
    __tablename__ = "agents"

    agent_id = Column(String(64), primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    role = Column(String(80), nullable=False)
    status = Column(String(40), default="ACTIVE", nullable=False)
    behavior_risk_score = Column(Float, default=5.0, nullable=False)
    current_activity = Column(String(255), default="Idle monitoring", nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class AgentCredential(Base):
    __tablename__ = "agent_credentials"

    id = Column(Integer, primary_key=True, autoincrement=True)
    agent_id = Column(String(64), ForeignKey("agents.agent_id"), nullable=False, index=True)
    key_prefix = Column(String(24), nullable=False)
    key_hash = Column(String(128), nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    last_used_at = Column(DateTime(timezone=True), nullable=True)


class Machine(Base):
    __tablename__ = "machines"

    machine_id = Column(String(64), primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    machine_type = Column(String(80), nullable=False)
    status = Column(String(40), default="RUNNING", nullable=False)
    temperature = Column(Float, default=55.0, nullable=False)
    pressure = Column(Float, default=2.2, nullable=False)
    vibration = Column(Float, default=1.1, nullable=False)
    operating_condition = Column(String(40), default="NORMAL", nullable=False)
    temp_limit = Column(Float, default=95.0, nullable=False)
    pressure_limit = Column(Float, default=6.0, nullable=False)
    vibration_limit = Column(Float, default=4.5, nullable=False)
    current_requested_operation = Column(String(255), default="None", nullable=False)
    is_tampered = Column(Boolean, default=False, nullable=False)
    anomaly_score = Column(Float, default=0.04, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class MachinePermission(Base):
    __tablename__ = "machine_permissions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    agent_id = Column(String(64), ForeignKey("agents.agent_id"), nullable=False, index=True)
    machine_id = Column(String(64), ForeignKey("machines.machine_id"), nullable=False, index=True)
    allowed_operations_json = Column(Text, nullable=False, default="[]")


class SensorReading(Base):
    __tablename__ = "sensor_readings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    machine_id = Column(String(64), ForeignKey("machines.machine_id"), nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    temperature = Column(Float, nullable=False)
    pressure = Column(Float, nullable=False)
    vibration = Column(Float, nullable=False)
    anomaly_score = Column(Float, default=0.0, nullable=False)
    is_anomalous = Column(Boolean, default=False, nullable=False)
    is_tampered = Column(Boolean, default=False, nullable=False)
    source = Column(String(64), default="SIMULATOR", nullable=False)


class Command(Base):
    __tablename__ = "commands"

    command_id = Column(String(64), primary_key=True, index=True)
    agent_id = Column(String(64), nullable=False, index=True)
    machine_id = Column(String(64), nullable=False, index=True)
    operation = Column(String(120), nullable=False)
    parameters_json = Column(Text, default="{}", nullable=False)
    prompt_context = Column(Text, default="", nullable=False)
    nonce = Column(String(128), nullable=True, index=True)
    client_timestamp = Column(DateTime(timezone=True), nullable=True)
    status = Column(String(40), default="EVALUATED", nullable=False)
    decision = Column(String(40), nullable=False)
    risk_score = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    executed_at = Column(DateTime(timezone=True), nullable=True)


class SecurityEvent(Base):
    __tablename__ = "security_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(64), unique=True, nullable=False, index=True)
    event_type = Column(String(80), nullable=False)
    category = Column(String(80), nullable=False)
    severity = Column(String(32), nullable=False)
    agent_id = Column(String(64), nullable=True, index=True)
    machine_id = Column(String(64), nullable=True, index=True)
    command_id = Column(String(64), nullable=True, index=True)
    title = Column(String(200), nullable=False)
    description = Column(Text, nullable=False)
    evidence_json = Column(Text, default="[]", nullable=False)
    risk_score = Column(Float, default=0.0, nullable=False)
    decision = Column(String(40), nullable=False)
    is_simulated = Column(Boolean, default=True, nullable=False)
    detection_source = Column(String(80), default="GATEWAY_POLICY", nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)


class RiskAssessment(Base):
    __tablename__ = "risk_assessments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    command_id = Column(String(64), nullable=False, index=True)
    agent_id = Column(String(64), nullable=False)
    machine_id = Column(String(64), nullable=False)
    total_score = Column(Float, nullable=False)
    auth_risk = Column(Float, nullable=False)
    behavior_risk = Column(Float, nullable=False)
    machine_condition_risk = Column(Float, nullable=False)
    command_severity_risk = Column(Float, nullable=False)
    sensor_anomaly_risk = Column(Float, nullable=False)
    weights_json = Column(Text, default="{}", nullable=False)
    factors_json = Column(Text, default="[]", nullable=False)
    explanation = Column(Text, nullable=False)
    recommendation = Column(String(80), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)


class HumanApproval(Base):
    __tablename__ = "human_approvals"

    id = Column(Integer, primary_key=True, autoincrement=True)
    command_id = Column(String(64), unique=True, nullable=False, index=True)
    agent_id = Column(String(64), nullable=False)
    machine_id = Column(String(64), nullable=False)
    operation = Column(String(120), nullable=False)
    parameters_json = Column(Text, default="{}", nullable=False)
    machine_snapshot_json = Column(Text, default="{}", nullable=False)
    risk_score = Column(Float, nullable=False)
    evidence_json = Column(Text, default="[]", nullable=False)
    status = Column(String(32), default="PENDING", nullable=False, index=True)
    operator_id = Column(String(80), nullable=True)
    decision_reason = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow, nullable=False)
    resolved_at = Column(DateTime(timezone=True), nullable=True)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), default=utcnow, nullable=False, index=True)
    event_id = Column(String(64), nullable=False, index=True)
    agent_id = Column(String(64), nullable=True, index=True)
    machine_id = Column(String(64), nullable=True, index=True)
    operation = Column(String(120), nullable=False)
    risk_score = Column(Float, default=0.0, nullable=False)
    decision = Column(String(40), nullable=False)
    evidence_json = Column(Text, default="[]", nullable=False)
    operator_id = Column(String(80), nullable=True)
    approval_status = Column(String(40), nullable=True)
    details = Column(Text, default="", nullable=False)


class DatasetMetadata(Base):
    __tablename__ = "dataset_metadata"

    dataset_id = Column(String(64), primary_key=True)
    name = Column(String(120), nullable=False)
    dataset_type = Column(String(64), default="visual_classification", nullable=False)
    category = Column(String(80), nullable=False)
    official_source = Column(String(255), nullable=False)
    path = Column(String(500), nullable=False)
    resolved_path = Column(String(500), default="", nullable=False)
    availability_status = Column(String(40), default="NOT DOWNLOADED", nullable=False)
    status_reason = Column(Text, default="", nullable=False)
    next_action = Column(Text, default="", nullable=False)
    size_mb = Column(Float, default=0.0, nullable=False)
    num_samples = Column(Integer, default=0, nullable=False)
    num_classes = Column(Integer, default=0, nullable=False)
    class_distribution_json = Column(Text, default="{}", nullable=False)
    num_features = Column(Integer, default=0, nullable=False)
    train_count = Column(Integer, default=0, nullable=False)
    val_count = Column(Integer, default=0, nullable=False)
    test_count = Column(Integer, default=0, nullable=False)
    annotations_available = Column(Boolean, default=False, nullable=False)
    annotation_detail = Column(String(255), default="None", nullable=False)
    categories_json = Column(Text, default="[]", nullable=False)
    preprocessing_status = Column(String(40), default="PENDING", nullable=False)
    selected_model = Column(String(120), default="", nullable=False)
    training_status = Column(String(40), default="NOT STARTED", nullable=False)
    model_status = Column(String(40), default="NOT TRAINED", nullable=False)
    is_sampled = Column(Boolean, default=False, nullable=False)
    evaluation_json = Column(Text, default="{}", nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class ModelMetadata(Base):
    __tablename__ = "model_metadata"

    model_id = Column(String(64), primary_key=True)
    dataset_id = Column(String(64), nullable=False, index=True)
    name = Column(String(120), nullable=False)
    algorithm = Column(String(120), nullable=False)
    version = Column(String(32), default="v1.0.0", nullable=False)
    artifact_path = Column(String(500), nullable=True)
    confusion_matrix_path = Column(String(500), nullable=True)
    status = Column(String(40), default="NOT TRAINED", nullable=False)
    is_loaded = Column(Boolean, default=True, nullable=False)
    is_sampled = Column(Boolean, default=False, nullable=False)
    duration_seconds = Column(Float, nullable=True)
    metrics_json = Column(Text, default="{}", nullable=False)
    last_trained_at = Column(DateTime(timezone=True), nullable=True)
