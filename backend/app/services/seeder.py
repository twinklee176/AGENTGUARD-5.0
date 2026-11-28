"""Idempotent database seeder for AGENTGUARD 5.0."""

import json
import sys
from sqlalchemy.orm import Session

from app.config import BASE_DIR, settings

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml_training.dataset_discovery import DATASET_SPECS  # noqa: E402
from app.models.db_models import (
    Agent,
    AgentCredential,
    DatasetMetadata,
    Machine,
    MachinePermission,
    ModelMetadata,
)
from app.security.auth import hash_api_key
from app.simulation.agents import AGENT_DEFINITIONS
from app.simulation.factory import DEFAULT_MACHINES


def seed_database(db: Session):
    # Seed 4 virtual machines
    for d in DEFAULT_MACHINES:
        if not db.query(Machine).filter(Machine.machine_id == d["machine_id"]).first():
            db.add(Machine(**d))

    # Seed 3 AI agents, credentials, and RBAC permissions
    for a_def in AGENT_DEFINITIONS:
        agent = db.query(Agent).filter(Agent.agent_id == a_def["agent_id"]).first()
        if not agent:
            agent = Agent(
                agent_id=a_def["agent_id"],
                name=a_def["name"],
                role=a_def["role"],
                status=a_def["status"],
                behavior_risk_score=5.0,
                current_activity=a_def["current_activity"],
            )
            db.add(agent)
            db.flush()

        existing_cred = (
            db.query(AgentCredential)
            .filter(AgentCredential.agent_id == a_def["agent_id"])
            .first()
        )
        if not existing_cred:
            raw_key = a_def["demo_api_key"]
            db.add(
                AgentCredential(
                    agent_id=a_def["agent_id"],
                    key_prefix=raw_key[:10],
                    key_hash=hash_api_key(raw_key),
                    is_active=True,
                )
            )

        for m_id, ops in a_def["permissions"].items():
            perm = (
                db.query(MachinePermission)
                .filter(
                    MachinePermission.agent_id == a_def["agent_id"],
                    MachinePermission.machine_id == m_id,
                )
                .first()
            )
            if not perm:
                db.add(
                    MachinePermission(
                        agent_id=a_def["agent_id"],
                        machine_id=m_id,
                        allowed_operations_json=json.dumps(ops),
                    )
                )

    # Remove any legacy dataset IDs not in the 9 configured datasets
    valid_ids = {s["dataset_id"] for s in DATASET_SPECS}
    db.query(DatasetMetadata).filter(~DatasetMetadata.dataset_id.in_(valid_ids)).delete(synchronize_session=False)
    db.query(ModelMetadata).filter(~ModelMetadata.dataset_id.in_(valid_ids)).delete(synchronize_session=False)

    # Seed 9 Dataset & Model metadata placeholders (never fabricating availability or metrics)
    for spec in DATASET_SPECS:
        did = spec["dataset_id"]
        ds_path = str((settings.DATA_DIR / spec["canonical_dir"]).resolve())
        if not db.query(DatasetMetadata).filter(DatasetMetadata.dataset_id == did).first():
            db.add(
                DatasetMetadata(
                    dataset_id=did,
                    name=spec["name"],
                    dataset_type=spec["dataset_type"],
                    category=spec["category"],
                    official_source=spec["official_source"],
                    path=ds_path,
                    resolved_path=ds_path,
                    availability_status="NOT DOWNLOADED",
                    num_samples=0,
                    num_classes=0,
                    num_features=0,
                    categories_json=json.dumps(spec.get("expected_classes", [])),
                    preprocessing_status="PENDING",
                    selected_model=spec["default_model"],
                    training_status="NOT DOWNLOADED",
                    model_status="NOT TRAINED",
                    evaluation_json=json.dumps({"status": "NOT EVALUATED"}),
                )
            )
        model_id = f"model_{did}"
        if not db.query(ModelMetadata).filter(ModelMetadata.model_id == model_id).first():
            db.add(
                ModelMetadata(
                    model_id=model_id,
                    dataset_id=did,
                    name=f"{spec['name']} Model",
                    algorithm=spec["default_model"],
                    version="v1.0.0",
                    artifact_path=None,
                    status="NOT TRAINED",
                    is_loaded=True,
                    metrics_json=json.dumps({"status": "NOT EVALUATED"}),
                )
            )

    db.commit()
