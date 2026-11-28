"""Idempotent database seeder for AGENTGUARD 5.0."""

import json
from sqlalchemy.orm import Session

from app.config import settings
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


DATASET_DEFINITIONS = [
    {
        "dataset_id": "mvtec_ad",
        "name": "MVTec AD",
        "category": "Visual Surface Anomaly Detection",
        "official_source": "https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads",
        "algorithm": "PatchCore-Style Multi-Scale Feature Memory Bank",
        "model_id": "model_mvtec_ad",
        "model_name": "MVTec AD One-Class Surface Detector",
    },
    {
        "dataset_id": "visa",
        "name": "VisA",
        "category": "Multi-Category Visual Anomaly Detection",
        "official_source": "https://registry.opendata.aws/visa/",
        "algorithm": "Multi-Category Deep Feature Distance + Mahalanobis/kNN",
        "model_id": "model_visa",
        "model_name": "VisA Multi-Category Visual Anomaly Detector",
    },
    {
        "dataset_id": "mvtec_loco",
        "name": "MVTec LOCO AD",
        "category": "Logical & Structural Assembly Anomaly Detection",
        "official_source": "https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad",
        "algorithm": "Spatial Grid Structural + Logical Histogram Deviation",
        "model_id": "model_mvtec_loco",
        "model_name": "MVTec LOCO Logical Assembly Detector",
    },
    {
        "dataset_id": "hai",
        "name": "HAI",
        "category": "Industrial Sensor & Actuator Time-Series",
        "official_source": "https://github.com/icsdataset/hai",
        "algorithm": "Isolation Forest + Random Forest + PyTorch Autoencoder",
        "model_id": "model_hai",
        "model_name": "HAI ICS Time-Series Anomaly Detector",
    },
    {
        "dataset_id": "swat",
        "name": "SWaT",
        "category": "ICS Control-System Independent Validation",
        "official_source": "https://www.sutd.edu.sg/itrust/itrust-labs/datasets",
        "algorithm": "Chronological Isolation Forest + Supervised Validation",
        "model_id": "model_swat",
        "model_name": "SWaT ICS Validation Anomaly Detector",
    },
]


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

    # Seed 5 Dataset & Model metadata placeholders (never fabricating availability or metrics)
    for ds in DATASET_DEFINITIONS:
        ds_path = str((settings.DATA_DIR / ds["dataset_id"]).resolve())
        if not db.query(DatasetMetadata).filter(DatasetMetadata.dataset_id == ds["dataset_id"]).first():
            db.add(
                DatasetMetadata(
                    dataset_id=ds["dataset_id"],
                    name=ds["name"],
                    category=ds["category"],
                    official_source=ds["official_source"],
                    path=ds_path,
                    availability_status="NOT AVAILABLE",
                    num_samples=0,
                    num_features=0,
                    categories_json="[]",
                    preprocessing_status="PENDING",
                    training_status="TRAINING PENDING",
                    model_status="NOT TRAINED",
                    evaluation_json=json.dumps({"status": "NOT EVALUATED"}),
                )
            )
        if not db.query(ModelMetadata).filter(ModelMetadata.model_id == ds["model_id"]).first():
            db.add(
                ModelMetadata(
                    model_id=ds["model_id"],
                    dataset_id=ds["dataset_id"],
                    name=ds["model_name"],
                    algorithm=ds["algorithm"],
                    version="1.0.0",
                    artifact_path=None,
                    status="NOT TRAINED",
                    metrics_json=json.dumps({"status": "NOT EVALUATED"}),
                )
            )

    db.commit()
