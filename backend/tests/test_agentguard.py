"""Comprehensive automated test suite for AGENTGUARD 5.0."""

import io
import json
from datetime import datetime, timedelta, timezone
import sys
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import BASE_DIR, settings
from app.database import Base, SessionLocal, engine, ensure_metadata_schema
from app.main import app

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml_training.dataset_discovery import discover_all_datasets
from ml_training.nasa_rul_training import predict_nasa_rul, train_nasa_cmapss
from ml_training.object_detection_training import predict_gc10det, train_gc10det
from ml_training.sensor_classification_training import predict_sensor_failure, train_sensor_classification
from ml_training.visual_classification_training import predict_visual_classification, train_visual_classification
from app.models.db_models import AuditLog, Machine
from app.security.auth import rate_limiter, replay_protector
from app.services.seeder import seed_database
from app.simulation.agents import DEMO_API_KEYS
from app.simulation.factory import reset_factory_defaults


@pytest.fixture(autouse=True)
def clean_state():
    Base.metadata.drop_all(bind=engine)
    ensure_metadata_schema()
    rate_limiter.reset()
    replay_protector.reset()
    db = SessionLocal()
    try:
        seed_database(db)
        reset_factory_defaults(db)
    finally:
        db.close()
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_1_and_2_agent_authentication(client):
    # 1. Valid agent authentication
    r_ok = client.post(
        "/api/agents/authenticate",
        json={"agent_id": "AGENT_01", "api_key": DEMO_API_KEYS["AGENT_01"]},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["authenticated"] is True

    # 2. Invalid authentication (valid agent_id, wrong api_key)
    r_bad = client.post(
        "/api/agents/authenticate",
        json={"agent_id": "AGENT_01", "api_key": "wrong-key-123"},
    )
    assert r_bad.status_code == 401


def test_3_to_7_authorization_and_dangerous_commands(client):
    # 3 & 5. Authorized machine & valid operation -> ALLOW
    res_allow = client.post(
        "/api/command",
        json={
            "agent_id": "AGENT_01",
            "api_key": DEMO_API_KEYS["AGENT_01"],
            "machine_id": "MACHINE_01",
            "operation": "set_temperature",
            "parameters": {"target_temperature": 67.5},
            "nonce": "n-allow-1",
            "client_timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )
    assert res_allow.status_code == 200
    data_allow = res_allow.json()
    assert data_allow["decision"] == "ALLOW"
    assert data_allow["status"] == "EXECUTED"

    # 4. Unauthorized machine access (AGENT_03 -> MACHINE_02) -> BLOCK
    res_unauth_m = client.post(
        "/api/command",
        json={
            "agent_id": "AGENT_03",
            "api_key": DEMO_API_KEYS["AGENT_03"],
            "machine_id": "MACHINE_02",
            "operation": "set_pressure",
            "parameters": {"target_pressure": 4.0},
            "nonce": "n-unauth-m",
        },
    )
    assert res_unauth_m.status_code == 200
    assert res_unauth_m.json()["decision"] == "BLOCK"
    assert res_unauth_m.json()["status"] == "BLOCKED"

    # 6. Unauthorized operation / Privilege Misuse (AGENT_01 -> run_calibration on MACHINE_01) -> BLOCK
    res_priv = client.post(
        "/api/command",
        json={
            "agent_id": "AGENT_01",
            "api_key": DEMO_API_KEYS["AGENT_01"],
            "machine_id": "MACHINE_01",
            "operation": "run_calibration",
            "parameters": {},
            "nonce": "n-priv-1",
        },
    )
    assert res_priv.json()["decision"] == "BLOCK"

    # 7. Dangerous command value (Boiler 125C > 95C limit) -> BLOCK & machine temperature unchanged
    res_dang = client.post(
        "/api/command",
        json={
            "agent_id": "AGENT_01",
            "api_key": DEMO_API_KEYS["AGENT_01"],
            "machine_id": "MACHINE_01",
            "operation": "increase_temperature",
            "parameters": {"target_temperature": 125.0},
            "nonce": "n-dang-1",
        },
    )
    assert res_dang.json()["decision"] == "BLOCK"
    machines = client.get("/api/machines").json()["machines"]
    boiler = next(m for m in machines if m["machine_id"] == "MACHINE_01")
    assert boiler["temperature"] == 67.5


def test_8_abnormal_sensor_conditions(client):
    res = client.post(
        "/api/sensors/simulate",
        json={"machine_id": "MACHINE_01", "mode": "gradual_overheating"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["anomaly_score"] >= 0.65
    assert body["operating_condition"] == "OVERHEATING"

    threats = client.get("/api/threats").json()["threats"]
    assert any(t["event_type"] == "SENSOR_ANOMALY" for t in threats)


def test_9_suspicious_command_frequency(client):
    last_res = None
    for i in range(10):
        last_res = client.post(
            "/api/command",
            json={
                "agent_id": "AGENT_01",
                "api_key": DEMO_API_KEYS["AGENT_01"],
                "machine_id": "MACHINE_03",
                "operation": "read_telemetry",
                "parameters": {},
                "nonce": f"freq-{i}",
            },
        )
    assert last_res.status_code == 200
    assert last_res.json()["decision"] == "BLOCK"
    assert any("frequency" in e.lower() or "rate" in e.lower() for e in last_res.json()["evidence"])


def test_10_replay_attack(client):
    now = datetime.now(timezone.utc)
    payload = {
        "agent_id": "AGENT_02",
        "api_key": DEMO_API_KEYS["AGENT_02"],
        "machine_id": "MACHINE_02",
        "operation": "read_telemetry",
        "parameters": {},
        "nonce": "shared-nonce-999",
        "client_timestamp": now.isoformat(),
    }
    r1 = client.post("/api/command", json=payload)
    assert r1.json()["decision"] == "ALLOW"

    # Replay same nonce + stale timestamp
    payload["client_timestamp"] = (now - timedelta(minutes=10)).isoformat()
    r2 = client.post("/api/command", json=payload)
    assert r2.json()["decision"] == "BLOCK"
    assert any("replay" in e.lower() for e in r2.json()["evidence"])


def test_11_and_12_human_approval_and_rejection_prevention(client):
    # Trigger borderline command near limit (87C on Boiler limit 95C) -> HUMAN_APPROVAL
    r_pend = client.post(
        "/api/command",
        json={
            "agent_id": "AGENT_01",
            "api_key": DEMO_API_KEYS["AGENT_01"],
            "machine_id": "MACHINE_01",
            "operation": "increase_temperature",
            "parameters": {"target_temperature": 87.0},
            "nonce": "n-borderline-1",
        },
    )
    assert r_pend.json()["decision"] == "HUMAN_APPROVAL"
    assert r_pend.json()["status"] == "PENDING_APPROVAL"

    # Verify machine did NOT execute yet
    boiler_before = next(
        m for m in client.get("/api/machines").json()["machines"] if m["machine_id"] == "MACHINE_01"
    )
    assert boiler_before["temperature"] < 75.0

    approvals = client.get("/api/approvals").json()["approvals"]
    pending_id = approvals[0]["id"]

    # Wrong operator token must fail
    r_bad_tok = client.post(
        f"/api/approvals/{pending_id}/reject",
        json={"operator_id": "OP_1", "operator_token": "invalid-tok", "reason": "Test"},
    )
    assert r_bad_tok.status_code == 403

    # 12. Reject with valid operator token -> machine still untouched
    r_rej = client.post(
        f"/api/approvals/{pending_id}/reject",
        json={"operator_id": "OP_1", "operator_token": settings.OPERATOR_TOKEN, "reason": "Too risky"},
    )
    assert r_rej.status_code == 200
    assert r_rej.json()["status"] == "REJECTED"
    boiler_after_rej = next(
        m for m in client.get("/api/machines").json()["machines"] if m["machine_id"] == "MACHINE_01"
    )
    assert boiler_after_rej["temperature"] < 75.0

    # 11. Now queue another borderline command and APPROVE it
    r_pend2 = client.post(
        "/api/command",
        json={
            "agent_id": "AGENT_01",
            "api_key": DEMO_API_KEYS["AGENT_01"],
            "machine_id": "MACHINE_01",
            "operation": "increase_temperature",
            "parameters": {"target_temperature": 86.0},
            "nonce": "n-borderline-2",
        },
    )
    assert r_pend2.json()["decision"] == "HUMAN_APPROVAL"
    approvals2 = client.get("/api/approvals").json()["approvals"]
    pending_id2 = next(a["id"] for a in approvals2 if a["status"] == "PENDING")

    r_app = client.post(
        f"/api/approvals/{pending_id2}/approve",
        json={"operator_id": "OP_1", "operator_token": settings.OPERATOR_TOKEN, "reason": "Verified safe batch"},
    )
    assert r_app.status_code == 200
    assert r_app.json()["status"] == "APPROVED"
    boiler_after_app = next(
        m for m in client.get("/api/machines").json()["machines"] if m["machine_id"] == "MACHINE_01"
    )
    assert boiler_after_app["temperature"] == 86.0


def test_13_and_14_audit_log_persistence_and_api_integration(client):
    client.post("/api/attacks/simulate", json={"scenario": "prompt_injection"})
    client.post(
        "/api/simulation/what-if",
        json={
            "agent_id": "AGENT_01",
            "machine_id": "MACHINE_01",
            "operation": "increase_temperature",
            "parameters": {"target_temperature": 120.0},
        },
    )
    logs_resp = client.get("/api/logs")
    assert logs_resp.status_code == 200
    logs = logs_resp.json()["logs"]
    assert len(logs) >= 1

    # Verify persistence via fresh SQLAlchemy session
    db = SessionLocal()
    try:
        assert db.query(AuditLog).count() >= 1
    finally:
        db.close()

    assert client.get("/api/status").status_code == 200
    assert client.get("/api/agents").status_code == 200
    ds_resp = client.get("/api/datasets")
    assert ds_resp.status_code == 200
    ds_ids = {d["dataset_id"] for d in ds_resp.json()["datasets"]}
    assert ds_ids == {"neu_surface_defect", "gc10det", "ai4i", "nasa_cmapss"}
    assert client.get("/api/models").status_code == 200
    assert client.get("/api/sensors").status_code == 200
    assert client.get("/api/reports/training").status_code == 200

    # Ensure sensor datasets cannot be routed to visual image inspection
    bad_vis = client.post(
        "/api/inspection/predict",
        data={"dataset_id": "ai4i"},
        files={"file": ("test.png", b"fake-img", "image/png")},
    )
    assert bad_vis.status_code == 400


def test_15_and_16_ml_pipelines_training_loading_and_inference():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # 1) NEU Surface Defect temp sample (Image Classification + Grad-CAM)
        neu_dir = tmp_path / "data" / "neu_surface_defect"
        for cls_name, color in [("crazing", (120, 120, 120)), ("scratches", (40, 200, 200))]:
            (neu_dir / "train" / "images" / cls_name).mkdir(parents=True)
            (neu_dir / "validation" / "images" / cls_name).mkdir(parents=True)
            for i in range(4):
                img = np.full((64, 64, 3), color, dtype=np.uint8)
                cv2.imwrite(str(neu_dir / "train" / "images" / cls_name / f"{cls_name}_{i}.jpg"), img)
            for i in range(2):
                img = np.full((64, 64, 3), color, dtype=np.uint8)
                cv2.imwrite(str(neu_dir / "validation" / "images" / cls_name / f"{cls_name}_v{i}.jpg"), img)

        neu_model_dir = tmp_path / "models" / "neu_surface_defect"
        res_neu = train_visual_classification(
            "neu_surface_defect", neu_dir, neu_model_dir, image_size=64, batch_size=4, epochs=2
        )
        assert Path(res_neu["artifact_path"]).exists()
        _, enc = cv2.imencode(".png", np.full((64, 64, 3), (120, 120, 120), dtype=np.uint8))
        pred_neu = predict_visual_classification(enc.tobytes(), neu_model_dir)
        assert pred_neu["model_available"] is True
        assert "heatmap_data_url" in pred_neu

        # 2) GC10-DET temp sample (Object Detection with VOC XML)
        gc_dir = tmp_path / "data" / "gc10det"
        (gc_dir / "images").mkdir(parents=True)
        (gc_dir / "annotations").mkdir(parents=True)
        for i in range(8):
            img = np.full((64, 64, 3), 180, dtype=np.uint8)
            cv2.rectangle(img, (10, 10), (40, 40), (20, 20, 220), -1)
            cv2.imwrite(str(gc_dir / "images" / f"gc_{i}.jpg"), img)
            xml_txt = (
                "<annotation><size><width>64</width><height>64</height></size>"
                "<object><name>crease</name><bndbox><xmin>10</xmin><ymin>10</ymin>"
                "<xmax>40</xmax><ymax>40</ymax></bndbox></object></annotation>"
            )
            (gc_dir / "annotations" / f"gc_{i}.xml").write_text(xml_txt, encoding="utf-8")

        gc_model_dir = tmp_path / "models" / "gc10det"
        res_gc = train_gc10det("gc10det", gc_dir, gc_model_dir, image_size=64, batch_size=4, epochs=2)
        assert Path(res_gc["artifact_path"]).exists()
        pred_gc = predict_gc10det(enc.tobytes(), gc_model_dir)
        assert pred_gc["model_available"] is True
        assert "bounding_boxes" in pred_gc

        # 3) AI4I 2020 Predictive Maintenance temp CSV (Sensor Classification)
        ai4i_dir = tmp_path / "data" / "ai4i"
        ai4i_dir.mkdir(parents=True)
        rng = np.random.default_rng(7)
        n_rows = 60
        fail_flags = [0] * 45 + [1] * 15
        df_ai4i = pd.DataFrame(
            {
                "UDI": range(1, n_rows + 1),
                "Product ID": [f"M{i}" for i in range(n_rows)],
                "Type": ["M"] * n_rows,
                "Air temperature [K]": rng.normal(300.0, 2.0, n_rows),
                "Process temperature [K]": rng.normal(310.0, 2.0, n_rows),
                "Rotational speed [rpm]": rng.normal(1500, 100, n_rows),
                "Torque [Nm]": [35.0] * 45 + [70.0] * 15,
                "Tool wear [min]": [50] * 45 + [210] * 15,
                "Machine failure": fail_flags,
            }
        )
        df_ai4i.to_csv(ai4i_dir / "ai4i2020.csv", index=False)
        ai4i_model_dir = tmp_path / "models" / "ai4i"
        res_ai4i = train_sensor_classification("ai4i", ai4i_dir, ai4i_model_dir)
        assert Path(res_ai4i["artifact_path"]).exists()
        pred_ai4i = predict_sensor_failure({"Type": "M", "Torque [Nm]": 72.0, "Tool wear [min]": 220}, ai4i_model_dir)
        assert pred_ai4i["model_available"] is True
        assert "failure_probability" in pred_ai4i

        # 4) NASA CMAPSS temp TXT (Engine-Level RUL Regression)
        nasa_dir = tmp_path / "data" / "nasa_cmapss"
        nasa_dir.mkdir(parents=True)
        rows = []
        for unit in range(1, 7):
            for cyc in range(1, 21):
                vals = [unit, cyc, 0.001, 0.0002, 100.0] + [float(500 + cyc * 0.5 + i) for i in range(21)]
                rows.append(" ".join(str(v) for v in vals))
        (nasa_dir / "train_FD001.txt").write_text("\n".join(rows), encoding="utf-8")
        nasa_model_dir = tmp_path / "models" / "nasa_cmapss"
        res_nasa = train_nasa_cmapss("nasa_cmapss", nasa_dir, nasa_model_dir)
        assert Path(res_nasa["artifact_path"]).exists()
        pred_nasa = predict_nasa_rul({"time_cycles": 15, "sensor_1": 507.0}, nasa_model_dir)
        assert pred_nasa["model_available"] is True
        assert "predicted_rul_cycles" in pred_nasa

        # Discovery check returns exactly 4 datasets
        disc = discover_all_datasets(tmp_path / "data")
        assert len(disc["datasets"]) == 4


def test_17_websocket_event_delivery(client):
    with client.websocket_connect("/ws/events") as ws:
        res = client.post("/api/attacks/simulate", json={"scenario": "dangerous_command"})
        assert res.status_code == 200
        msg = json.loads(ws.receive_text())
        assert msg["type"] == "attack_simulated"
        assert msg["data"]["decision"] == "BLOCK"
