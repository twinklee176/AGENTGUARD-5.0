"""Comprehensive automated test suite for AGENTGUARD 5.0."""

import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.database import Base, SessionLocal, engine
from app.main import app
from app.ml.hai.pipeline import train_and_evaluate_hai
from app.ml.swat.pipeline import train_and_evaluate_swat
from app.ml.visual.mvtec_ad import predict_mvtec_ad, train_and_evaluate_mvtec_ad
from app.ml.visual.mvtec_loco import predict_mvtec_loco, train_and_evaluate_mvtec_loco
from app.ml.visual.visa import predict_visa, train_and_evaluate_visa
from app.models.db_models import AuditLog, Machine
from app.security.auth import rate_limiter, replay_protector
from app.services.seeder import seed_database
from app.simulation.agents import DEMO_API_KEYS
from app.simulation.factory import reset_factory_defaults


@pytest.fixture(autouse=True)
def clean_state():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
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
    assert client.get("/api/datasets").status_code == 200
    assert client.get("/api/models").status_code == 200
    assert client.get("/api/sensors").status_code == 200


def test_15_and_16_ml_pipelines_training_loading_and_inference():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        models_dir = tmp_path / "models"

        # 1) MVTec AD temp sample
        mvtec_dir = tmp_path / "mvtec_ad" / "screw"
        (mvtec_dir / "train" / "good").mkdir(parents=True)
        (mvtec_dir / "test" / "good").mkdir(parents=True)
        (mvtec_dir / "test" / "scratch").mkdir(parents=True)
        for i in range(4):
            img = np.full((128, 128, 3), 180, dtype=np.uint8)
            cv2.circle(img, (64, 64), 24, (90, 90, 90), -1)
            cv2.imwrite(str(mvtec_dir / "train" / "good" / f"g_{i}.png"), img)
        cv2.imwrite(str(mvtec_dir / "test" / "good" / "tg_0.png"), img)
        bad_img = img.copy()
        cv2.line(bad_img, (10, 10), (110, 110), (0, 0, 255), 4)
        cv2.imwrite(str(mvtec_dir / "test" / "scratch" / "tb_0.png"), bad_img)

        res_mv = train_and_evaluate_mvtec_ad(tmp_path / "mvtec_ad", models_dir, category="screw")
        assert Path(res_mv["artifact_path"]).exists()
        _, enc = cv2.imencode(".png", bad_img)
        pred_mv = predict_mvtec_ad(enc.tobytes(), models_dir, category="screw")
        assert pred_mv["model_available"] is True
        assert "heatmap_data_url" in pred_mv

        # 2) VisA temp sample
        visa_dir = tmp_path / "visa" / "pcb1" / "Data" / "Images"
        (visa_dir / "Normal").mkdir(parents=True)
        (visa_dir / "Anomaly").mkdir(parents=True)
        for i in range(4):
            cv2.imwrite(str(visa_dir / "Normal" / f"n_{i}.png"), img)
        cv2.imwrite(str(visa_dir / "Anomaly" / "a_0.png"), bad_img)
        res_va = train_and_evaluate_visa(tmp_path / "visa", models_dir)
        assert Path(res_va["artifact_path"]).exists()
        pred_va = predict_visa(enc.tobytes(), models_dir, category="pcb1")
        assert pred_va["model_available"] is True

        # 3) MVTec LOCO temp sample
        loco_dir = tmp_path / "mvtec_loco" / "breakfast_box"
        (loco_dir / "train" / "good").mkdir(parents=True)
        (loco_dir / "test" / "good").mkdir(parents=True)
        (loco_dir / "test" / "logical_anomalies").mkdir(parents=True)
        for i in range(4):
            cv2.imwrite(str(loco_dir / "train" / "good" / f"l_{i}.png"), img)
        cv2.imwrite(str(loco_dir / "test" / "good" / "lg_0.png"), img)
        empty_img = np.full((128, 128, 3), 245, dtype=np.uint8)
        cv2.imwrite(str(loco_dir / "test" / "logical_anomalies" / "la_0.png"), empty_img)
        res_lo = train_and_evaluate_mvtec_loco(tmp_path / "mvtec_loco", models_dir)
        assert Path(res_lo["artifact_path"]).exists()
        _, enc_empty = cv2.imencode(".png", empty_img)
        pred_lo = predict_mvtec_loco(enc_empty.tobytes(), models_dir)
        assert pred_lo["model_available"] is True

        # 4) HAI temp CSV
        hai_dir = tmp_path / "hai"
        hai_dir.mkdir()
        rng = np.random.default_rng(1)
        df_hai = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=120, freq="s").astype(str),
                "P1_PIT01": rng.normal(10.0, 0.2, 120),
                "P1_TIT01": rng.normal(50.0, 0.5, 120),
                "attack": [0] * 90 + [1] * 30,
            }
        )
        df_hai.loc[90:, "P1_PIT01"] += 8.0
        df_hai.to_csv(hai_dir / "hai_sample.csv", index=False)
        res_hai = train_and_evaluate_hai(hai_dir, models_dir)
        assert Path(res_hai["artifact_path"]).exists()
        assert "isolation_forest" in res_hai["metrics"]

        # 5) SWaT temp CSV
        swat_dir = tmp_path / "swat"
        swat_dir.mkdir()
        df_swat = pd.DataFrame(
            {
                "Timestamp": pd.date_range("2026-01-01", periods=100, freq="s").astype(str),
                "FIT101": rng.normal(2.5, 0.1, 100),
                "LIT101": rng.normal(500.0, 4.0, 100),
                "Normal/Attack": ["Normal"] * 75 + ["Attack"] * 25,
            }
        )
        df_swat.loc[75:, "FIT101"] += 5.0
        df_swat.to_csv(swat_dir / "swat_sample.csv", index=False)
        res_swat = train_and_evaluate_swat(swat_dir, models_dir)
        assert Path(res_swat["artifact_path"]).exists()
        assert "isolation_forest" in res_swat["metrics"]


def test_17_websocket_event_delivery(client):
    with client.websocket_connect("/ws/events") as ws:
        res = client.post("/api/attacks/simulate", json={"scenario": "dangerous_command"})
        assert res.status_code == 200
        msg = json.loads(ws.receive_text())
        assert msg["type"] == "attack_simulated"
        assert msg["data"]["decision"] == "BLOCK"
