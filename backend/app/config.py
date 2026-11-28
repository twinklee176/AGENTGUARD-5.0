import os
from pathlib import Path
from typing import Dict, List
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = BASE_DIR / "backend"


class RiskWeights(BaseModel):
    authorization: float = 0.25
    agent_behavior: float = 0.20
    machine_condition: float = 0.20
    command_severity: float = 0.20
    sensor_anomaly: float = 0.15


class SecurityPolicyConfig(BaseModel):
    allow_threshold: float = 35.0
    block_threshold: float = 75.0
    replay_window_seconds: int = 300
    rate_limit_max_commands: int = 8
    rate_limit_window_seconds: int = 15
    weights: RiskWeights = RiskWeights()


class Settings:
    APP_NAME: str = "AGENTGUARD 5.0"
    TAGLINE: str = "Trust every command. Secure every machine."
    ENV: str = os.getenv("AGENTGUARD_ENV", "development")
    DATABASE_URL: str = os.getenv(
        "AGENTGUARD_DATABASE_URL",
        f"sqlite:///{(BACKEND_DIR / 'agentguard.db').as_posix()}",
    )
    OPERATOR_TOKEN: str = os.getenv(
        "AGENTGUARD_OPERATOR_TOKEN", "operator-demo-token-change-me"
    )
    AGENT_KEY_PEPPER: str = os.getenv(
        "AGENTGUARD_AGENT_KEY_PEPPER", "agentguard-dev-pepper-change-in-prod"
    )
    DATA_DIR: Path = Path(os.getenv("AGENTGUARD_DATA_DIR", str(BASE_DIR / "data")))
    MODELS_DIR: Path = Path(
        os.getenv("AGENTGUARD_MODELS_DIR", str(BASE_DIR / "models"))
    )
    CORS_ORIGINS: List[str] = os.getenv(
        "AGENTGUARD_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")


settings = Settings()
runtime_policy = SecurityPolicyConfig()
