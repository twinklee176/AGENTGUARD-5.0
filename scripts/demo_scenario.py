"""Repeatable CLI demonstration script for AGENTGUARD 5.0."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.config import settings
from app.database import Base, SessionLocal, engine
from app.services.seeder import seed_database
from app.simulation.attacks import run_hackathon_demo_sequence


if __name__ == "__main__":
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_database(db)
        result = run_hackathon_demo_sequence(db, operator_token=settings.OPERATOR_TOKEN)
        print(json.dumps(result, indent=2, default=str))
    finally:
        db.close()
