from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import settings

connect_args = (
    {"check_same_thread": False} if settings.DATABASE_URL.startswith("sqlite") else {}
)

engine = create_engine(
    settings.DATABASE_URL,
    connect_args=connect_args,
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def ensure_metadata_schema():
    """Safely migrate dataset_metadata / model_metadata if older prototype schema exists."""
    inspector = inspect(engine)
    if "dataset_metadata" in inspector.get_table_names():
        cols = {c["name"] for c in inspector.get_columns("dataset_metadata")}
        if "dataset_type" not in cols:
            with engine.begin() as conn:
                conn.execute(text("DROP TABLE IF EXISTS dataset_metadata"))
                conn.execute(text("DROP TABLE IF EXISTS model_metadata"))
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
