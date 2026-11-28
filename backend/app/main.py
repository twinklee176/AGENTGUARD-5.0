import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import Base, SessionLocal, engine
from app.ml.registry import sync_datasets_and_models
from app.routes.api import router as api_router
from app.services.seeder import seed_database
from app.services.ws_manager import ws_manager
from app.simulation.factory import step_factory_sensors


async def _sensor_telemetry_loop():
    """Background simulation ticker that updates virtual factory sensors every 2.5s."""
    while True:
        try:
            await asyncio.sleep(2.5)
            db = SessionLocal()
            try:
                updates = step_factory_sensors(db)
            finally:
                db.close()
            await ws_manager.broadcast("sensor_tick", {"machines": updates})
        except asyncio.CancelledError:
            break
        except Exception:
            await asyncio.sleep(2.5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_database(db)
        sync_datasets_and_models(db)
    finally:
        db.close()

    task = asyncio.create_task(_sensor_telemetry_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "The Industrial AI Trust & Security Gateway. "
        "Trust every command. Secure every machine. "
        "(Simulated Industry 5.0 Cybersecurity Prototype)"
    ),
    version="5.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/")
def root():
    return {
        "name": settings.APP_NAME,
        "tagline": settings.TAGLINE,
        "docs": "/docs",
        "health": "/api/status",
    }


@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            # Keep connection open; allow ping/pong text from client
            await websocket.receive_text()
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket)
    except Exception:
        await ws_manager.disconnect(websocket)
