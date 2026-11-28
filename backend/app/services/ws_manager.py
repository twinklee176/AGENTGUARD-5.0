import asyncio
import json
from typing import Any, Dict, List
from fastapi import WebSocket


class WebSocketManager:
    """Manages active dashboard WebSocket connections for real-time telemetry and alerts."""

    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        async with self._lock:
            self.active_connections.append(websocket)

    async def disconnect(self, websocket: WebSocket):
        async with self._lock:
            if websocket in self.active_connections:
                self.active_connections.remove(websocket)

    async def broadcast(self, event_type: str, payload: Dict[str, Any]):
        if not self.active_connections:
            return
        message = json.dumps({"type": event_type, "data": payload}, default=str)
        disconnected: List[WebSocket] = []
        async with self._lock:
            connections = list(self.active_connections)
        for conn in connections:
            try:
                await conn.send_text(message)
            except Exception:
                disconnected.append(conn)
        if disconnected:
            async with self._lock:
                for conn in disconnected:
                    if conn in self.active_connections:
                        self.active_connections.remove(conn)


ws_manager = WebSocketManager()
