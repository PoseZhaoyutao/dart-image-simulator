"""WebSocket endpoint that streams an experiment's log lines (backlog + live)."""
from __future__ import annotations

import asyncio
import queue

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()


@router.websocket("/ws/experiments/{eid}/logs")
async def stream_logs(websocket: WebSocket, eid: int):
    await websocket.accept()
    bus = websocket.app.state.bus
    q = bus.subscribe(eid)
    try:
        while True:
            try:
                line = q.get_nowait()
                await websocket.send_text(line)
            except queue.Empty:
                await asyncio.sleep(0.1)
    except WebSocketDisconnect:
        pass
    finally:
        bus.unsubscribe(eid, q)
