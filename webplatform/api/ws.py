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
                while True:
                    line = q.get_nowait()
                    await websocket.send_text(line)
            except queue.Empty:
                pass
            # Briefly wait for a client message; this is how we detect a close
            # on an otherwise idle stream. Timeout just means "no news, keep going".
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=0.2)
            except asyncio.TimeoutError:
                continue
            # A raw receive() surfaces the close as a disconnect message (it does
            # not raise), so detect it explicitly and stop streaming.
            if message["type"] == "websocket.disconnect":
                break
    except WebSocketDisconnect:
        pass
    finally:
        bus.unsubscribe(eid, q)
