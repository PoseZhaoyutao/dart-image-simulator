import time

from fastapi.testclient import TestClient

from webplatform.app import create_app


def _client(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "store"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    return TestClient(app)


def test_ws_streams_backlog_lines(tmp_path):
    c = _client(tmp_path)
    eid = c.post("/api/experiments", json={"name": "r", "stage_keys": ["fake_echo"],
                                           "params": {"message": "hi"}}).json()["id"]
    # let it finish so the backlog is fully populated
    for _ in range(200):
        if c.get(f"/api/experiments/{eid}").json()["status"] in ("done", "failed"):
            break
        time.sleep(0.1)

    seen = []
    with c.websocket_connect(f"/ws/experiments/{eid}/logs") as ws:
        for _ in range(50):
            seen.append(ws.receive_text())
            if any("done" in s for s in seen):
                break
    assert any("echo: hi" in s for s in seen)
