"""Full platform path through the API using only the fake_echo adapter (no science)."""
import time

from fastapi.testclient import TestClient

from webplatform.app import create_app


def test_full_platform_path(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "store"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    c = TestClient(app)

    # pipelines seeded, stages catalog present
    assert c.get("/api/pipelines").json()
    assert {"fake_echo"} <= {s["key"] for s in c.get("/api/stages").json()}

    # create + run a single-stage experiment
    eid = c.post("/api/experiments", json={"name": "smoke", "stage_keys": ["fake_echo"],
                                           "params": {"message": "smoke-ok"}}).json()["id"]
    for _ in range(300):
        if c.get(f"/api/experiments/{eid}").json()["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    detail = c.get(f"/api/experiments/{eid}").json()
    assert detail["status"] == "done"

    # artifacts present and downloadable
    arts = c.get(f"/api/experiments/{eid}/artifacts").json()
    rt = next(a for a in arts if a["rel_path"].endswith("result.txt"))
    assert c.get(f"/api/artifacts/{rt['id']}").text == "smoke-ok"

    # logs streamed over WS: read the backlog and stop once our echoed message
    # appears, so we never block waiting on the empty live queue after the run
    # has finished draining.
    seen = []
    with c.websocket_connect(f"/ws/experiments/{eid}/logs") as ws:
        for _ in range(30):
            seen.append(ws.receive_text())
            if any("smoke-ok" in s for s in seen):
                break
    assert any("smoke-ok" in s for s in seen)
