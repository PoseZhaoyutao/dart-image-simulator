"""Two apps created in the same process must not share log history."""
import time

from fastapi.testclient import TestClient

from webplatform.app import create_app


def _run_echo(c, message):
    eid = c.post("/api/experiments", json={"name": "iso", "stage_keys": ["fake_echo"],
                                           "params": {"message": message}}).json()["id"]
    for _ in range(300):
        if c.get(f"/api/experiments/{eid}").json()["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    return eid


def test_two_apps_have_isolated_log_streams(tmp_path):
    app_a = create_app(db_path=str(tmp_path / "a.db"), store_root=str(tmp_path / "sa"),
                       run_root=str(tmp_path / "ra"), log_root=str(tmp_path / "la"))
    app_b = create_app(db_path=str(tmp_path / "b.db"), store_root=str(tmp_path / "sb"),
                       run_root=str(tmp_path / "rb"), log_root=str(tmp_path / "lb"))
    ca, cb = TestClient(app_a), TestClient(app_b)

    eid_a = _run_echo(ca, "from-a")   # both will be experiment id 1 in their own DBs
    eid_b = _run_echo(cb, "from-b")
    assert eid_a == eid_b == 1

    # app_b's bus must contain only its own message, not app_a's
    hist_b = app_b.state.bus.history(eid_b)
    assert any("from-b" in line for line in hist_b)
    assert not any("from-a" in line for line in hist_b)
