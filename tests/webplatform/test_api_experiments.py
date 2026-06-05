import time

from fastapi.testclient import TestClient

from webplatform.app import create_app


def _client(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "store"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    return TestClient(app)


def _wait_done(c, eid, timeout=20):
    for _ in range(int(timeout * 10)):
        st = c.get(f"/api/experiments/{eid}").json()["status"]
        if st in ("done", "failed"):
            return st
        time.sleep(0.1)
    return "timeout"


def test_create_single_stage_experiment_runs_to_done(tmp_path):
    c = _client(tmp_path)
    r = c.post("/api/experiments", json={"name": "echo-run", "stage_keys": ["fake_echo"],
                                         "params": {"message": "hi"}})
    assert r.status_code == 200
    eid = r.json()["id"]
    assert _wait_done(c, eid) == "done"

    runs = c.get(f"/api/experiments/{eid}").json()["stage_runs"]
    assert runs[0]["stage_key"] == "fake_echo" and runs[0]["status"] == "done"


def test_list_experiments(tmp_path):
    c = _client(tmp_path)
    c.post("/api/experiments", json={"name": "a", "stage_keys": ["fake_echo"], "params": {}})
    r = c.get("/api/experiments")
    assert r.status_code == 200 and len(r.json()) >= 1
