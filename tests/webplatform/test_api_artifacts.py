import time

from fastapi.testclient import TestClient

from webplatform.app import create_app


def _client(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "store"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    return TestClient(app)


def test_list_and_fetch_artifact_content(tmp_path):
    c = _client(tmp_path)
    eid = c.post("/api/experiments", json={"name": "r", "stage_keys": ["fake_echo"],
                                           "params": {"message": "hi"}}).json()["id"]
    for _ in range(200):
        if c.get(f"/api/experiments/{eid}").json()["status"] in ("done", "failed"):
            break
        time.sleep(0.1)

    arts = c.get(f"/api/experiments/{eid}/artifacts").json()
    assert len(arts) >= 1
    txt = next(a for a in arts if a["rel_path"].endswith("result.txt"))
    content = c.get(f"/api/artifacts/{txt['id']}")
    assert content.status_code == 200 and content.text == "hi"
