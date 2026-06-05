from fastapi.testclient import TestClient

from webplatform.app import create_app


def test_endpoints_use_per_request_connection(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "s"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "l"))
    c = TestClient(app)
    # several sequential requests across endpoints must all succeed with fresh conns
    assert c.get("/api/pipelines").status_code == 200
    assert c.get("/api/datasets").status_code == 200
    did = c.post("/api/datasets", json={"name": "d", "kind": "k",
                                        "root_path": "x"}).json()["id"]
    assert any(d["id"] == did for d in c.get("/api/datasets").json())
    assert c.get("/api/stages").status_code == 200
