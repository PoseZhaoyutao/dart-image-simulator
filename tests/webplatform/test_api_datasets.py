from fastapi.testclient import TestClient

from webplatform.app import create_app


def _client(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "store"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    return TestClient(app)


def test_list_pipelines_seeded(tmp_path):
    c = _client(tmp_path)
    r = c.get("/api/pipelines")
    assert r.status_code == 200
    names = {p["name"] for p in r.json()}
    assert "Full E2E (DART terminal)" in names


def test_create_and_list_dataset(tmp_path):
    c = _client(tmp_path)
    r = c.post("/api/datasets", json={"name": "t269", "kind": "dart_terminal",
                                      "root_path": "E:/Datasets/DART", "readonly": True})
    assert r.status_code == 200
    did = r.json()["id"]
    r2 = c.get("/api/datasets")
    assert any(d["id"] == did and d["name"] == "t269" for d in r2.json())


def test_list_stages_catalog(tmp_path):
    c = _client(tmp_path)
    r = c.get("/api/stages")
    keys = {s["key"] for s in r.json()}
    assert {"e2e_core", "nav_od", "simulation"} <= keys
