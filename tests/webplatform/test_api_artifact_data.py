import time

from fastapi.testclient import TestClient

from webplatform import db as db_mod, registry as R
from webplatform.app import create_app


def _client(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "store"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    return TestClient(app), str(tmp_path / "p.db")


def _run_echo(c):
    eid = c.post("/api/experiments", json={"name": "d", "stage_keys": ["fake_echo"],
                                           "params": {"message": "hi"}}).json()["id"]
    for _ in range(300):
        if c.get(f"/api/experiments/{eid}").json()["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    return eid


def test_data_parses_fake_echo_metrics_csv(tmp_path):
    c, _ = _client(tmp_path)
    eid = _run_echo(c)
    arts = c.get(f"/api/experiments/{eid}/artifacts").json()
    csv_art = next(a for a in arts if a["rel_path"].endswith("metrics.csv"))
    r = c.get(f"/api/artifacts/{csv_art['id']}/data")
    assert r.status_code == 200
    body = r.json()
    # fake_echo writes "k,v\n1,2\n"
    assert body["columns"] == ["k", "v"]
    assert body["rows"] == [["1", "2"]]
    assert set(body["numeric_columns"]) == {"k", "v"}
    assert body["total_rows"] == 1 and body["truncated"] is False


def test_data_rejects_non_csv(tmp_path):
    c, _ = _client(tmp_path)
    eid = _run_echo(c)
    arts = c.get(f"/api/experiments/{eid}/artifacts").json()
    txt = next(a for a in arts if a["rel_path"].endswith("result.txt"))
    assert c.get(f"/api/artifacts/{txt['id']}/data").status_code == 400


def test_data_404_for_unknown_id(tmp_path):
    c, _ = _client(tmp_path)
    assert c.get("/api/artifacts/99999/data").status_code == 404


def test_data_truncates_and_detects_mixed_columns(tmp_path):
    c, db_path = _client(tmp_path)
    # craft a CSV artifact directly via the registry on the same db file
    csv_path = tmp_path / "big.csv"
    lines = ["name,score"] + [f"row{i},{i*1.5}" for i in range(50)]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    conn = db_mod.connect(db_path)
    eid = R.create_experiment(conn, name="x", dataset_id=None, pipeline_id=None,
                              stage_keys=["fake_echo"], params={})
    aid = R.add_artifact(conn, experiment_id=eid, stage_run_id=None, type="table",
                         rel_path="big.csv", store_path=str(csv_path), mime="text/csv")
    conn.close()
    body = c.get(f"/api/artifacts/{aid}/data?max_rows=10").json()
    assert body["columns"] == ["name", "score"]
    assert len(body["rows"]) == 10 and body["total_rows"] == 50
    assert body["truncated"] is True
    assert body["numeric_columns"] == ["score"]  # 'name' is non-numeric
