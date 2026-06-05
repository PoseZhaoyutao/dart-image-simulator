from webplatform import db as db_mod


def test_init_db_creates_all_tables(conn):
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    names = {r["name"] for r in rows}
    assert {"dataset", "pipeline", "experiment", "stage_run", "artifact"} <= names


def test_init_db_is_idempotent(conn):
    db_mod.init_db(conn)  # second call must not raise
    n = conn.execute("SELECT COUNT(*) AS n FROM experiment").fetchone()["n"]
    assert n == 0
