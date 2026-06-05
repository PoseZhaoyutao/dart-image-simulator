from webplatform import registry as R
from webplatform.logbus import LogBus
from webplatform.runner import run_experiment


def test_run_experiment_with_fake_echo(conn, tmp_path, store_dir):
    bus = LogBus()
    eid = R.create_experiment(conn, name="exp", dataset_id=None, pipeline_id=None,
                              stage_keys=["fake_echo"], params={"message": "hi"})
    run_experiment(conn, eid, bus=bus, store_root=str(store_dir),
                   run_root=str(tmp_path), log_root=str(tmp_path / "logs"))

    exp = R.get_experiment(conn, eid)
    assert exp.status == "done"
    srs = R.list_stage_runs(conn, eid)
    assert srs[0].status == "done" and srs[0].exit_code == 0
    # artifacts captured (result.txt + metrics.csv)
    types = {a.type for a in R.list_artifacts(conn, eid)}
    assert {"data", "table"} <= types
    # logs streamed
    assert any("echo: hi" in line for line in bus.history(eid))


def test_failed_stage_halts_pipeline(conn, tmp_path, store_dir):
    bus = LogBus()
    # 'boom' adapter key is unknown -> create a stage that exits non-zero via fake message
    eid = R.create_experiment(conn, name="exp", dataset_id=None, pipeline_id=None,
                              stage_keys=["fake_fail", "fake_echo"], params={})
    # register a throwaway failing adapter at runtime
    from webplatform.adapters import ADAPTERS
    from webplatform.adapters.base import Adapter
    import sys
    ADAPTERS["fake_fail"] = Adapter(
        key="fake_fail", title="fail", stage_no=0,
        build_argv=lambda p, d, c: [sys.executable, "-c", "import sys; sys.exit(3)"],
        output_globs=[])
    try:
        run_experiment(conn, eid, bus=bus, store_root=str(store_dir),
                       run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    finally:
        del ADAPTERS["fake_fail"]

    exp = R.get_experiment(conn, eid)
    assert exp.status == "failed"
    srs = R.list_stage_runs(conn, eid)
    assert srs[0].status == "failed" and srs[0].exit_code == 3
    # second stage never ran
    assert len(srs) == 1
