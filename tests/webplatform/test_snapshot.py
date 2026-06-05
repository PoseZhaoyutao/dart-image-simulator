import os

from webplatform import registry as R
from webplatform.adapters.base import Adapter
from webplatform.snapshot import snapshot_stage


def _adapter_with_globs():
    return Adapter(
        key="x", title="x", stage_no=0,
        build_argv=lambda p, d, c: [],
        output_globs=[("out/result.txt", "data"), ("out/missing_*.png", "figure")],
    )


def test_snapshot_copies_existing_globs_and_registers(conn, tmp_path, store_dir):
    # arrange: a stage cwd with one produced file
    cwd = tmp_path / "run"
    (cwd / "out").mkdir(parents=True)
    (cwd / "out" / "result.txt").write_text("hello")

    eid = R.create_experiment(conn, name="e", dataset_id=None, pipeline_id=None,
                              stage_keys=["x"], params={})
    sid = R.create_stage_run(conn, experiment_id=eid, stage_key="x",
                             argv=[], cwd=str(cwd), log_path="l")

    arts = snapshot_stage(conn, _adapter_with_globs(), exp_id=eid, stage_run_id=sid,
                          cwd=str(cwd), store_root=str(store_dir), include_bulk=False)

    assert len(arts) == 1
    a = R.list_artifacts(conn, eid)[0]
    assert a.type == "data" and os.path.exists(a.store_path)
    assert open(a.store_path).read() == "hello"


def test_snapshot_skips_bulk_when_disabled(conn, tmp_path, store_dir):
    cwd = tmp_path / "run"
    (cwd / "out").mkdir(parents=True)
    (cwd / "out" / "big.npy").write_text("x")
    a = Adapter(key="b", title="b", stage_no=0, build_argv=lambda p, d, c: [],
                output_globs=[("out/big.npy", "bulk")])
    eid = R.create_experiment(conn, name="e", dataset_id=None, pipeline_id=None,
                              stage_keys=["b"], params={})
    sid = R.create_stage_run(conn, experiment_id=eid, stage_key="b", argv=[],
                             cwd=str(cwd), log_path="l")
    arts = snapshot_stage(conn, a, exp_id=eid, stage_run_id=sid, cwd=str(cwd),
                          store_root=str(store_dir), include_bulk=False)
    assert arts == []
