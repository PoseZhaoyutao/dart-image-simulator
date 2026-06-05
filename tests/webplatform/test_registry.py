from webplatform import registry as R


def test_dataset_crud(conn):
    did = R.add_dataset(conn, name="t269", kind="dart_terminal",
                        root_path="E:/Datasets/DART", readonly=True,
                        manifest_path=None, meta={"frames": 100})
    ds = R.get_dataset(conn, did)
    assert ds.name == "t269" and ds.meta["frames"] == 100
    assert len(R.list_datasets(conn)) == 1


def test_experiment_and_stage_run_lifecycle(conn):
    eid = R.create_experiment(conn, name="exp1", dataset_id=None, pipeline_id=None,
                              stage_keys=["fake_echo"], params={"x": 1})
    exp = R.get_experiment(conn, eid)
    assert exp.status == "queued" and exp.stage_keys == ["fake_echo"]

    sid = R.create_stage_run(conn, experiment_id=eid, stage_key="fake_echo",
                             argv=["echo", "hi"], cwd=".", log_path="a.log")
    R.update_stage_run(conn, sid, status="running")
    R.update_stage_run(conn, sid, status="done", exit_code=0)
    sr = R.get_stage_run(conn, sid)
    assert sr.status == "done" and sr.exit_code == 0

    R.update_experiment_status(conn, eid, "done")
    assert R.get_experiment(conn, eid).status == "done"


def test_add_and_list_artifacts(conn):
    eid = R.create_experiment(conn, name="e", dataset_id=None, pipeline_id=None,
                              stage_keys=["fake_echo"], params={})
    sid = R.create_stage_run(conn, experiment_id=eid, stage_key="fake_echo",
                             argv=[], cwd=".", log_path="l")
    R.add_artifact(conn, experiment_id=eid, stage_run_id=sid, type="figure",
                   rel_path="fig.png", store_path="/store/fig.png", mime="image/png")
    arts = R.list_artifacts(conn, eid)
    assert len(arts) == 1 and arts[0].type == "figure"
