from webplatform.models import Dataset, Experiment, StageRun, Artifact


def test_dataset_from_row_roundtrip():
    row = {
        "id": 1, "name": "terminal_269", "kind": "dart_terminal",
        "root_path": r"E:/Datasets/DART", "readonly": 1,
        "manifest_path": None, "meta_json": '{"frames": 13400}',
        "created_at": "2026-06-05 00:00:00",
    }
    ds = Dataset.from_row(row)
    assert ds.name == "terminal_269"
    assert ds.meta["frames"] == 13400


def test_stage_run_argv_is_parsed():
    row = {
        "id": 5, "experiment_id": 2, "stage_key": "e2e_core",
        "argv_json": '["python", "-m", "dart_e2e.run", "--limit", "12"]',
        "cwd": ".", "status": "done", "exit_code": 0,
        "started_at": None, "finished_at": None, "log_path": "x.log",
    }
    sr = StageRun.from_row(row)
    assert sr.argv[-1] == "12"
