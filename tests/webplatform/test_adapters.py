import os

from webplatform.adapters import get_adapter, list_adapters
from webplatform.adapters.base import Adapter


def test_fake_echo_builds_argv_and_declares_outputs():
    a = get_adapter("fake_echo")
    assert isinstance(a, Adapter)
    argv = a.build_argv(params={"message": "hello"}, dataset=None, cwd="/tmp")
    assert os.path.basename(argv[0]).lower().startswith("python")
    assert "hello" in argv
    assert any(t == "data" for _, t in a.output_globs)


def test_registry_lists_known_stage_keys():
    keys = {a.key for a in list_adapters()}
    assert {"fake_echo", "data_index", "simulation", "e2e_core",
            "tracking", "nav_od", "evaluation"} <= keys


def test_e2e_core_argv_includes_limit():
    a = get_adapter("e2e_core")
    argv = a.build_argv(params={"limit": 12}, dataset=None, cwd=".")
    assert argv[-3:] == ["-m", "dart_e2e.run", "--limit"] or "12" in argv
    assert "12" in argv


def test_e2e_core_argv_omits_limit_when_absent():
    a = get_adapter("e2e_core")
    argv = a.build_argv(params={}, dataset=None, cwd=".")
    assert "--limit" not in argv


def test_simulation_writes_config_and_points_argv_at_it(tmp_path):
    a = get_adapter("simulation")
    cfg = a.config_writer({"num_frames": 3, "num_stars": 50}, str(tmp_path))
    import yaml  # noqa
    data = __import__("json").loads(open(cfg).read()) if cfg.endswith(".json") \
        else None
    assert cfg.endswith(".yaml") or cfg.endswith(".json")
    argv = a.build_argv(params={"_config_path": cfg}, dataset=None, cwd=".")
    assert cfg in argv


def test_evaluation_argv_has_sample_flag():
    a = get_adapter("evaluation")
    argv = a.build_argv(params={"sample": 20}, dataset=None, cwd=".")
    assert "--sample" in argv and "20" in argv
