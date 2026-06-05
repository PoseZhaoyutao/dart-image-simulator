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


def _sim_cwd_with_defaults(tmp_path):
    """A fake package cwd containing a copy of the real default.yaml (the base
    config the simulation adapter merges overrides into)."""
    import shutil
    cfgdir = tmp_path / "configs"
    cfgdir.mkdir()
    shutil.copy("space_target_detection/configs/default.yaml", cfgdir / "default.yaml")
    return str(tmp_path)


def test_simulation_writes_config_and_points_argv_at_it(tmp_path):
    a = get_adapter("simulation")
    cfg = a.config_writer({"num_frames": 3, "num_stars": 50}, _sim_cwd_with_defaults(tmp_path))
    assert cfg.endswith(".yaml")
    argv = a.build_argv(params={"_config_path": cfg}, dataset=None, cwd=".")
    assert cfg in argv


def test_simulation_config_is_schema_complete(tmp_path):
    # Regression for KeyError: 'num_stars'. run_simulation.py does
    #   sim_cfg.get("num_stars", star_cfg["num_stars"])
    # where the default is eagerly evaluated, so the nested `stars` block MUST exist.
    # The generated config must be based on the complete default.yaml.
    import yaml
    a = get_adapter("simulation")
    out = a.config_writer({"num_frames": 3, "num_stars": 50, "num_targets": 2},
                          _sim_cwd_with_defaults(tmp_path))
    sim = yaml.safe_load(open(out, encoding="utf-8"))["simulation"]
    # nested blocks present (this is what prevents the KeyError)
    assert "stars" in sim and "targets" in sim and "image" in sim
    # overrides applied to BOTH flat and nested keys
    assert sim["num_stars"] == 50 and sim["stars"]["num_stars"] == 50
    assert sim["num_frames"] == 3 and sim["sequence"]["num_frames"] == 3
    assert sim["num_targets"] == 2 and sim["targets"]["num_targets"] == 2


def test_tracking_uses_module_invocation():
    # Regression for ModuleNotFoundError: No module named 'tracking'. Running
    # `python tracking/run_all.py` puts the script dir (not PROJECT_ROOT) on sys.path,
    # so `from tracking import ...` fails. Must use the `-m` module form.
    import sys
    a = get_adapter("tracking")
    argv = a.build_argv(params={}, dataset=None, cwd=".")
    assert argv == [sys.executable, "-m", "tracking.run_all"]


def test_evaluation_argv_has_sample_flag():
    a = get_adapter("evaluation")
    argv = a.build_argv(params={"sample": 20}, dataset=None, cwd=".")
    assert "--sample" in argv and "20" in argv
