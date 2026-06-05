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
    assert "fake_echo" in keys
