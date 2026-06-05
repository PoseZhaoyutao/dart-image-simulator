from webplatform.pipelines import BUILTIN_PIPELINES
from webplatform.adapters import ADAPTERS


def test_full_e2e_pipeline_exists_and_uses_known_stages():
    names = {p["name"] for p in BUILTIN_PIPELINES}
    assert "Full E2E (DART terminal)" in names
    for p in BUILTIN_PIPELINES:
        for key in p["stage_keys"]:
            assert key in ADAPTERS, f"pipeline {p['name']} references unknown {key}"
