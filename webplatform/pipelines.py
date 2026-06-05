"""Built-in pipeline definitions: ordered lists of stage keys."""
from __future__ import annotations

BUILTIN_PIPELINES = [
    {
        "name": "Full E2E (DART terminal)",
        "description": "Index data, run calibration+detection+tracking+centroiding "
                       "(dart_e2e), then navigation/OD, then evaluation.",
        "stage_keys": ["data_index", "e2e_core", "nav_od", "evaluation"],
    },
    {
        "name": "Simulation only",
        "description": "Generate a synthetic weak-target image sequence.",
        "stage_keys": ["simulation"],
    },
    {
        "name": "Tracking study",
        "description": "Multi-algorithm detection/tracking study.",
        "stage_keys": ["tracking"],
    },
]


def seed_pipelines(conn) -> None:
    """Insert/refresh the built-in pipelines into the registry."""
    from webplatform import registry as R
    for p in BUILTIN_PIPELINES:
        R.upsert_pipeline(conn, name=p["name"], description=p["description"],
                          stage_keys=p["stage_keys"], builtin=True)
