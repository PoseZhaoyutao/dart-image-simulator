"""Adapter registry. Real science adapters are added in their own modules."""
from __future__ import annotations

from webplatform.adapters.base import Adapter
from webplatform.adapters import fake_echo, data_index, simulation, e2e_core, \
    tracking, nav_od, evaluation

_MODULES = [fake_echo, data_index, simulation, e2e_core, tracking, nav_od, evaluation]
ADAPTERS: dict[str, Adapter] = {m.ADAPTER.key: m.ADAPTER for m in _MODULES}


def get_adapter(key: str) -> Adapter:
    if key not in ADAPTERS:
        raise KeyError(f"unknown stage adapter: {key}")
    return ADAPTERS[key]


def list_adapters() -> list[Adapter]:
    return sorted(ADAPTERS.values(), key=lambda a: a.stage_no)
