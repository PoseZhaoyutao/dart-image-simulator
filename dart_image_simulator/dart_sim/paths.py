"""Configuration source provenance and path normalization."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import yaml

from .errors import DartSimError
from .models import SimulationConfig


_PATH_FIELDS = (
    ("template", "path"),
    ("catalog", "path"),
    ("spice", "meta_kernel"),
    ("psf", "measured_path"),
)
_PROJECT_ROOT_TOKEN = "${PROJECT_ROOT}"


@dataclass(frozen=True)
class ConfigSource:
    """Mapping data together with the directory and name that declared it."""

    data: Mapping[str, Any]
    base_dir: Path | None
    source_name: str

    def __post_init__(self) -> None:
        if not isinstance(self.data, Mapping):
            raise TypeError("ConfigSource.data must be a mapping")
        if self.base_dir is not None:
            object.__setattr__(self, "base_dir", Path(self.base_dir).resolve())


ConfigInput: TypeAlias = (
    ConfigSource | Mapping[str, Any] | str | Path | SimulationConfig
)


def read_config_source(
    source: ConfigInput,
    *,
    base_dir: str | Path | None = None,
) -> ConfigSource:
    """Read a mapping or YAML file while retaining its declaring directory."""

    if isinstance(source, ConfigSource):
        if base_dir is not None:
            raise ValueError("base_dir cannot override a ConfigSource")
        return source
    if isinstance(source, SimulationConfig):
        raise TypeError("normalized SimulationConfig has no source mapping")
    if isinstance(source, Mapping):
        return ConfigSource(
            data=dict(source),
            base_dir=Path(base_dir) if base_dir is not None else None,
            source_name="<mapping>",
        )
    if not isinstance(source, (str, Path)):
        raise TypeError(
            "config source must be a mapping, ConfigSource, YAML path, "
            "or SimulationConfig"
        )
    if base_dir is not None:
        raise ValueError("base_dir is only valid for mapping sources")

    path = Path(source).resolve()
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, Mapping):
        raise TypeError("YAML configuration root must be a mapping")
    return ConfigSource(
        data=dict(loaded),
        base_dir=path.parent,
        source_name=str(path),
    )


def resolve_config_path(
    value: str | Path,
    source: ConfigSource,
    *,
    field_name: str = "path",
    project_root: Path | None = None,
) -> Path:
    """Resolve one declared path without falling back to the process CWD."""

    text = str(value)
    if _PROJECT_ROOT_TOKEN in text:
        if project_root is None:
            raise DartSimError(
                code="CFG-E003",
                message_zh="路径使用了 PROJECT_ROOT，但未声明 project_root",
                context={"字段": field_name, "配置值": text},
                suggestion_zh="在声明该路径的配置文件中设置 project_root。",
            )
        text = text.replace(_PROJECT_ROOT_TOKEN, str(project_root))

    path = Path(text)
    if path.is_absolute():
        return path.resolve()
    if source.base_dir is None:
        raise DartSimError(
            code="CFG-E002",
            message_zh="内存配置中的相对路径缺少解析基准",
            context={
                "字段": field_name,
                "配置值": text,
                "配置来源": source.source_name,
            },
            suggestion_zh="提供 base_dir，或使用 ConfigSource 包装该配置。",
        )
    return (source.base_dir / path).resolve()


def expand_project_root(
    data: Mapping[str, Any],
    source: ConfigSource,
) -> dict[str, Any]:
    """Resolve explicit project_root and expand its token in path fields."""

    expanded = deepcopy(dict(data))
    root_value = expanded.get("project_root")
    project_root = None
    if root_value not in (None, ""):
        if _PROJECT_ROOT_TOKEN in str(root_value):
            raise ValueError("project_root cannot reference ${PROJECT_ROOT}")
        project_root = resolve_config_path(
            root_value,
            source,
            field_name="project_root",
        )
        expanded["project_root"] = project_root

    for section_name, key in _PATH_FIELDS:
        section = expanded.get(section_name)
        if not isinstance(section, Mapping):
            continue
        value = section.get(key)
        if value in (None, "") or _PROJECT_ROOT_TOKEN not in str(value):
            continue
        section_copy = dict(section)
        section_copy[key] = resolve_config_path(
            value,
            source,
            field_name=f"{section_name}.{key}",
            project_root=project_root,
        )
        expanded[section_name] = section_copy
    return expanded


def normalize_config_paths(source: ConfigSource) -> ConfigSource:
    """Return a source whose known file fields contain absolute paths."""

    data = expand_project_root(source.data, source)
    project_root_value = data.get("project_root")
    project_root = (
        Path(project_root_value) if project_root_value not in (None, "") else None
    )
    for section_name, key in _PATH_FIELDS:
        section = data.get(section_name)
        if not isinstance(section, Mapping):
            continue
        value = section.get(key)
        if value in (None, ""):
            continue
        section_copy = dict(section)
        section_copy[key] = resolve_config_path(
            value,
            source,
            field_name=f"{section_name}.{key}",
            project_root=project_root,
        )
        data[section_name] = section_copy
    return ConfigSource(data, source.base_dir, source.source_name)
