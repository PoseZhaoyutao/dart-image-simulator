"""Stable simulator diagnostics for Python, CLI, and GUI clients."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class DartSimError(ValueError):
    """Error carrying a stable code and a Chinese actionable message."""

    def __init__(
        self,
        *,
        code: str,
        message_zh: str,
        context: Mapping[str, Any] | None = None,
        suggestion_zh: str | None = None,
    ) -> None:
        self.code = str(code)
        self.message_zh = str(message_zh)
        self.context = dict(context or {})
        self.suggestion_zh = suggestion_zh
        super().__init__(self.__str__())

    def __str__(self) -> str:
        lines = [f"[{self.code}] {self.message_zh}"]
        lines.extend(f"{key}：{value}" for key, value in self.context.items())
        if self.suggestion_zh:
            lines.append(f"建议：{self.suggestion_zh}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message_zh": self.message_zh,
            "context": dict(self.context),
            "suggestion_zh": self.suggestion_zh,
        }
