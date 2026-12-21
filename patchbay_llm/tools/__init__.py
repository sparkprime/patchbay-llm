"""Executable tools; inference definitions are shared with the model adapter."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, AsyncGenerator, Callable, Iterable, Mapping

from patchbay_llm.events import Media
from patchbay_llm.infer_engine.request import Tool


class ToolFailed(Exception):
    """An expected execution error that the model can act on."""


@dataclass(frozen=True)
class EditDiff:
    """A unified diff for one modified file."""

    path: Path
    patch: str


@dataclass
class ToolContext:
    """Per-invocation workspace and display metadata."""

    cwd: Path
    exit_code: int | None = None
    diff: EditDiff | None = None


Chunk = str | bytes | Media
RunTool = Callable[[Mapping[str, Any], ToolContext], AsyncGenerator[Chunk, None]]


@dataclass(frozen=True)
class ToolDef:
    """A portable inference definition paired with its implementation."""

    tool: Tool
    run: RunTool
    kind: str = "other"
    terminal: bool = False
    foreground_timeout: float | None = None
    title: Callable[[Mapping[str, Any]], str] | None = None


def toolbox(tools: Iterable[ToolDef]) -> Mapping[str, ToolDef]:
    """Build a read-only registry keyed by the tools' existing names."""
    registry: dict[str, ToolDef] = {}
    for tool in tools:
        name = tool.tool.name
        if name in registry:
            raise ValueError(f"Duplicate tool name: {name}")
        registry[name] = tool
    return MappingProxyType(registry)
