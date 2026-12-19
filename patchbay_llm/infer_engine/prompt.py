"""The prompt: what render projects state into.

``Part`` extends the hub's ``Shown`` with ``Breakpoint``, a cache-placement
marker with no journal meaning. Everything else a model can be shown --
``Media``, ``Thought``, ``ToolCall``, ``ToolResult`` -- is the hub's own
type, unmodified: a prompt part and a journal content block are the same
value when their meaning is the same.

Nothing provider-shaped (OpenAI field names, litellm types) appears anywhere
in this module.
"""

from dataclasses import dataclass, replace
from typing import Literal, Self, Union

from patchbay_llm.events import Media, Shown, Thought, ToolCall, ToolResult

__all__ = [
    "Role",
    "Media",
    "Thought",
    "ToolCall",
    "ToolResult",
    "Breakpoint",
    "Part",
    "Message",
    "Prompt",
]

Role = Literal["user", "llm"]


@dataclass(frozen=True)
class Breakpoint:
    """Cache everything up to and including the part before me.

    A cache breakpoint is a claim about a *prefix*, so making it a marker in
    the sequence (rather than a field on content) means the cached prefix is
    a slice and content stays content.  Breakpoints are advisory to the
    provider.
    """


Part = Union[Shown, Breakpoint]


@dataclass(frozen=True)
class Message:
    """One message in a prompt: a role and an ordered tuple of parts."""

    role: Role
    parts: tuple[Part, ...]


@dataclass(frozen=True)
class Prompt:
    """A finished artefact with directives fixed and breakpoints placed.

    Only ``assemble`` may produce one.  ``extend`` is the only append that
    happens in practice -- it appends messages only and cannot touch
    directives, so it is prefix-preserving by construction.
    """

    directives: tuple[Part, ...] = ()
    messages: tuple[Message, ...] = ()

    def extend(self, *messages: Message) -> Self:
        """Append messages; directives are untouched (prefix-preserving)."""
        return replace(self, messages=self.messages + messages)
