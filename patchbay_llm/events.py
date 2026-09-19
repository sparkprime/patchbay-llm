"""Fundamental types for representing computations involving LLMs.

These types are designed to support the complete feature set of LLMs -
streaming, tools, etc.

The idea is to be a common substrate for a wide variety of algorithms and
applications. Data can be displayed, encoded for LLM, saved to disk, etc.
It should be converted from this common representation as needed.
"""

import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping, NewType, Union

__all__ = [
    "EventId",
    "new_id",
    "Media",
    "Thought",
    "ToolCall",
    "ToolResult",
    "ContentBlock",
    "Event",
]

EventId = NewType("EventId", str)


def new_id() -> EventId:
    """A fresh, opaque event id.

    UUIDv4 -- deliberately not v7, because a time-sortable id would re-imply
    the order that the journal refuses to bake into identity.
    """
    return EventId(str(uuid.uuid4()))


@dataclass(frozen=True)
class Media:
    """A content part: text, image, audio or PDF, distinguished only by mime."""

    mime: str
    data: bytes


@dataclass(frozen=True)
class Thought:
    """Model reasoning, previously emitted."""

    text: str
    signature: str | None = None


@dataclass(frozen=True)
class ToolCall:
    """A tool invocation a participant requested.

    ``args`` is raw JSON text, possibly a fragment if the event was interrupted.
    """

    id: str
    tool: str
    args: str = ""


@dataclass(frozen=True)
class ToolResult:
    """The outcome of a :class:`ToolCall`.  ``call`` is the ``ToolCall.id`` it answers."""

    call: str
    content: tuple[Media, ...]
    failed: bool = False


ContentBlock = Union[Media, Thought, ToolCall, ToolResult]


@dataclass(frozen=True)
class Event:
    """A piece of information that was raised during a conversation.

    LLMs are trained to respond in the context of a conversation expressed as a
    sequence of events. We don't have to take this representation literally. But
    we do have to express what we want within those concepts.

    Globally defined fields: Events have globally distinct ids. They are
    immutable. They have timestamps. They have content in a standardised format.
    The `complete` field is false when the event was interrupted and only
    partially stored.

    Theatre-defined fields: They have a kind field which is an open namespace.
    They also have metadata for additional open data. The precise way the
    conversation is structured and the meaning of "kind" and "meta" are defined
    by the theatre. As the theatre creates the events, it can impose its own
    expectations on these fields.

    The author field is reserved by the substrate as the identity of who
    is responsible for this event. The substrate assigns no significance to any
    particular value — that is entirely a theatre's convention.

    Example kinds: ``message``, ``thought``, ``tool_call``, ``tool_result``,
    ``usage``, ``config_change``, ``turn_start``, ``turn_end``, ``notice``. (But
    it depends on the theatre).
    """

    id: EventId
    ts: float
    kind: str
    author: str | None = None
    content: tuple[ContentBlock, ...] = ()
    meta: Mapping[str, Any] = field(default_factory=dict[str, Any])
    complete: bool = True
