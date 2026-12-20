"""The hub vocabulary: types shared by every submodule.

``Event`` is the journal's content-bearing unit. ``Shown`` is the subset of
content blocks that can be shown to a model, shared verbatim by the
inference layer's ``Prompt``. ``ContentBlock`` extends ``Shown`` with
``PartialToolCall`` -- the journal-only shape of a tool call interrupted
mid-argument-stream: unlike ``ToolCall``, its ``args`` is a raw,
possibly-invalid fragment, and it has no execution path, by construction.

``Usage`` and ``Stop`` are hub types too, but not content blocks -- they
describe a model call, not something a participant said. A theatre decides
which events carry them and under what key.
"""

import uuid
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum, auto
from typing import Any, Mapping, NewType, Union

__all__ = [
    "EventId",
    "new_id",
    "Media",
    "Thought",
    "ToolCall",
    "PartialToolCall",
    "ToolResult",
    "Shown",
    "ContentBlock",
    "Usage",
    "Stop",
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
    """Model reasoning, previously emitted.

    ``signature`` is an opaque provider token that must be replayed verbatim
    when the thought is echoed back in a follow-up request (Anthropic
    extended thinking + tool use); it is ``None`` until the provider sends it.
    """

    text: str
    signature: str | None = None


@dataclass(frozen=True)
class ToolCall:
    """A completed tool invocation.  ``args`` is parsed, and safe to execute."""

    id: str
    tool: str
    args: Mapping[str, Any]


@dataclass(frozen=True)
class PartialToolCall:
    """A tool invocation that was interrupted mid-argument-stream.

    ``args`` is the raw, possibly-invalid JSON fragment received so far.
    Without parseable args the tool attempt can never be executed.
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


Shown = Union[Media, Thought, ToolCall, ToolResult]
ContentBlock = Union[Shown, PartialToolCall]


class Stop(Enum):
    """Why a model call stopped."""

    END = auto()  # the model finished on its own
    TOOLS = auto()  # it stopped in order to call tools
    LENGTH = auto()  # it hit max_output -- the reply is truncated
    SEQUENCE = auto()  # a stop sequence fired
    FILTER = auto()  # provider-side content filtering


@dataclass(frozen=True)
class Usage:
    """Token counts for one model call, normalised so the input counts are disjoint.

    ``total prompt tokens == input + cache_read + cache_write``.  ``output``
    is the total generated tokens and ``thought`` is the portion of it that
    was reasoning -- a subset, not an addend.

    ``billed`` is what the provider says it charged (ground truth), when it
    says.  ``estimated`` is true if the adapter had to reconstruct the counts.
    """

    model: str
    input: int
    cache_read: int
    cache_write: int
    output: int
    thought: int
    billed: Decimal | None = None
    estimated: bool = False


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
    expectations on these fields. A theatre-defined value in ``meta`` may
    itself be a hub type (e.g. ``Usage``) under a theatre-chosen key: the hub
    owns the type, the theatre owns which events carry it and under what name.

    The author field is reserved by the substrate as the identity of who
    is responsible for this event. The substrate assigns no significance to any
    particular value — that is entirely a theatre's convention.

    Example kinds: ``message``, ``thought``, ``tool_call``, ``tool_result``,
    ``usage``, ``config_change``, ``turn_start``, ``turn_end``, ``notice``. (But
    it depends on the theatre).
    """

    id: EventId
    timestamp: float
    kind: str
    author: str | None = None
    content: tuple[ContentBlock, ...] = ()
    meta: Mapping[str, Any] = field(default_factory=dict[str, Any])
    complete: bool = True
