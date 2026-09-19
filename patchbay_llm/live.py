"""The live-update vocabulary.

Applications that are not interested in streaming can ignore these types.

The goal here is to provide updates at a finer granularity than Events allow. An
event that is not fully constructed still has an id, and its growing sequence of
LiveUpdate objects allow reconstructing some version of its partial state. The
primary use case is user interfaces. E.g. a CLI might want to stream text responses
and ACP has a number of ways to display partial progress.

In addition, we want there to be enough detail in the sequence of live updates to
build the full event when it is time.
"""

from dataclasses import dataclass
from typing import Union

from patchbay_llm.events import EventId

__all__ = [
    "MessageUpdate",
    "ThoughtUpdate",
    "ToolCallUpdate",
    "ToolResultUpdate",
    "LiveUpdate",
]


@dataclass(frozen=True)
class MessageUpdate:
    """One increment of generated message text.

    ``text`` is the raw increment for this chunk, not the cumulative text so
    far.  A consumer that wants cumulative text subscribes to every chunk for
    ``id`` and concatenates; a consumer that only wants to append (a terminal
    printer) takes ``text`` verbatim.
    """

    id: EventId
    text: str


@dataclass(frozen=True)
class ThoughtUpdate:
    """One increment of reasoning text for slot ``id``.

    ``signature`` arrives on the last chunk of the slot (or ``None`` until
    then) and is the opaque provider token that must be replayed verbatim in a
    later prompt that continues this thought.
    """

    id: EventId
    text: str
    signature: str | None = None


@dataclass(frozen=True)
class ToolCallUpdate:
    """One increment of a tool-call's arguments for slot ``id``.

    `args` is the next fragment of the JSON. Consumers can either attempt to fix
    and parse the JSON or do something directly with the text.
    """

    id: EventId
    call_id: str | None = None
    tool: str | None = None
    args: str = ""


@dataclass(frozen=True)
class ToolResultUpdate:
    """One increment of a tool's output for the ``tool_result`` event ``id``.

    A tool that takes time (a bash command, an HTTP request) should show its
    output to the UI as it arrives, not freeze until the final event exists.

    `text` holds the raw output of the tool, which is assumed to be text
    modality.
    """

    id: EventId
    call_id: str = ""
    text: str = ""
    failed: bool | None = None


LiveUpdate = Union[MessageUpdate, ThoughtUpdate, ToolCallUpdate, ToolResultUpdate]
