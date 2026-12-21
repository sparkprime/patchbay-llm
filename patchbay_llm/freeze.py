"""Join a slot's LiveUpdates into one ContentBlock.

``join`` is for a completed slot and raises if a tool call's argument
fragments don't parse -- a completed slot with unparseable arguments is a
model or adapter fault. ``join_partial`` is for an interrupted slot: a tool
call becomes a :class:`~patchbay_llm.events.PartialToolCall` rather than
raising. Kind is inferred from the update types; callers do not supply it.

``event_kind`` names that inferred kind using the ``message``/``thought``/
``tool_call``/``tool_result`` convention every shipped theatre uses -- for a
caller building an ``Event`` around a joined block, most often the truncated
event a cancelled slot resolves to.
"""

import json
from typing import Any, Mapping, Sequence, cast

from patchbay_llm.events import (
    ContentBlock,
    Media,
    PartialToolCall,
    Shown,
    Thought,
    ToolCall,
    ToolResult,
)
from patchbay_llm.live_updates import (
    LiveUpdate,
    MessageUpdate,
    ThoughtUpdate,
    ToolCallUpdate,
    ToolResultUpdate,
)

__all__ = ["join", "join_partial", "event_kind"]

_KIND_NAMES: Mapping[type, str] = {
    MessageUpdate: "message",
    ThoughtUpdate: "thought",
    ToolCallUpdate: "tool_call",
    ToolResultUpdate: "tool_result",
}


def _kind(updates: Sequence[LiveUpdate]) -> type:
    """The LiveUpdate subtype every update in the slot shares."""
    if not updates:
        raise ValueError("cannot join an empty slot: no update to infer a kind from")
    return type(updates[0])


def _message(updates: Sequence[LiveUpdate]) -> Media:
    text = "".join(u.text for u in updates if isinstance(u, MessageUpdate))
    return Media("text/plain", text.encode())


def _thought(updates: Sequence[LiveUpdate]) -> Thought:
    text = "".join(u.text for u in updates if isinstance(u, ThoughtUpdate))
    signature: str | None = None
    for u in updates:
        if isinstance(u, ThoughtUpdate) and u.signature is not None:
            signature = u.signature
    return Thought(text, signature)


def _tool_result(updates: Sequence[LiveUpdate]) -> ToolResult:
    call_id = ""
    text = ""
    failed = False
    for u in updates:
        if isinstance(u, ToolResultUpdate):
            if u.call_id:
                call_id = u.call_id
            if u.text:
                text += u.text
            if u.failed is not None:
                failed = u.failed
    return ToolResult(call_id, (Media("text/plain", text.encode()),), failed)


def _tool_call_fields(updates: Sequence[LiveUpdate]) -> tuple[str, str, str]:
    call_id = ""
    tool = ""
    args = ""
    for u in updates:
        if isinstance(u, ToolCallUpdate):
            if u.call_id is not None:
                call_id = u.call_id
            if u.tool is not None:
                tool = u.tool
            if u.args:
                args += u.args
    return call_id, tool, args


def join(updates: Sequence[LiveUpdate]) -> Shown:
    """The block a completed slot resolves to."""
    kind = _kind(updates)
    if kind is MessageUpdate:
        return _message(updates)
    if kind is ThoughtUpdate:
        return _thought(updates)
    if kind is ToolResultUpdate:
        return _tool_result(updates)
    if kind is ToolCallUpdate:
        call_id, tool, args = _tool_call_fields(updates)
        parsed: object = json.loads(args) if args else {}
        if not isinstance(parsed, dict):
            raise ValueError("tool call arguments must be a JSON object")
        return ToolCall(call_id, tool, cast(dict[str, Any], parsed))
    raise ValueError(f"unknown update kind: {kind.__name__}")


def join_partial(updates: Sequence[LiveUpdate]) -> ContentBlock:
    """The block an interrupted slot resolves to."""
    if _kind(updates) is ToolCallUpdate:
        call_id, tool, args = _tool_call_fields(updates)
        return PartialToolCall(call_id, tool, args)
    return join(updates)


def event_kind(updates: Sequence[LiveUpdate]) -> str:
    """The journal ``kind`` this slot's updates would resolve to."""
    return _KIND_NAMES[_kind(updates)]
