"""Contract tests for ``freeze`` -- joining a slot's LiveUpdates.

No model, no network, no journal, no engine: ``join``/``join_partial`` are
exercised with nothing but synthetic ``LiveUpdate`` sequences.
"""

import json

import pytest

from patchbay_llm.events import (
    EventId,
    Media,
    PartialToolCall,
    Thought,
    ToolCall,
    ToolResult,
)
from patchbay_llm.freeze import event_kind, join, join_partial
from patchbay_llm.live_updates import (
    LiveUpdate,
    MessageUpdate,
    ThoughtUpdate,
    ToolCallUpdate,
    ToolResultUpdate,
)


def _update(eid: EventId, kind: str, **kwargs: object) -> LiveUpdate:
    if kind == "message":
        return MessageUpdate(id=eid, **kwargs)  # type: ignore[arg-type]
    if kind == "thought":
        return ThoughtUpdate(id=eid, **kwargs)  # type: ignore[arg-type]
    if kind == "tool_call":
        return ToolCallUpdate(id=eid, **kwargs)  # type: ignore[arg-type]
    if kind == "tool_result":
        return ToolResultUpdate(id=eid, **kwargs)  # type: ignore[arg-type]
    raise ValueError(f"unknown kind: {kind!r}")


def test_join_text() -> None:
    """Text chunks join into a Media block."""
    eid = EventId("e1")
    updates = [
        _update(eid, "message", text="Let me"),
        _update(eid, "message", text=" check the"),
        _update(eid, "message", text=" config."),
    ]
    block = join(updates)
    assert isinstance(block, Media)
    assert block.data == b"Let me check the config."


def test_join_thought() -> None:
    """Thought chunks join into a Thought block, with the last signature."""
    eid = EventId("e1")
    updates = [
        _update(eid, "thought", text="hmm"),
        _update(eid, "thought", text=" let's see", signature="sig123"),
    ]
    block = join(updates)
    assert isinstance(block, Thought)
    assert block.text == "hmm let's see"
    assert block.signature == "sig123"


def test_join_tool_call_parses_args() -> None:
    """A complete tool-call slot joins into a ToolCall with parsed args."""
    eid = EventId("e1")
    updates = [
        _update(eid, "tool_call", call_id="call_1", tool="get_weather"),
        _update(eid, "tool_call", args='{"city": "Pa'),
        _update(eid, "tool_call", args='ris"}'),
    ]
    block = join(updates)
    assert isinstance(block, ToolCall)
    assert block.id == "call_1"
    assert block.tool == "get_weather"
    assert block.args == {"city": "Paris"}


def test_join_tool_call_unparseable_args_raises() -> None:
    """join() raises if a 'complete' slot's args still don't parse."""
    eid = EventId("e1")
    updates = [_update(eid, "tool_call", call_id="c1", tool="t", args="not json")]
    with pytest.raises(ValueError):
        join(updates)


def test_join_partial_tool_call_keeps_raw_unparsed_args() -> None:
    """join_partial() never parses: the block is a PartialToolCall, args stays a string."""
    eid = EventId("e1")
    updates = [
        _update(eid, "tool_call", call_id="call_1", tool="get_weather"),
        _update(eid, "tool_call", args='{"city": "Pa'),
    ]
    block = join_partial(updates)
    assert isinstance(block, PartialToolCall)
    assert block.id == "call_1"
    with pytest.raises(json.JSONDecodeError):
        json.loads(block.args)


def test_join_partial_of_valid_json_still_yields_partial_type() -> None:
    """join_partial() is the interrupted form even if the fragment happens to parse."""
    eid = EventId("e1")
    updates = [_update(eid, "tool_call", call_id="c1", tool="t", args="{}")]
    block = join_partial(updates)
    assert isinstance(block, PartialToolCall)


def test_join_tool_result() -> None:
    """Result chunks join into a ToolResult with accumulated text and failed flag."""
    eid = EventId("e1")
    updates = [
        _update(eid, "tool_result", call_id="call_1", text="hello "),
        _update(eid, "tool_result", text="world"),
        _update(eid, "tool_result", failed=True),
    ]
    block = join(updates)
    assert isinstance(block, ToolResult)
    assert block.call == "call_1"
    assert block.failed is True
    assert len(block.content) == 1
    assert isinstance(block.content[0], Media)
    assert block.content[0].data == b"hello world"


def test_join_empty_raises() -> None:
    """There is no kind to infer from an empty update list."""
    with pytest.raises(ValueError):
        join([])
    with pytest.raises(ValueError):
        join_partial([])


# ── join_partial after any prefix is structurally valid ────────────────────


def test_join_partial_after_any_prefix_is_structurally_valid() -> None:
    """Any prefix is, by definition, the interrupted case: join_partial never raises."""
    eid = EventId("e1")
    all_updates = [
        _update(eid, "thought", text="thinking"),
        _update(eid, "message", text="The weather in "),
        _update(eid, "tool_call", call_id="call_1", tool="get_weather"),
        _update(eid, "tool_call", args='{"city": "Pa'),
        _update(eid, "tool_call", args='ris"}'),
        _update(eid, "tool_result", call_id="call_1", text="Paris: 18°C"),
        _update(eid, "tool_result", failed=False),
        _update(eid, "message", text="Paris is nice."),
    ]
    for n in range(1, len(all_updates) + 1):
        prefix = all_updates[:n]
        by_type: dict[type, list[LiveUpdate]] = {}
        for u in prefix:
            by_type.setdefault(type(u), []).append(u)
        for update_type, updates in by_type.items():
            block = join_partial(updates)
            if update_type is MessageUpdate:
                assert isinstance(block, Media)
            elif update_type is ThoughtUpdate:
                assert isinstance(block, Thought)
            elif update_type is ToolCallUpdate:
                # A tool call is unexecutable-by-construction here: any
                # prefix is presumed interrupted, so it never becomes a
                # parsed ToolCall, even if the fragment happens to be valid.
                assert isinstance(block, PartialToolCall)
            elif update_type is ToolResultUpdate:
                assert isinstance(block, ToolResult)


# ── event_kind: the journal kind a slot's updates imply ─────────────────────


def test_event_kind_names() -> None:
    """event_kind names the message/thought/tool_call/tool_result convention."""
    eid = EventId("e1")
    assert event_kind([_update(eid, "message", text="hi")]) == "message"
    assert event_kind([_update(eid, "thought", text="hmm")]) == "thought"
    assert event_kind([_update(eid, "tool_call", tool="t")]) == "tool_call"
    assert event_kind([_update(eid, "tool_result", text="ok")]) == "tool_result"
