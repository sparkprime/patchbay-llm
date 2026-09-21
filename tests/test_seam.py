"""Contract tests for the seam (DESIGN2 §6.1, §8).

No model, no network, no journal, no engine -- exactly the modularity claim
DESIGN2 §8 asks a standalone test to demonstrate: the seam functions are
exercised with nothing but a synthetic ``Delta`` sequence.
"""

import json
from typing import AsyncIterator

import pytest

from patchbay_llm.classic_theatre.conversation import ASSISTANT
from patchbay_llm.events import Event, EventId, Media, Thought, ToolCall, ToolResult
from patchbay_llm.freeze import freeze_block
from patchbay_llm.infer_engine.delta import (
    CallDelta,
    Delta,
    Finish,
    SlotEnd,
    Stop,
    TextDelta,
    ThoughtDelta,
    Usage,
)
from patchbay_llm.live_updates import (
    LiveUpdate,
    MessageUpdate,
    ThoughtUpdate,
    ToolCallUpdate,
    ToolResultUpdate,
)
from patchbay_llm.seam import to_events_and_live_updates


def _usage(model: str = "m") -> Usage:
    return Usage(
        model=model, input=10, cache_read=0, cache_write=0, output=5, thought=0
    )


async def _stream(deltas: list[Delta]) -> AsyncIterator[Delta]:
    for d in deltas:
        yield d


async def _drain(
    deltas: list[Delta],
) -> list[Event | LiveUpdate]:
    return [e async for e in to_events_and_live_updates(_stream(deltas), ASSISTANT)]


# ── reify_block: the free-standing join function ───────────────────────────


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


def test_reify_block_text() -> None:
    """Text chunks join into a Media block."""
    eid = EventId("e1")
    updates = [
        _update(eid, "message", text="Let me"),
        _update(eid, "message", text=" check the"),
        _update(eid, "message", text=" config."),
    ]
    block = freeze_block("message", updates)
    assert isinstance(block, Media)
    assert block.data == b"Let me check the config."


def test_reify_block_thought() -> None:
    """Thought chunks join into a Thought block, with the last signature."""
    eid = EventId("e1")
    updates = [
        _update(eid, "thought", text="hmm"),
        _update(eid, "thought", text=" let's see", signature="sig123"),
    ]
    block = freeze_block("thought", updates)
    assert isinstance(block, Thought)
    assert block.text == "hmm let's see"
    assert block.signature == "sig123"


def test_reify_block_tool_call() -> None:
    """Call chunks join into a ToolCall with accumulated args (still a string)."""
    eid = EventId("e1")
    updates = [
        _update(eid, "tool_call", call_id="call_1", tool="get_weather"),
        _update(eid, "tool_call", args='{"city": "Pa'),
        _update(eid, "tool_call", args='ris"}'),
    ]
    block = freeze_block("tool_call", updates)
    assert isinstance(block, ToolCall)
    assert block.id == "call_1"
    assert block.tool == "get_weather"
    assert isinstance(block.args, str)
    assert json.loads(block.args) == {"city": "Paris"}


def test_reify_block_empty() -> None:
    """An empty update list still produces a valid block."""
    block = freeze_block("message", [])
    assert isinstance(block, Media)
    assert block.data == b""


def test_reify_block_unknown_kind_raises() -> None:
    """An unknown kind raises ValueError."""
    with pytest.raises(ValueError, match="unknown slot kind"):
        freeze_block("nope", [])


def test_reify_block_tool_result() -> None:
    """Result chunks join into a ToolResult with accumulated text and failed flag."""
    eid = EventId("e1")
    updates = [
        _update(eid, "tool_result", call_id="call_1", text="hello "),
        _update(eid, "tool_result", text="world"),
        _update(eid, "tool_result", failed=True),
    ]
    block = freeze_block("tool_result", updates)
    assert isinstance(block, ToolResult)
    assert block.call == "call_1"
    assert block.failed is True
    assert len(block.content) == 1
    assert isinstance(block.content[0], Media)
    assert block.content[0].data == b"hello world"


def test_reify_block_tool_result_empty() -> None:
    """An empty result list produces a ToolResult with empty content."""
    block = freeze_block("tool_result", [])
    assert isinstance(block, ToolResult)
    assert block.failed is False
    assert block.content[0].data == b""


# ── to_events_and_live_updates: the basic flow ──────────────────────────────


async def test_text_yields_updates_then_final_event_on_slot_end() -> None:
    """One LiveUpdate per delta, then one complete Event on SlotEnd."""
    items = await _drain(
        [
            TextDelta(0, "Let me"),
            TextDelta(0, " check the"),
            TextDelta(0, " config."),
            SlotEnd(0),
        ]
    )
    # 3 LiveUpdates + 1 final Event
    assert len(items) == 4
    for i in range(3):
        chunk = items[i]
        assert isinstance(chunk, MessageUpdate)
        assert chunk.text

    final = items[3]
    assert isinstance(final, Event)
    assert final.kind == "message"
    assert final.complete is True
    assert final.author == ASSISTANT
    block = final.content[0]
    assert isinstance(block, Media)
    assert block.data == b"Let me check the config."


async def test_updates_share_id_with_final_event() -> None:
    """LiveUpdate.id matches the final Event.id for the same slot."""
    items = await _drain(
        [
            TextDelta(0, "hello"),
            SlotEnd(0),
        ]
    )
    updates = [i for i in items if isinstance(i, LiveUpdate)]
    finals = [i for i in items if isinstance(i, Event)]
    assert len(updates) == 1
    assert len(finals) == 1
    assert updates[0].id == finals[0].id


async def test_distinct_slots_get_distinct_ids_and_variants() -> None:
    """A thought slot and a text slot get separate ids and distinct variants."""
    items = await _drain(
        [
            ThoughtDelta(0, "hmm"),
            ThoughtDelta(0, " let's see", signature="sig123"),
            SlotEnd(0),
            TextDelta(1, "ok"),
            SlotEnd(1),
        ]
    )
    updates = [i for i in items if isinstance(i, LiveUpdate)]
    finals = [i for i in items if isinstance(i, Event)]

    # 3 LiveUpdates: ThoughtChunk(0), ThoughtChunk(0), MessageChunk(1)
    assert len(updates) == 3
    assert isinstance(updates[0], ThoughtUpdate)
    assert isinstance(updates[2], MessageUpdate)
    assert updates[0].id != updates[2].id

    # 2 final Events
    assert len(finals) == 2
    thought_final = [f for f in finals if f.kind == "thought"][0]
    assert thought_final.complete is True
    block = thought_final.content[0]
    assert isinstance(block, Thought)
    assert block.text == "hmm let's see"
    assert block.signature == "sig123"


async def test_tool_call_args_are_a_string_and_never_parsed_here() -> None:
    """Partial arguments must never become executable (DESIGN2 §3)."""
    deltas: list[Delta] = [
        CallDelta(0, id="call_1", tool="get_weather"),
        CallDelta(0, args='{"city": "Pa'),
        CallDelta(0, args='ris"}'),
        SlotEnd(0),
    ]

    # A prefix produces fragment args (not valid JSON).
    eid = EventId("e1")
    prefix_updates = [
        _update(eid, "tool_call", call_id="call_1", tool="get_weather"),
        _update(eid, "tool_call", args='{"city": "Pa'),
    ]
    snap = freeze_block("tool_call", prefix_updates)
    assert isinstance(snap, ToolCall)
    with pytest.raises(json.JSONDecodeError):
        json.loads(snap.args)

    # The full stream produces valid JSON, but accumulate never parses it.
    items = await _drain(deltas)
    finals = [i for i in items if isinstance(i, Event) and i.kind == "tool_call"]
    final = finals[0]
    assert final.complete is True
    block = final.content[0]
    assert isinstance(block, ToolCall)
    assert isinstance(block.args, str)
    assert json.loads(block.args) == {"city": "Paris"}


async def test_author_is_assistant_on_every_event() -> None:
    """The assistant is ``author`` on every emitted event."""
    items = await _drain([TextDelta(0, "hi"), SlotEnd(0)])
    for item in items:
        if isinstance(item, Event):
            assert item.author == ASSISTANT


async def test_usage_event_carries_raw_provider_counts_and_stop() -> None:
    """The terminal usage event carries provider counts and stop/detail."""
    items = await _drain(
        [TextDelta(0, "hi"), SlotEnd(0), Finish(Stop.END, _usage(model="claude"))]
    )
    usage = [i for i in items if isinstance(i, Event) and i.kind == "usage"][0]
    assert usage.meta["model"] == "claude"
    assert usage.meta["input"] == 10
    assert usage.meta["output"] == 5
    assert usage.meta["stop"] == "END"
    assert usage.complete is True


async def test_slot_end_yields_event_before_finish() -> None:
    """A slot's Event is yielded as soon as its SlotEnd arrives."""
    items = await _drain(
        [
            TextDelta(0, "hi"),
            SlotEnd(0),
            Finish(Stop.END, _usage()),
        ]
    )
    # First Event should be the slot Event, then usage
    assert isinstance(items[1], Event)
    assert items[1].kind == "message"
    assert isinstance(items[2], Event)
    assert items[2].kind == "usage"


# ── The one-slot-open-at-a-time contract is enforced, loudly ──────────────


async def test_delta_for_a_different_slot_while_one_is_open_raises() -> None:
    """A delta naming another slot before the open one's SlotEnd is a bug."""
    with pytest.raises(AssertionError):
        await _drain([TextDelta(0, "hi"), ThoughtDelta(1, "hmm")])


async def test_slot_end_not_matching_the_open_slot_raises() -> None:
    """A SlotEnd for a slot other than the one open is a bug."""
    with pytest.raises(AssertionError):
        await _drain([TextDelta(0, "hi"), SlotEnd(1)])


async def test_slot_end_with_no_open_slot_raises() -> None:
    """A stray SlotEnd with nothing open is a bug."""
    with pytest.raises(AssertionError):
        await _drain([SlotEnd(0)])


async def test_finish_while_a_slot_is_still_open_raises() -> None:
    """Finish arriving before the open slot's SlotEnd is a bug."""
    with pytest.raises(AssertionError):
        await _drain([TextDelta(0, "hi"), Finish(Stop.END, _usage())])


async def test_slot_number_reused_after_close_is_a_fresh_block() -> None:
    """A later block reusing a retired slot number gets a new id, not the old one."""
    items = await _drain(
        [
            TextDelta(0, "first"),
            SlotEnd(0),
            TextDelta(0, "second"),
            SlotEnd(0),
        ]
    )
    finals = [i for i in items if isinstance(i, Event)]
    assert len(finals) == 2
    assert finals[0].id != finals[1].id


# ── Reify after any prefix is structurally valid ───────────────────────────


def test_reify_block_after_any_prefix_is_structurally_valid() -> None:
    """Joining updates after any prefix produces a structurally valid block."""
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
        by_kind: dict[str, list[LiveUpdate]] = {}
        for u in prefix:
            kind = {
                MessageUpdate: "message",
                ThoughtUpdate: "thought",
                ToolCallUpdate: "tool_call",
                ToolResultUpdate: "tool_result",
            }[type(u)]
            by_kind.setdefault(kind, []).append(u)
        for kind, kind_updates in by_kind.items():
            block = freeze_block(kind, kind_updates)
            if kind == "message":
                assert isinstance(block, Media)
            elif kind == "thought":
                assert isinstance(block, Thought)
            elif kind == "tool_call":
                assert isinstance(block, ToolCall)
            elif kind == "tool_result":
                assert isinstance(block, ToolResult)


# ── LiveUpdate carries per-variant fields, not infer_engine types ──────────


async def test_message_chunk_carries_text_increment() -> None:
    """A TextDelta becomes a MessageChunk with text populated."""
    items = await _drain([TextDelta(0, "hello"), SlotEnd(0)])
    u = [i for i in items if isinstance(i, MessageUpdate)][0]
    assert u.text == "hello"


async def test_thought_chunk_carries_signature() -> None:
    """A ThoughtDelta becomes a ThoughtChunk with text and signature."""
    items = await _drain([ThoughtDelta(0, "hmm", signature="sig"), SlotEnd(0)])
    u = [i for i in items if isinstance(i, ThoughtUpdate)][0]
    assert u.text == "hmm"
    assert u.signature == "sig"


async def test_tool_call_chunk_carries_call_id_tool_args() -> None:
    """A CallDelta becomes a ToolCallChunk with call_id, tool, args."""
    items = await _drain(
        [
            CallDelta(0, id="c1", tool="run", args='{"x":1}'),
            SlotEnd(0),
        ]
    )
    u = [i for i in items if isinstance(i, ToolCallUpdate)][0]
    assert u.call_id == "c1"
    assert u.tool == "run"
    assert u.args == '{"x":1}'
