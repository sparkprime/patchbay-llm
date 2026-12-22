"""The classic LLM participant, with a stub inference engine."""

from decimal import Decimal
from pathlib import Path
from typing import AsyncIterator

import pytest

from patchbay_llm.classic_theatre.participant_llm import (
    LlmParticipant,
    Mode,
    Settings,
    accumulate,
)
from patchbay_llm.classic_theatre.theatre import HUMAN, turn_end
from patchbay_llm.events import Event, ToolCall, ToolResult, new_id
from patchbay_llm.infer_engine.catalogue import Catalogue, Facts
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
from patchbay_llm.infer_engine.engine import InferEngine
from patchbay_llm.infer_engine.prompt import Media, Message, Prompt
from patchbay_llm.infer_engine.request import Request
from patchbay_llm.infer_engine.stream import StreamContractError
from patchbay_llm.live_updates import LiveUpdate, MessageUpdate, ToolCallUpdate
from patchbay_llm.tools.runner import Runner

AUTHOR = "assistant"


def _usage(model: str = "m") -> Usage:
    return Usage(
        model=model, input=10, cache_read=0, cache_write=0, output=5, thought=0
    )


async def _stream(deltas: list[Delta]) -> AsyncIterator[Delta]:
    for d in deltas:
        yield d


async def _drain(deltas: list[Delta]) -> list[Event | LiveUpdate]:
    return [e async for e in accumulate(_stream(deltas), AUTHOR)]


# ── accumulate: the basic flow ──────────────────────────────────────────────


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
    assert final.author == AUTHOR
    block = final.content[0]
    assert isinstance(block, Media)
    assert block.data == b"Let me check the config."


async def test_updates_share_id_with_final_event() -> None:
    """LiveUpdate.id matches the final Event.id for the same slot."""
    items = await _drain([TextDelta(0, "hello"), SlotEnd(0)])
    updates = [i for i in items if isinstance(i, LiveUpdate)]
    finals = [i for i in items if isinstance(i, Event)]
    assert len(updates) == 1
    assert len(finals) == 1
    assert updates[0].id == finals[0].id


async def test_complete_tool_call_event_has_parsed_args() -> None:
    """A tool call that completes (SlotEnd arrives) is journalled as a ToolCall
    with parsed, executable args -- not raw JSON text."""
    deltas: list[Delta] = [
        CallDelta(0, id="call_1", tool="get_weather"),
        CallDelta(0, args='{"city": "Pa'),
        CallDelta(0, args='ris"}'),
        SlotEnd(0),
    ]
    items = await _drain(deltas)
    finals = [i for i in items if isinstance(i, Event) and i.kind == "tool_call"]
    final = finals[0]
    assert final.complete is True
    block = final.content[0]
    assert isinstance(block, ToolCall)
    assert block.args == {"city": "Paris"}


async def test_author_is_set_on_every_event() -> None:
    """``author`` is set on every emitted event."""
    items = await _drain([TextDelta(0, "hi"), SlotEnd(0)])
    for item in items:
        if isinstance(item, Event):
            assert item.author == AUTHOR


async def test_usage_event_carries_typed_usage_and_stop() -> None:
    """The terminal usage event carries a typed Usage and Stop under meta."""
    items = await _drain(
        [TextDelta(0, "hi"), SlotEnd(0), Finish(Stop.END, _usage(model="claude"))]
    )
    usage_event = [i for i in items if isinstance(i, Event) and i.kind == "usage"][0]
    usage = usage_event.meta["usage"]
    assert isinstance(usage, Usage)
    assert usage.model == "claude"
    assert usage.input == 10
    assert usage.output == 5
    assert usage_event.meta["stop"] is Stop.END
    assert usage_event.complete is True


async def test_slot_end_yields_event_before_finish() -> None:
    """A slot's Event is yielded as soon as its SlotEnd arrives."""
    items = await _drain(
        [
            TextDelta(0, "hi"),
            SlotEnd(0),
            Finish(Stop.END, _usage()),
        ]
    )
    assert isinstance(items[1], Event)
    assert items[1].kind == "message"
    assert isinstance(items[2], Event)
    assert items[2].kind == "usage"


async def test_delta_for_a_different_slot_while_one_is_open_raises() -> None:
    """A delta naming another slot before the open one's SlotEnd is a bug."""
    with pytest.raises(StreamContractError):
        await _drain([TextDelta(0, "hi"), ThoughtDelta(1, "hmm")])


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


async def test_tool_call_chunk_carries_call_id_tool_args() -> None:
    """A CallDelta becomes a ToolCallChunk with call_id, tool, args."""
    items = await _drain(
        [CallDelta(0, id="c1", tool="run", args='{"x":1}'), SlotEnd(0)]
    )
    u = [i for i in items if isinstance(i, ToolCallUpdate)][0]
    assert u.call_id == "c1"
    assert u.tool == "run"
    assert u.args == '{"x":1}'


# ── LlmParticipant: requests and replies ─────────────────


class _StubEngine(InferEngine):
    """An InferEngine that replays a fixed Delta sequence and records requests."""

    def __init__(self, deltas: list[Delta]) -> None:
        self._deltas = deltas
        self.requests: list[Request] = []

    def run(self, request: Request) -> AsyncIterator[Delta]:
        self.requests.append(request)
        return _stream(self._deltas)


def _participant(
    engine: InferEngine, *, system_prompt: str = "", catalogue: Catalogue | None = None
) -> LlmParticipant:
    return LlmParticipant(
        engine,
        AUTHOR,
        Runner(Path.cwd()),
        {},
        {"chat": Mode("Chat", (), system_prompt)},
        ("claude",),
        Settings("claude", "chat"),
        catalogue=catalogue,
    )


async def test_act_renders_state_and_calls_the_engine() -> None:
    """``act`` sends the journal and system prompt as an inference request."""
    engine = _StubEngine([TextDelta(0, "hi"), SlotEnd(0), Finish(Stop.END, _usage())])
    participant = _participant(engine, system_prompt="Be brief.")
    message = Media("text/plain", b"hi")
    history = (Event(new_id(), 0, "message", HUMAN, (message,)),)
    _ = [item async for item in participant.act(history)]
    assert len(engine.requests) == 1
    assert engine.requests[0].model == "claude"
    assert engine.requests[0].prompt == Prompt(
        directives=(Media("text/plain", b"Be brief."),),
        messages=(Message("user", (message,)),),
    )


async def test_act_leaves_the_ordinary_turn_end_to_the_theatre() -> None:
    """A reply that ended on its own yields no turn_end: the theatre adds it."""
    engine = _StubEngine([TextDelta(0, "hi"), SlotEnd(0), Finish(Stop.END, _usage())])
    participant = _participant(engine)
    items = [item async for item in participant.act(())]
    assert not [i for i in items if isinstance(i, Event) and i.kind == "turn_end"]


async def test_act_reports_a_truncated_reply_in_the_usage_event() -> None:
    """A reply cut off at max_output says so via the usage event's stop."""
    engine = _StubEngine(
        [TextDelta(0, "hi"), SlotEnd(0), Finish(Stop.LENGTH, _usage())]
    )
    participant = _participant(engine)
    items = [item async for item in participant.act(())]
    usage = [i for i in items if isinstance(i, Event) and i.kind == "usage"]
    assert usage[0].meta["stop"] is Stop.LENGTH


async def test_act_yields_live_updates_before_the_final_event() -> None:
    """Live updates stream before the slot's Event, same as accumulate alone."""
    engine = _StubEngine(
        [TextDelta(0, "hello"), SlotEnd(0), Finish(Stop.END, _usage())]
    )
    participant = _participant(engine)
    items = [item async for item in participant.act(())]
    kinds = [type(i).__name__ for i in items]
    assert kinds == ["MessageUpdate", "Event", "Event"]
    # message Event, then usage Event
    message_event, usage_event = (i for i in items if isinstance(i, Event))
    assert message_event.kind == "message"
    assert usage_event.kind == "usage"


class _CompactionCatalogue(Catalogue):
    """Count bytes as tokens for deterministic compaction thresholds."""

    def facts(self, model: str) -> Facts:
        return Facts(model, 4096, 256, 0, 0, {}, ())

    def price(self, usage: Usage) -> Decimal:
        raise AssertionError("compaction doesn't need prices")

    def measure(self, prompt: Prompt, model: str) -> int:
        return sum(len(part.data) for part in _media(prompt))


def _media(prompt: Prompt) -> list[Media]:
    return [
        part
        for parts in (
            prompt.directives,
            *(message.parts for message in prompt.messages),
        )
        for part in parts
        if isinstance(part, Media)
    ]


async def test_compaction_reuses_then_advances_the_participants_prefix() -> None:
    """Keep the open tool exchange verbatim and summarize from the previous view."""
    engine = _StubEngine(
        [TextDelta(0, "memory"), SlotEnd(0), Finish(Stop.END, _usage())]
    )
    participant = _participant(
        engine,
        system_prompt="Be brief.",
        catalogue=_CompactionCatalogue(),
    )
    old = Media("text/plain", b"a" * 3100)
    current = Media("text/plain", b"b" * 400)
    history = (
        Event(new_id(), 0, "message", HUMAN, (old,)),
        turn_end(AUTHOR),
        Event(new_id(), 0, "message", HUMAN, (current,)),
    )
    items = [item async for item in participant.act(history)]
    assert len(engine.requests) == 2
    first_summary = engine.requests[0]
    first_request = engine.requests[1]
    assert old in _media(first_summary.prompt)
    assert current not in _media(first_summary.prompt)
    assert old not in _media(first_request.prompt)
    assert current in _media(first_request.prompt)
    assert first_request.prompt.directives == (Media("text/plain", b"Be brief."),)
    assert [item.kind for item in items if isinstance(item, Event)] == [
        "message",
        "usage",
    ]

    call = ToolCall("call", "lookup", {})
    result = ToolResult(call.id, (Media("text/plain", b"result"),))
    in_progress = history + (
        Event(new_id(), 0, "tool_call", AUTHOR, (call,)),
        Event(new_id(), 0, "tool_result", AUTHOR, (result,)),
    )
    _ = [item async for item in participant.act(in_progress)]
    assert len(engine.requests) == 3
    assert engine.requests[-1].prompt.messages[:2] == first_request.prompt.messages
    assert engine.requests[-1].prompt.messages[-2:] == (
        Message("llm", (call,)),
        Message("user", (result,)),
    )

    latest = Media("text/plain", b"d" * 400)
    next_turn = in_progress + (
        Event(new_id(), 0, "message", AUTHOR, (Media("text/plain", b"c" * 2800),)),
        turn_end(AUTHOR),
        Event(new_id(), 0, "message", HUMAN, (latest,)),
    )
    _ = [item async for item in participant.act(next_turn)]
    assert len(engine.requests) == 5
    second_summary = engine.requests[3]
    second_request = engine.requests[4]
    source = _media(second_summary.prompt)
    assert first_request.prompt.messages[0].parts[0] in source
    assert current in source
    assert old not in source and latest not in source
    assert second_request.prompt.messages[1:] == (Message("user", (latest,)),)
    assert next_turn[0].content == (old,)

    _ = [item async for item in participant.act(history)]
    assert len(engine.requests) == 6
    assert engine.requests[-1].prompt == Prompt(
        directives=(Media("text/plain", b"Be brief."),),
        messages=(Message("user", (old,)), Message("user", (current,))),
    )
    _ = [item async for item in participant.act(next_turn)]
    assert len(engine.requests) == 7
    assert engine.requests[-1].prompt == second_request.prompt
