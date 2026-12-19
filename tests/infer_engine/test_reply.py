"""Contract tests for ``infer_engine.reply`` -- the drain helper.

``collect`` drives off ``stream_live_updates``, so it inherits the strict
one-slot-open-at-a-time enforcement.  These tests check that a normal stream
produces the expected ``Reply`` (parts in slot order, with parsed ToolCall
args) and that a malformed stream raises ``StreamContractError``.
"""

from typing import AsyncIterator

import pytest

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
from patchbay_llm.infer_engine.prompt import Media, Thought, ToolCall
from patchbay_llm.infer_engine.reply import collect
from patchbay_llm.infer_engine.stream import StreamContractError


def _usage() -> Usage:
    return Usage(model="m", input=10, cache_read=0, cache_write=0, output=5, thought=0)


async def _stream(deltas: list[Delta]) -> AsyncIterator[Delta]:
    for d in deltas:
        yield d


# ── Basic collection ─────────────────────────────────────────────────────────


async def test_collect_text_slot() -> None:
    """A single text slot becomes one Media part."""
    reply = await collect(
        _stream(
            [
                TextDelta(0, "hello "),
                TextDelta(0, "world"),
                SlotEnd(0),
                Finish(Stop.END, _usage()),
            ]
        )
    )
    assert len(reply.parts) == 1
    assert isinstance(reply.parts[0], Media)
    assert reply.parts[0].mime == "text/plain"
    assert reply.parts[0].data == b"hello world"
    assert reply.stop == Stop.END
    assert reply.usage.model == "m"


async def test_collect_thought_and_text() -> None:
    """A thought slot followed by a text slot produces parts in slot order."""
    reply = await collect(
        _stream(
            [
                ThoughtDelta(0, "hmm", signature="sig"),
                SlotEnd(0),
                TextDelta(1, "ok"),
                SlotEnd(1),
                Finish(Stop.END, _usage()),
            ]
        )
    )
    assert len(reply.parts) == 2
    assert isinstance(reply.parts[0], Thought)
    assert reply.parts[0].text == "hmm"
    assert reply.parts[0].signature == "sig"
    assert isinstance(reply.parts[1], Media)
    assert reply.parts[1].data == b"ok"


async def test_collect_tool_call_parses_args() -> None:
    """A tool-call slot becomes a ToolCall with *parsed* args (a Mapping)."""
    reply = await collect(
        _stream(
            [
                CallDelta(0, id="c1", tool="get_weather"),
                CallDelta(0, args='{"city": "Pa'),
                CallDelta(0, args='ris"}'),
                SlotEnd(0),
                Finish(Stop.TOOLS, _usage()),
            ]
        )
    )
    assert len(reply.parts) == 1
    call = reply.parts[0]
    assert isinstance(call, ToolCall)
    assert call.id == "c1"
    assert call.tool == "get_weather"
    assert call.args == {"city": "Paris"}
    assert reply.stop == Stop.TOOLS
    assert reply.calls == (call,)


async def test_collect_empty_tool_call_args() -> None:
    """A tool call with no args produces an empty dict."""
    reply = await collect(
        _stream(
            [
                CallDelta(0, id="c1", tool="noop"),
                SlotEnd(0),
                Finish(Stop.TOOLS, _usage()),
            ]
        )
    )
    call = reply.parts[0]
    assert isinstance(call, ToolCall)
    assert call.args == {}


async def test_collect_text_property_joins_text_parts() -> None:
    """Reply.text joins only the text/plain Media parts."""
    reply = await collect(
        _stream(
            [
                TextDelta(0, "first"),
                SlotEnd(0),
                ThoughtDelta(1, "hidden"),
                SlotEnd(1),
                TextDelta(2, "second"),
                SlotEnd(2),
                Finish(Stop.END, _usage()),
            ]
        )
    )
    assert reply.text == "firstsecond"


async def test_collect_as_message_is_llm_role() -> None:
    """Reply.as_message() is the identity that closes the tool loop."""
    reply = await collect(
        _stream(
            [
                TextDelta(0, "hi"),
                SlotEnd(0),
                Finish(Stop.END, _usage()),
            ]
        )
    )
    msg = reply.as_message()
    assert msg.role == "llm"
    assert msg.parts == reply.parts


async def test_collect_raises_without_finish() -> None:
    """A stream with no Finish raises RuntimeError."""
    with pytest.raises(RuntimeError, match="without a Finish"):
        await collect(
            _stream(
                [
                    TextDelta(0, "hi"),
                    SlotEnd(0),
                ]
            )
        )


# ── Strict slot enforcement ──────────────────────────────────────────────


async def test_collect_rejects_interleaved_slot_deltas() -> None:
    """A delta for another slot while one is open is a contract violation."""
    with pytest.raises(StreamContractError):
        await collect(
            _stream(
                [
                    TextDelta(0, "hi"),
                    ThoughtDelta(1, "hmm"),  # different slot while 0 is open
                    SlotEnd(0),
                    SlotEnd(1),
                    Finish(Stop.END, _usage()),
                ]
            )
        )


async def test_collect_rejects_slot_end_with_no_open_slot() -> None:
    """A stray SlotEnd with nothing open is a bug."""
    with pytest.raises(StreamContractError):
        await collect(
            _stream(
                [
                    SlotEnd(0),
                    Finish(Stop.END, _usage()),
                ]
            )
        )


async def test_collect_rejects_finish_while_slot_open() -> None:
    """Finish before the open slot's SlotEnd is a bug."""
    with pytest.raises(StreamContractError):
        await collect(
            _stream(
                [
                    TextDelta(0, "hi"),
                    Finish(Stop.END, _usage()),
                ]
            )
        )
