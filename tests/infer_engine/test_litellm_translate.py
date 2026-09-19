"""Direct adapter tests for ``_translate_delta`` / ``_SlotState`` (SEAM_REFACTOR §6).

No model, no network -- synthetic litellm-shaped chunk objects only.  These
exercises the channel-switch behaviour that ``_SlotState`` collapses onto one
``active``/``active_slot`` pair, asserts that every switch emits a ``SlotEnd``
for the previously active slot and mints a fresh slot number for the new one,
and covers the tool-index-reappears-after-a-detour case specifically (the real
bug the slot-retirement fix changed the behaviour of).

Every sequence produced is run through ``check_stream`` -- the engine-agnostic
validator of exactly the contract these sequences must satisfy -- so the
validator is exercised here against real adapter output rather than remaining
dead code.
"""

# pyright: reportPrivateUsage=false

from dataclasses import dataclass, field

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
from patchbay_llm.infer_engine.litellm import _SlotState, _translate_delta
from patchbay_llm.infer_engine.validation import check_stream

# --- synthetic litellm chunk shapes --------------------------------------


@dataclass
class _Function:
    name: str | None = None
    arguments: str | None = None


@dataclass
class _ToolCall:
    index: int = 0
    id: str | None = None
    function: _Function = field(default_factory=_Function)


@dataclass
class _ChunkDelta:
    """The slice of a litellm chunk ``choices[0].delta`` the adapter reads."""

    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[_ToolCall] | None = None


def _chunk(
    content: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[_ToolCall] | None = None,
) -> _ChunkDelta:
    return _ChunkDelta(
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=tool_calls,
    )


def _tool_call(
    index: int, call_id: str | None = None, name: str | None = None, args: str = ""
) -> _ToolCall:
    return _ToolCall(
        index=index, id=call_id, function=_Function(name=name, arguments=args)
    )


def _translate(*chunks: _ChunkDelta) -> list[Delta]:
    state = _SlotState()
    out: list[Delta] = []
    for c in chunks:
        out.extend(_translate_delta(c, state))
    return out


def _translate_closed(*chunks: _ChunkDelta) -> list[Delta]:
    """Translate chunks, then close any still-open slot, mirroring ``_stream``.

    ``_translate_delta`` only emits ``SlotEnd`` on a channel *switch*; the
    trailing ``SlotEnd`` for the final open slot is the stream loop's job (it
    yields it immediately before ``Finish``).  This helper reproduces that so a
    sequence can be run end-to-end through ``check_stream``.
    """
    state = _SlotState()
    out: list[Delta] = []
    for c in chunks:
        out.extend(_translate_delta(c, state))
    if state.active_slot is not None:
        out.append(SlotEnd(state.active_slot))
    return out


# --- the basic text -> tool -> text switch --------------------------------


def test_text_then_tool_then_text_emits_slot_end_on_each_switch() -> None:
    """Switching text -> tool[0] -> text emits SlotEnd twice and three slots."""
    deltas = _translate(
        _chunk(content="hi"),
        _chunk(tool_calls=[_tool_call(0, call_id="c1", name="run", args='{"x":1}')]),
        _chunk(content="more"),
    )
    assert deltas == [
        TextDelta(0, "hi"),
        SlotEnd(0),
        CallDelta(1, id="c1", tool="run", args='{"x":1}'),
        SlotEnd(1),
        TextDelta(2, "more"),
    ]
    check_stream(
        _translate_closed(
            _chunk(content="hi"),
            _chunk(
                tool_calls=[_tool_call(0, call_id="c1", name="run", args='{"x":1}')]
            ),
            _chunk(content="more"),
        )
        + [Finish(Stop.END, _usage())]
    )


def test_thought_then_text_emits_slot_end_for_thought() -> None:
    """Switching thought -> text emits a SlotEnd for the thought slot."""
    deltas = _translate(
        _chunk(reasoning_content="hmm"),
        _chunk(content="ok"),
    )
    assert deltas == [
        ThoughtDelta(0, text="hmm"),
        SlotEnd(0),
        TextDelta(1, "ok"),
    ]
    check_stream(
        _translate_closed(
            _chunk(reasoning_content="hmm"),
            _chunk(content="ok"),
        )
        + [Finish(Stop.END, _usage())]
    )


def test_same_channel_keeps_slot_and_emits_no_slot_end() -> None:
    """Two text chunks in a row share one slot; no SlotEnd between them."""
    deltas = _translate(
        _chunk(content="a"),
        _chunk(content="b"),
        _chunk(content="c"),
    )
    assert deltas == [
        TextDelta(0, "a"),
        TextDelta(0, "b"),
        TextDelta(0, "c"),
    ]
    check_stream(deltas + [SlotEnd(0), Finish(Stop.END, _usage())])


# --- the tool-index-reappears-after-a-detour case (the bug the fix fixed) --


def test_tool_index_reappears_after_detour_gets_fresh_slot() -> None:
    """A tool-call index that reappears after a text detour mints a new slot.

    This is the real behaviour change the fix made: previously
    ``tool_slots`` was a *persistent* map, so a reused index got its old,
    already-``SlotEnd``'d slot number back -- content arriving after that
    slot's ``SlotEnd``, a direct contract violation.  It now mints a fresh
    slot, matching text/thought.
    """
    deltas = _translate(
        _chunk(tool_calls=[_tool_call(0, call_id="c1", name="run")]),
        _chunk(content="interlude"),
        _chunk(tool_calls=[_tool_call(0, args='{"x":1}')]),
    )
    assert deltas == [
        CallDelta(0, id="c1", tool="run", args=""),
        SlotEnd(0),
        TextDelta(1, "interlude"),
        SlotEnd(1),
        CallDelta(2, args='{"x":1}'),
    ]
    # The reappearance got slot 2, not the retired slot 0.
    assert isinstance(deltas[-1], CallDelta)
    assert deltas[-1].slot == 2
    check_stream(deltas + [SlotEnd(2), Finish(Stop.END, _usage())])


def test_two_distinct_tool_indices_get_distinct_slots() -> None:
    """Two tool calls with different indices in one chunk get separate slots."""
    deltas = _translate(
        _chunk(
            tool_calls=[
                _tool_call(0, call_id="c0", name="a"),
                _tool_call(1, call_id="c1", name="b"),
            ]
        ),
    )
    assert deltas == [
        CallDelta(0, id="c0", tool="a", args=""),
        SlotEnd(0),
        CallDelta(1, id="c1", tool="b", args=""),
    ]
    check_stream(deltas + [SlotEnd(1), Finish(Stop.END, _usage())])


# --- the contract is enforced: bad adapter output is caught ---------------


def test_check_stream_catches_cross_slot_delta() -> None:
    """check_stream raises when a delta names another slot while one is open."""
    with pytest.raises(AssertionError, match="still open"):
        check_stream([TextDelta(0, "hi"), ThoughtDelta(1, "hmm")])


def test_check_stream_catches_mismatched_slot_end() -> None:
    """check_stream raises when a SlotEnd doesn't match the open slot."""
    with pytest.raises(AssertionError, match="does not match"):
        check_stream([TextDelta(0, "hi"), SlotEnd(1)])


def test_check_stream_catches_stray_slot_end() -> None:
    """check_stream raises when a SlotEnd arrives with nothing open."""
    with pytest.raises(AssertionError, match="no slot open"):
        check_stream([SlotEnd(0)])


def test_check_stream_catches_finish_with_slot_open() -> None:
    """check_stream raises when Finish arrives before the open slot's SlotEnd."""
    with pytest.raises(AssertionError, match="still open"):
        check_stream([TextDelta(0, "hi"), Finish(Stop.END, _usage())])


def test_check_stream_catches_delta_after_finish() -> None:
    """check_stream raises when any delta follows Finish."""
    with pytest.raises(AssertionError, match="after Finish"):
        check_stream(
            [
                TextDelta(0, "hi"),
                SlotEnd(0),
                Finish(Stop.END, _usage()),
                TextDelta(1, "x"),
            ]
        )


# --- helpers --------------------------------------------------------------


def _usage(model: str = "m") -> Usage:
    return Usage(
        model=model, input=10, cache_read=0, cache_write=0, output=5, thought=0
    )
