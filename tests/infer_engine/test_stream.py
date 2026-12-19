"""Contract tests for ``infer_engine.stream`` -- the Delta-stream walker.

No model, no network: ``stream_live_updates`` is exercised with synthetic
``Delta`` sequences.  The contract under test is the one documented in
:mod:`patchbay_llm.infer_engine.delta` (at most one slot open at a time, every
``SlotEnd`` matches the open slot, no slot open at ``Finish``, ``Finish`` is
last) plus the streaming shape: one ``LiveUpdate`` per content delta, a
``SlotComplete`` on ``SlotEnd``, and the ``Finish`` on stream end.
"""

from typing import AsyncIterator

import pytest

from patchbay_llm.events import EventId, new_id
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
from patchbay_llm.infer_engine.stream import (
    SlotComplete,
    StreamContractError,
    stream_live_updates,
)
from patchbay_llm.live_updates import LiveUpdate, MessageUpdate


def _usage(model: str = "m") -> Usage:
    return Usage(
        model=model, input=10, cache_read=0, cache_write=0, output=5, thought=0
    )


async def _stream(deltas: list[Delta]) -> AsyncIterator[Delta]:
    for d in deltas:
        yield d


async def _drain(
    deltas: list[Delta],
) -> list[LiveUpdate | SlotComplete | Finish]:
    return [item async for item in stream_live_updates(_stream(deltas))]


# ── Basic flow ──────────────────────────────────────────────────────────────


async def test_text_yields_updates_then_slot_complete() -> None:
    """One LiveUpdate per content delta, then one SlotComplete on SlotEnd."""
    items = await _drain(
        [
            TextDelta(0, "Let me"),
            TextDelta(0, " check the"),
            TextDelta(0, " config."),
            SlotEnd(0),
        ]
    )
    assert len(items) == 4
    for i in range(3):
        assert isinstance(items[i], MessageUpdate)
    complete = items[3]
    assert isinstance(complete, SlotComplete)
    assert complete.kind == "message"
    assert len(complete.updates) == 3


async def test_updates_share_id_with_slot_complete() -> None:
    """LiveUpdate.id matches SlotComplete.id for the same slot."""
    items = await _drain([TextDelta(0, "hello"), SlotEnd(0)])
    updates = [i for i in items if isinstance(i, LiveUpdate)]
    complete = [i for i in items if isinstance(i, SlotComplete)]
    assert len(updates) == 1
    assert len(complete) == 1
    assert updates[0].id == complete[0].id


async def test_distinct_slots_get_distinct_ids() -> None:
    """A thought slot and a text slot get separate ids."""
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
    completes = [i for i in items if isinstance(i, SlotComplete)]
    assert len(updates) == 3
    assert len(completes) == 2
    assert updates[0].id != updates[2].id
    assert completes[0].id != completes[1].id
    assert completes[0].kind == "thought"
    assert completes[1].kind == "message"


async def test_slot_complete_before_finish() -> None:
    """A slot's SlotComplete is yielded before Finish."""
    items = await _drain(
        [
            TextDelta(0, "hi"),
            SlotEnd(0),
            Finish(Stop.END, _usage()),
        ]
    )
    assert isinstance(items[1], SlotComplete)
    assert items[1].kind == "message"
    assert isinstance(items[2], Finish)
    assert items[2].stop == Stop.END


async def test_finish_carries_usage_and_stop() -> None:
    """Finish carries the Stop reason and Usage counts verbatim."""
    usage = _usage(model="claude")
    items = await _drain([TextDelta(0, "hi"), SlotEnd(0), Finish(Stop.END, usage)])
    finished = [i for i in items if isinstance(i, Finish)][0]
    assert finished.stop == Stop.END
    assert finished.usage is usage


async def test_tool_call_kind_is_tool_call() -> None:
    """A CallDelta slot is classified as kind 'tool_call'."""
    items = await _drain(
        [
            CallDelta(0, id="c1", tool="run", args='{"x":1}'),
            SlotEnd(0),
        ]
    )
    complete = [i for i in items if isinstance(i, SlotComplete)][0]
    assert complete.kind == "tool_call"


async def test_slot_number_reused_after_close_is_a_fresh_slot() -> None:
    """A later block reusing a retired slot number gets a new id."""
    items = await _drain(
        [
            TextDelta(0, "first"),
            SlotEnd(0),
            TextDelta(0, "second"),
            SlotEnd(0),
        ]
    )
    completes = [i for i in items if isinstance(i, SlotComplete)]
    assert len(completes) == 2
    assert completes[0].id != completes[1].id


# ── The one-slot-open-at-a-time contract is enforced, loudly ──────────────


async def test_delta_for_a_different_slot_while_one_is_open_raises() -> None:
    """A delta naming another slot before the open one's SlotEnd is a bug."""
    with pytest.raises(StreamContractError):
        await _drain([TextDelta(0, "hi"), ThoughtDelta(1, "hmm")])


async def test_slot_end_not_matching_the_open_slot_raises() -> None:
    """A SlotEnd for a slot other than the one open is a bug."""
    with pytest.raises(StreamContractError):
        await _drain([TextDelta(0, "hi"), SlotEnd(1)])


async def test_slot_end_with_no_open_slot_raises() -> None:
    """A stray SlotEnd with nothing open is a bug."""
    with pytest.raises(StreamContractError):
        await _drain([SlotEnd(0)])


async def test_finish_while_a_slot_is_still_open_raises() -> None:
    """Finish arriving before the open slot's SlotEnd is a bug."""
    with pytest.raises(StreamContractError):
        await _drain([TextDelta(0, "hi"), Finish(Stop.END, _usage())])


# ── id_factory is respected ──────────────────────────────────────────────


async def test_id_factory_supplies_slot_ids() -> None:
    """A caller-supplied id_factory controls the EventId minting."""

    class Counter:
        """A simple incrementing id factory for the test."""

        n = 0

        def __call__(self) -> EventId:
            self.n += 1
            return EventId(f"custom-{self.n}")

    factory = Counter()

    async def gen() -> AsyncIterator[Delta]:
        yield TextDelta(0, "hi")
        yield SlotEnd(0)

    items = [item async for item in stream_live_updates(gen(), id_factory=factory)]
    updates = [i for i in items if isinstance(i, LiveUpdate)]
    complete = [i for i in items if isinstance(i, SlotComplete)][0]
    assert updates[0].id == EventId("custom-1")
    assert complete.id == EventId("custom-1")
    assert factory.n == 1


async def test_default_id_factory_mints_uuids() -> None:
    """Without an id_factory, new_id() (UUIDv4) is used."""

    async def gen() -> AsyncIterator[Delta]:
        yield TextDelta(0, "hi")
        yield SlotEnd(0)

    items = [item async for item in stream_live_updates(gen())]
    complete = [i for i in items if isinstance(i, SlotComplete)][0]
    # new_id() returns a UUIDv4 string -- 36 chars with dashes.
    assert len(complete.id) == 36
    assert "-" in complete.id
    _ = new_id  # imported; keep the reference honest
