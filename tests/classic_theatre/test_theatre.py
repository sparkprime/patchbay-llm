"""Contract tests for the theatre: the classic theatre's arbiter.

No engine, no network: two scripted participants and the journal are the
whole world.  The human participant is the real one, driven by a source
that answers from a list and then raises EOFError -- which is how every
test here ends the run.
"""

import asyncio
from typing import AsyncGenerator, Sequence

import pytest

from patchbay_llm.classic_theatre.conversation import ASSISTANT, HUMAN
from patchbay_llm.classic_theatre.theatre import Item, Listener, Theatre
from patchbay_llm.events import Event, EventId, Media, Stop, new_id
from patchbay_llm.live_updates import MessageUpdate
from patchbay_llm.participants.human import HumanParticipant, Source


def _message(author: str, text: str) -> Event:
    """A complete text message event."""
    return Event(
        id=new_id(),
        timestamp=0.0,
        kind="message",
        content=(Media("text/plain", text.encode("utf-8")),),
        author=author,
        complete=True,
    )


def _source(lines: list[str]) -> Source:
    """A source that answers from `lines`, then raises EOFError."""
    remaining = iter(lines)

    async def source() -> str:
        try:
            return next(remaining)
        except StopIteration:
            raise EOFError from None

    return source


def _noop_listener() -> Listener:
    """A listener that discards everything."""

    async def listener(item: Item) -> None:
        del item

    return listener


class _ScriptedParticipant:
    """An assistant that replays one scripted list of items per turn."""

    def __init__(self, turns: list[list[Item]]) -> None:
        self.name = ASSISTANT
        self._turns = iter(turns)

    async def act(self, state: Sequence[Event]) -> AsyncGenerator[Item, None]:
        """Replay this turn's scripted items, ignoring state."""
        del state
        try:
            items = next(self._turns)
        except StopIteration:
            return
        for item in items:
            yield item


class _HangingParticipant:
    """An assistant that streams one chunk, then hangs until cancelled."""

    def __init__(self) -> None:
        self.name = ASSISTANT
        self.started = asyncio.Event()

    async def act(self, state: Sequence[Event]) -> AsyncGenerator[Item, None]:
        """Stream one chunk, then hang; only cancel() ends the turn."""
        del state
        yield MessageUpdate(id=EventId("slot-1"), text="partial ")
        self.started.set()
        await asyncio.Event().wait()  # never set: only cancel() ends this
        yield _message(ASSISTANT, "unreached")


class _ExplodingParticipant:
    """An assistant whose turn streams a chunk, then raises."""

    def __init__(self) -> None:
        self.name = ASSISTANT

    async def act(self, state: Sequence[Event]) -> AsyncGenerator[Item, None]:
        """Stream one chunk, then fail the turn."""
        del state
        yield MessageUpdate(id=EventId("slot-1"), text="partial ")
        raise RuntimeError("boom")


@pytest.mark.asyncio
async def test_scripted_dialogue_alternates_and_journals() -> None:
    """The journal holds both turns in order; the listener sees every item."""
    items: list[Item] = []

    async def listener(item: Item) -> None:
        items.append(item)

    assistant = _ScriptedParticipant(
        turns=[
            [
                MessageUpdate(id=EventId("s1"), text="hel"),
                MessageUpdate(id=EventId("s1"), text="lo"),
                _message(ASSISTANT, "hello"),
            ]
        ]
    )
    theatre = Theatre(
        participants={
            HUMAN: HumanParticipant(source=_source(["hi"]), name=HUMAN),
            ASSISTANT: assistant,
        },
        listener=listener,
    )
    with pytest.raises(EOFError):
        await theatre.run()

    # Neither participant yielded a turn_end: the theatre supplied both.
    assert [(e.kind, e.author) for e in theatre.state] == [
        ("message", HUMAN),
        ("turn_end", HUMAN),
        ("message", ASSISTANT),
        ("turn_end", ASSISTANT),
    ]
    # The listener saw the live updates too, interleaved before their events.
    assert [type(i).__name__ for i in items] == [
        "Event",
        "Event",
        "MessageUpdate",
        "MessageUpdate",
        "Event",
        "Event",
    ]


@pytest.mark.asyncio
async def test_cancel_preempts_only_the_model_turn() -> None:
    """cancel() truncates the model's turn and hands the floor back."""
    assistant = _HangingParticipant()
    theatre = Theatre(
        participants={
            HUMAN: HumanParticipant(source=_source(["hi"]), name=HUMAN),
            ASSISTANT: assistant,
        },
        listener=_noop_listener(),
    )
    run_task = asyncio.create_task(theatre.run())
    await assistant.started.wait()
    assert theatre.cancel() is True

    with pytest.raises(EOFError):  # the human got the floor back, then EOF
        await run_task

    truncated = [e for e in theatre.state if not e.complete]
    assert len(truncated) == 1
    assert truncated[0].id == EventId("slot-1")
    assert truncated[0].kind == "message"
    block = truncated[0].content[0]
    assert isinstance(block, Media)
    assert block.data == b"partial "

    ends = [e for e in theatre.state if e.kind == "turn_end"]
    assert ends[-1].author == ASSISTANT
    assert ends[-1].meta["reason"] == "cancelled"


@pytest.mark.asyncio
async def test_cancel_is_a_noop_while_the_human_holds_the_floor() -> None:
    """The human's turn is the theatre waiting for input: nothing to cancel."""
    parked = asyncio.Event()
    release = asyncio.Event()

    async def parked_source() -> str:
        """Signal, then wait until released and return a line."""
        parked.set()
        await release.wait()
        return "too late"

    theatre = Theatre(
        participants={
            HUMAN: HumanParticipant(source=parked_source, name=HUMAN),
            ASSISTANT: _ScriptedParticipant(turns=[]),
        },
        listener=_noop_listener(),
    )
    run_task = asyncio.create_task(theatre.run())
    await parked.wait()

    assert theatre.cancel() is False

    # close() does not interrupt the human's turn: run() ends when the source
    # returns, and the line it returns is dropped.
    theatre.close()
    await asyncio.sleep(0)
    assert not run_task.done()
    release.set()
    await run_task  # returns normally: close() is not a cancellation
    assert not theatre.state


@pytest.mark.asyncio
async def test_cancelling_the_run_task_while_the_human_holds_the_floor() -> None:
    """Cancelling run()'s own task is a plain asyncio cancel: it propagates."""
    parked = asyncio.Event()

    async def parked_source() -> str:
        """Signal, then never return a line."""
        parked.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    theatre = Theatre(
        participants={
            HUMAN: HumanParticipant(source=parked_source, name=HUMAN),
            ASSISTANT: _ScriptedParticipant(turns=[]),
        },
        listener=_noop_listener(),
    )
    run_task = asyncio.create_task(theatre.run())
    await parked.wait()

    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run_task


@pytest.mark.asyncio
async def test_close_ends_the_run_mid_turn() -> None:
    """close() stops the run wherever it is parked, journalling as it goes."""
    assistant = _HangingParticipant()
    theatre = Theatre(
        participants={
            HUMAN: HumanParticipant(source=_source(["hi"]), name=HUMAN),
            ASSISTANT: assistant,
        },
        listener=_noop_listener(),
    )
    run_task = asyncio.create_task(theatre.run())
    await assistant.started.wait()

    theatre.close()
    await run_task

    # A mid-turn close journals the interruption on its way down.
    ends = [e for e in theatre.state if e.kind == "turn_end"]
    assert ends[-1].meta["reason"] == "cancelled"
    assert len([e for e in theatre.state if not e.complete]) == 1


@pytest.mark.asyncio
async def test_a_truncated_reply_ends_its_turn_with_cap() -> None:
    """The usage event's stop tells the theatre the reply hit its length limit."""

    def usage_event(stop: Stop) -> Event:
        return Event(
            id=EventId(f"u-{stop.name}"),
            timestamp=0.0,
            kind="usage",
            author=ASSISTANT,
            meta={"stop": stop},
            complete=True,
        )

    assistant = _ScriptedParticipant(
        turns=[
            [_message(ASSISTANT, "cut of"), usage_event(Stop.LENGTH)],
            [_message(ASSISTANT, "fine"), usage_event(Stop.END)],
        ]
    )
    theatre = Theatre(
        participants={
            HUMAN: HumanParticipant(source=_source(["one", "two"]), name=HUMAN),
            ASSISTANT: assistant,
        },
        listener=_noop_listener(),
    )
    with pytest.raises(EOFError):
        await theatre.run()

    ends = [e for e in theatre.state if e.kind == "turn_end" and e.author == ASSISTANT]
    assert [e.meta["reason"] for e in ends] == ["cap", "relinquished"]


@pytest.mark.asyncio
async def test_close_from_inside_the_run_ends_it() -> None:
    """A source may close() its own theatre and return: the line is dropped."""
    holder: list[Theatre] = []

    async def closing_source() -> str:
        """Close the theatre from inside its own run, then return a line."""
        holder[0].close()
        return "too late"

    theatre = Theatre(
        participants={
            HUMAN: HumanParticipant(source=closing_source, name=HUMAN),
            ASSISTANT: _ScriptedParticipant(turns=[]),
        },
        listener=_noop_listener(),
    )
    holder.append(theatre)
    await theatre.run()
    assert not theatre.state  # the returned line was not journalled


@pytest.mark.asyncio
async def test_close_before_run_makes_run_a_noop() -> None:
    """A theatre closed before it ran returns from run() at once."""
    theatre = Theatre(
        participants={
            HUMAN: HumanParticipant(source=_source(["hi"]), name=HUMAN),
            ASSISTANT: _ScriptedParticipant(turns=[]),
        },
        listener=_noop_listener(),
    )
    theatre.close()
    await theatre.run()
    assert not theatre.state


@pytest.mark.asyncio
async def test_cancelling_the_run_task_still_raises() -> None:
    """Cancelling the caller of run() is not close(): it propagates."""
    assistant = _HangingParticipant()
    theatre = Theatre(
        participants={
            HUMAN: HumanParticipant(source=_source(["hi"]), name=HUMAN),
            ASSISTANT: assistant,
        },
        listener=_noop_listener(),
    )
    run_task = asyncio.create_task(theatre.run())
    await assistant.started.wait()

    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run_task


@pytest.mark.asyncio
async def test_participant_error_is_journalled_and_the_show_goes_on() -> None:
    """A failing turn is journalled as truncation + turn_end(error), not death."""
    theatre = Theatre(
        participants={
            HUMAN: HumanParticipant(source=_source(["hi"]), name=HUMAN),
            ASSISTANT: _ExplodingParticipant(),
        },
        listener=_noop_listener(),
    )
    with pytest.raises(EOFError):  # the loop continued: it was the human's turn
        await theatre.run()

    truncated = [e for e in theatre.state if not e.complete]
    assert len(truncated) == 1
    ends = [e for e in theatre.state if e.kind == "turn_end"]
    assert ends[-1].meta["reason"] == "error"
    assert "RuntimeError" in ends[-1].meta["error"]
