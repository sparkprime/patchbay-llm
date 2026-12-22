"""The classic theatre's arbiter.

`Theatre` owns the journal and hands the floor to one participant at a
time: whoever `turn_at` says is next.  Participants are black boxes that
stream items when shown state; the theatre absorbs what they yield --
`Event`s are appended to the journal, and everything is forwarded, in
order, to the `listener` -- and takes the floor back when their `act`
ends.

The two participants are handled asymmetrically, on purpose.  The human's
turn is the theatre waiting for input: it runs inline, in the task that
called `run()`, and the theatre never interrupts it -- a source is
responsible for returning or raising when its frontend wants out (the REPL's
`Ctrl-C` raises inside `input()`; an ACP session releases its input cell).
Every other turn runs as its own child task, which is what lets `cancel()`
break out of network I/O without waiting for the next chunk: it preempts only
the floor-holder's turn -- the journal keeps the partial, a truncated
`complete=False` event and a `turn_end` with reason `cancelled` -- and the
floor passes back.  `cancel()` while the human holds the floor is a no-op
that reports `False`: only the model can be interrupted.

A turn ends when its participant's `act` does.  The theatre journals the
`turn_end` itself: reason `cap` if the participant's last usage event says
the reply hit its length limit, otherwise `relinquished`.  Participants
yield no `turn_end` of their own.

`close()` ends the performance: it interrupts the model's turn if there is
one, and `run()` then returns normally.  If the human holds the floor,
`close()` only marks the theatre closed: `run()` returns once the source
does, and the line it returns is dropped.  A participant that raises has its
turn journalled as a `turn_end` with reason `error` and the show goes on: a
failure is a fact about the participant, not a reason to stop arbitrating.
"""

import asyncio
from time import time
from typing import Any, AsyncGenerator, Awaitable, Callable, Literal, Mapping, Union

from patchbay_llm.events import Event, Stop, new_id
from patchbay_llm.freeze import event_kind, join_partial
from patchbay_llm.live_updates import LiveUpdate
from patchbay_llm.participants import Participant

__all__ = [
    "Theatre",
    "Item",
    "Listener",
    "Conversation",
    "ParticipantName",
    "HUMAN",
    "ASSISTANT",
    "CONTENT_KINDS",
    "turn_at",
    "turn_end",
]

Item = Union[Event, LiveUpdate]
"""Everything a participant can stream while it holds the floor."""

Listener = Callable[[Item], Awaitable[None]]
"""Receives every absorbed item -- Events and LiveUpdates alike, in order."""


Conversation = tuple[Event, ...]

ParticipantName = Literal["human", "assistant"]
HUMAN: ParticipantName = "human"
ASSISTANT: ParticipantName = "assistant"

CONTENT_KINDS = ("message", "thought", "tool_call", "tool_result")


def turn_at(state: Conversation) -> ParticipantName:
    """Two-party strict alternation.

    The next participant is whoever did *not* author the most recent content
    event or ``turn_end``.  An empty state is the human's turn (the human
    always speaks first).  ``turn_end`` is the explicit handoff signal; absent
    one, the last author of a content event is the speaker whose turn just
    ended -- both collapse to the same answer under strict alternation.
    """
    for e in reversed(state):
        if e.kind == "turn_end" or e.kind in CONTENT_KINDS:
            assert e.author is not None
            return ASSISTANT if e.author == HUMAN else HUMAN
    return HUMAN


def turn_end(
    participant: ParticipantName, reason: str = "relinquished", **meta: Any
) -> Event:
    """A ``turn_end`` event: ``participant`` relinquished the floor for ``reason``.

    ``meta.reason`` is one of ``relinquished`` (the participant chose to
    stop), ``cancelled`` (the theatre cut it off), ``cap`` (a limit was hit),
    or ``error``.  Extra `meta` keywords ride alongside -- e.g. the theatre
    records what a failed participant raised as ``error=<detail>``.
    """
    return Event(
        id=new_id(),
        timestamp=time(),
        kind="turn_end",
        author=participant,
        meta={"reason": reason, **meta},
        complete=True,
    )


def _truncated_event(updates: list[LiveUpdate], author: str) -> Event:
    """A `complete=False` Event for a slot interrupted mid-emission."""
    return Event(
        id=updates[0].id,
        timestamp=time(),
        kind=event_kind(updates),
        content=(join_partial(updates),),
        author=author,
        complete=False,
    )


class Theatre:
    """The arbiter: the journal's owner and the floor's manager.

    Construct it with the participants keyed by name and a listener that
    receives every streamed item.  `state` is the journal, public for
    inspection.  `run()` never returns on its own: it ends when `close()`
    is called (it then returns normally, journalling any interrupted turn),
    by whatever the human's source raises, or not at all.  `run()` uses the
    caller's task; cancelling that task raises `CancelledError` out of
    `run()` as usual, taking the model's turn down with it.
    """

    def __init__(
        self,
        participants: Mapping[ParticipantName, Participant],
        listener: Listener,
    ) -> None:
        self.state: Conversation = ()
        self._participants = participants
        self._listener = listener
        self._turn: asyncio.Task[None] | None = None
        self._closing = False
        self._cancel_next = False

    async def run(self) -> None:
        """Arbitrate until `close()`: hand the floor out, absorb what comes back."""
        while not self._closing:
            who = turn_at(self.state)
            if who == HUMAN:
                # The human's turn is the theatre waiting for input: it runs
                # inline and is never interrupted by the theatre.
                async for item in self._turn_items(who):
                    if self._closing:
                        return  # closed while waiting: this line is not a turn
                    await self._absorb(item)
            else:
                await self._assistant_turn()

    def cancel(self, *, include_next: bool = False) -> bool:
        """Preempt the current model turn; `False` if the human holds the floor."""
        turn = self._turn
        if turn is None:
            if include_next and turn_at(self.state) == ASSISTANT:
                self._cancel_next = True
                return True
            return False
        if not turn.done() and not turn.cancelling():
            turn.cancel()
            return True
        return False

    def change_config(self, key: str, value: str) -> None:
        """Record a session setting; the next turn sees the updated journal."""
        self.state += (
            Event(
                new_id(),
                time(),
                "config_change",
                HUMAN,
                meta={"key": key, "value": value},
            ),
        )

    def close(self) -> None:
        """End the performance: `run()` will return normally.

        Interrupts the model's turn if there is one.  If the human holds the
        floor nothing is interrupted: the source is expected to return or
        raise, and a line it returns is dropped rather than journalled.  Safe
        to call from inside the run itself (a source may `close()` and then
        just return).
        """
        self._closing = True
        self.cancel()

    async def _absorb(self, item: Item) -> None:
        """Journal an Event, then forward the item to the listener."""
        if isinstance(item, Event):
            self.state += (item,)
        await self._listener(item)

    async def _assistant_turn(self) -> None:
        """Run the assistant's turn as its own task, so `cancel()` can reach it.

        Waits with `asyncio.wait`, which does not re-raise the turn's own
        cancellation: a `CancelledError` here always means *our* caller was
        cancelled, and the turn goes down with it.
        """
        before = len(self.state)
        turn = asyncio.create_task(self._stream_assistant())
        self._turn = turn
        if self._cancel_next:
            self._cancel_next = False
            turn.cancel()
        try:
            await asyncio.wait({turn})
        except asyncio.CancelledError:
            if not turn.cancelling():
                turn.cancel()
            await asyncio.wait({turn})  # let it journal its interruption
            raise
        finally:
            self._turn = None
        if turn.cancelled():
            if len(self.state) == before:
                # The child was cancelled before its first step, so it never
                # journalled anything: journal the preemption here instead.
                await self._absorb(turn_end(ASSISTANT, "cancelled"))
        else:
            turn.result()  # surface anything the turn's own handling let out

    async def _turn_items(self, who: ParticipantName) -> AsyncGenerator[Item, None]:
        """A participant's turn: what `act` yields, closed by a `turn_end`.

        The theatre reads why the turn stopped from the last usage event
        (the model's `Stop`), if there was one, and supplies the `turn_end`.
        """
        stop: object = None
        async for item in self._participants[who].act(self.state):
            if isinstance(item, Event) and item.kind == "usage":
                stop = item.meta.get("stop")
            yield item
        yield turn_end(who, "cap" if stop is Stop.LENGTH else "relinquished")

    async def _stream_assistant(self) -> None:
        """Iterate the assistant's turn, tracking mid-emission slots."""
        open_updates: list[LiveUpdate] = []
        try:
            async for item in self._turn_items(ASSISTANT):
                if isinstance(item, Event):
                    open_updates = []
                else:
                    open_updates.append(item)
                await self._absorb(item)
        except asyncio.CancelledError:
            await self._journal_interrupted(open_updates, "cancelled")
            raise
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # A participant may raise anything, and a turn's failure is a
            # fact about the participant, not a reason to stop arbitrating:
            # journal the turn's end and the floor passes back.
            await self._journal_interrupted(open_updates, "error", repr(exc))

    async def _journal_interrupted(
        self,
        open_updates: list[LiveUpdate],
        reason: str,
        detail: str | None = None,
    ) -> None:
        """Journal the assistant's interrupted turn: partial content, then its end."""
        if open_updates:
            await self._absorb(_truncated_event(open_updates, ASSISTANT))
        if detail is None:
            await self._absorb(turn_end(ASSISTANT, reason))
        else:
            await self._absorb(turn_end(ASSISTANT, reason, error=detail))
