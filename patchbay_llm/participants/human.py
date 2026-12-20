"""The human participant: one line of input per turn.

`HumanParticipant` is constructor-injected with a `source` awaitable --
whatever the frontend reads input through: a terminal read, a protocol
handler delivering into a rendezvous cell -- and the `name` it
answers to.  `act` awaits one line and yields it as a complete `message`
event: one line, one turn, under the strict alternation of a classic
theatre.  It yields no `turn_end`: the theatre journals the ordinary one
when `act` returns.

The `message` kind is the classic theatre's convention (see
:mod:`patchbay_llm.classic_theatre.conversation`); it is minted here rather
than imported so that participants stay independent of any theatre module --
the same way :mod:`patchbay_llm.participants.llm` mints its own.

An end of input is the `source` raising (``EOFError`` is the
convention), which propagates out of `act` and ends the theatre's run:
input running out is not the human's turn, so it is not journalled.
"""

from time import time
from typing import AsyncGenerator, Awaitable, Callable, Sequence

from patchbay_llm.events import Event, Media, new_id

__all__ = ["HumanParticipant", "Source"]

Source = Callable[[], Awaitable[str]]


class HumanParticipant:
    """The human in a theatre.  `act` is one line of input, journalled."""

    def __init__(self, source: Source, name: str) -> None:
        self.name = name
        self._source = source

    async def act(self, state: Sequence[Event]) -> AsyncGenerator[Event, None]:
        """Await one line of input; yield it as a complete message."""
        del state  # the human does not read the journal to speak
        text = await self._source()
        yield Event(
            id=new_id(),
            timestamp=time(),
            kind="message",
            content=(Media("text/plain", text.encode("utf-8")),),
            author=self.name,
            complete=True,
        )
