"""Participants: things that stream events when shown state.

``act(state) -> AsyncIterator[Event | LiveUpdate]`` is the whole protocol.
A participant is constructor-injected with everything it needs; it is handed
state at call time and nothing else, and it knows nothing about the theatre
that calls it.  Satisfaction is structural: there is no base class to
inherit.  ``Participant`` below is a Protocol for type checkers only.
"""

from typing import AsyncIterator, Protocol, Sequence, runtime_checkable

from patchbay_llm.events import Event
from patchbay_llm.live_updates import LiveUpdate

__all__ = ["Participant"]


@runtime_checkable
class Participant(Protocol):
    """Anything that can hold the floor in a theatre: a name and a turn's stream."""

    name: str

    def act(self, state: Sequence[Event]) -> AsyncIterator[Event | LiveUpdate]:
        """Yield this participant's turn when shown state."""
        raise NotImplementedError
