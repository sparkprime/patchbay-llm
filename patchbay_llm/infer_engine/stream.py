"""The Delta-stream walker -- the one place a :class:`Delta` is consumed.

Translates each :class:`Delta` into a :class:`LiveUpdate`, yields it live,
and yields :class:`SlotComplete` on ``SlotEnd`` and the terminal
:class:`Finish` on stream end.  Enforces the one-slot-open contract
documented in :mod:`patchbay_llm.infer_engine.delta`: a violation raises,
because the contract binds a third-party adapter that can violate it, not
just this codebase's own logic.

No ``Delta`` escapes this module except via translation; nothing outside
``infer_engine`` handles a ``Delta`` directly.

The caller supplies an ``id_factory`` so :class:`EventId` minting stays
journal-side.
"""

from dataclasses import dataclass, field
from typing import AsyncGenerator, AsyncIterator, Callable

from patchbay_llm.events import EventId, new_id
from patchbay_llm.infer_engine.delta import (
    CallDelta,
    Delta,
    Finish,
    SlotEnd,
    TextDelta,
    ThoughtDelta,
)
from patchbay_llm.live_updates import (
    LiveUpdate,
    MessageUpdate,
    ThoughtUpdate,
    ToolCallUpdate,
)

__all__ = ["SlotComplete", "stream_live_updates"]

IdFactory = Callable[[], EventId]


class StreamContractError(Exception):
    """The Delta stream violated the one-slot-open-at-a-time contract."""


@dataclass(frozen=True)
class SlotComplete:
    """A slot that received its ``SlotEnd`` -- ready to be joined."""

    id: EventId
    kind: str
    updates: tuple[LiveUpdate, ...]


@dataclass
class _Slot:
    id: EventId
    kind: str
    num: int
    updates: list[LiveUpdate] = field(default_factory=list[LiveUpdate])


def _slot_kind(delta: Delta) -> str:
    if isinstance(delta, TextDelta):
        return "message"
    if isinstance(delta, ThoughtDelta):
        return "thought"
    return "tool_call"


def _to_live_update(slot_id: EventId, delta: Delta) -> LiveUpdate:
    """A content ``Delta`` (never ``SlotEnd``/``Finish``) as a ``LiveUpdate``.

    ``slot_id`` is the :class:`EventId` the caller assigned for this slot,
    stamped onto every chunk so consumers can correlate a live stream with
    the eventual :class:`~patchbay_llm.events.Event`.
    """
    if isinstance(delta, TextDelta):
        return MessageUpdate(id=slot_id, text=delta.text)
    if isinstance(delta, ThoughtDelta):
        return ThoughtUpdate(id=slot_id, text=delta.text, signature=delta.signature)
    if isinstance(delta, CallDelta):
        return ToolCallUpdate(
            id=slot_id, call_id=delta.id, tool=delta.tool, args=delta.args
        )
    raise TypeError(f"cannot convert {type(delta).__name__} to a LiveUpdate")


async def stream_live_updates(
    stream: AsyncIterator[Delta],
    id_factory: IdFactory = new_id,
) -> AsyncGenerator[LiveUpdate | SlotComplete | Finish, None]:
    """Walk a Delta stream, yielding LiveUpdates, SlotComplete on SlotEnd, Finish on end."""
    slot: _Slot | None = None

    async for delta in stream:
        if isinstance(delta, Finish):
            if slot is not None:
                raise StreamContractError(f"slot {slot.num} still open at Finish")
            yield delta
            return

        if isinstance(delta, SlotEnd):
            if slot is None or slot.num != delta.slot:
                raise StreamContractError(
                    f"SlotEnd({delta.slot}) does not match the open slot "
                    f"({slot.num if slot is not None else None})"
                )
            yield SlotComplete(slot.id, slot.kind, tuple(slot.updates))
            slot = None
            continue

        if slot is None:
            slot = _Slot(id=id_factory(), kind=_slot_kind(delta), num=delta.slot)
        elif slot.num != delta.slot:
            raise StreamContractError(
                f"delta for slot {delta.slot} while slot {slot.num} is open"
            )

        update = _to_live_update(slot.id, delta)
        slot.updates.append(update)
        yield update
