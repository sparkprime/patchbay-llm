"""The journal↔inference seam, substrate-level.

This module owns both directions of the seam: :func:`to_prompt` folds journal state
into a prompt (journal → inference), and :func:`to_events_and_live_updates` folds
a delta stream into journal items (inference → journal).  They are opposites and
live together to make that relationship visible.

The Delta → :class:`LiveUpdate` translation lives in
``infer_engine.convert`` and the :class:`LiveUpdate` → :class:`ContentBlock`
join in ``patchbay_llm.reify``; the accumulation logic here orchestrates both
into :class:`Event` s.
"""

from dataclasses import dataclass, field
from time import time
from typing import AsyncGenerator, AsyncIterator, Sequence

from patchbay_llm.events import Event, EventId, new_id
from patchbay_llm.freeze import freeze_block
from patchbay_llm.infer_engine.convert import to_live_update, to_part
from patchbay_llm.infer_engine.delta import (
    Delta,
    Finish,
    SlotEnd,
    TextDelta,
    ThoughtDelta,
)
from patchbay_llm.infer_engine.prompt import Message, Prompt, Role
from patchbay_llm.live import LiveUpdate

# Only thse content kinds are supported.
_CONTENT_KINDS = ("message", "thought", "tool_call", "tool_result")


def role_for(author: str | None, llm_author: str) -> Role:
    """Collapse author to prompt role based on who 'me' is."""
    if author == llm_author:
        return "llm"
    return "user"


def to_prompt(state: Sequence[Event], llm_author: str) -> Prompt:
    """Turn journal state into a prompt.

    Everyone except `llm_author` is represented as a single user role.

    Repeated messages from the same role are concatenated.
    """
    messages: list[Message] = []
    for e in state:
        if e.kind not in _CONTENT_KINDS:
            continue
        role: Role = role_for(e.author, llm_author)
        content_as_parts = tuple(to_part(b) for b in e.content)
        if messages and messages[-1].role == role:
            # Ensure roles take turns in the prompt.
            prev = messages[-1]
            messages[-1] = Message(role, prev.parts + content_as_parts)
        else:
            messages.append(Message(role, content_as_parts))
    return Prompt(messages=tuple(messages))


@dataclass
class _Slot:
    """Internal per-slot buffer: id, kind, accumulated live updates."""

    id: EventId
    kind: str
    updates: list[LiveUpdate] = field(default_factory=list[LiveUpdate])


def _slot_kind(delta: Delta) -> str:
    if isinstance(delta, TextDelta):
        return "message"
    if isinstance(delta, ThoughtDelta):
        return "thought"
    return "tool_call"


async def to_events_and_live_updates(
    stream: AsyncIterator[Delta],
    author: str,
) -> AsyncGenerator[Event | LiveUpdate, None]:
    """The other side of render but differently shaped because of streaming.

    The challenge here is to accept a stream of deltas from a single LLM
    call and turn that into events while providing live updates as well.
    """
    slots: dict[int, _Slot] = {}
    finalized: set[EventId] = set()

    async for delta in stream:
        if isinstance(delta, Finish):
            for slot in slots.values():
                if slot.id not in finalized:
                    block = freeze_block(slot.kind, slot.updates)
                    yield Event(
                        id=slot.id,
                        ts=time(),
                        kind=slot.kind,
                        content=(block,),
                        author=author,
                        complete=True,
                    )
            usage = delta.usage
            yield Event(
                id=new_id(),
                ts=time(),
                kind="usage",
                author=author,
                meta={
                    "model": usage.model,
                    "input": usage.input,
                    "cache_read": usage.cache_read,
                    "cache_write": usage.cache_write,
                    "output": usage.output,
                    "thought": usage.thought,
                    "billed": usage.billed,
                    "estimated": usage.estimated,
                    "stop": delta.stop.name,
                    "detail": delta.detail,
                },
                complete=True,
            )
            return

        if isinstance(delta, SlotEnd):
            slot = slots.get(delta.slot)
            if slot is not None and slot.id not in finalized:
                block = freeze_block(slot.kind, slot.updates)
                yield Event(
                    id=slot.id,
                    ts=time(),
                    kind=slot.kind,
                    content=(block,),
                    author=author,
                    complete=True,
                )
                finalized.add(slot.id)
                continue

        slot = slots.get(delta.slot)
        if slot is None:
            slot = _Slot(id=new_id(), kind=_slot_kind(delta))
            slots[delta.slot] = slot

        update = to_live_update(slot.id, delta)
        slot.updates.append(update)
        yield update
