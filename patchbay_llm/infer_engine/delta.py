"""The stream: deltas, stop reason, usage, and the terminal Finish.

The stream yields **increments** (not cumulative values); ``accumulate`` is the
named function between increments and the journal's cumulative partial events,
and stays participant policy.  ``slot`` is the identity of one logical block of
the reply -- one thinking block, one run of text, one tool call -- so that
``accumulate`` has a stable key to map onto one Event id.

The stream promises:

1. **at most one slot is open at a time.**  A slot opens on its first delta
   and closes on its ``SlotEnd``; no delta for a different slot number may
   arrive while one is open.  A model is one token stream: it cannot be
   mid-way through two blocks at once, and a provider that batches several
   tool calls in one turn still emits them one at a time, each getting its
   own slot;
2. every slot receives exactly one ``SlotEnd``, strictly after that slot's
   last content delta and strictly before ``Finish``, and no further delta
   for that slot follows;
3. ``Finish`` is the last item of a stream that ran to completion.

Blocks therefore never interleave.  A consumer may treat a delta naming a slot
other than the currently open one as an engine bug, not a case to
accommodate.  (A *later*, unrelated block that happens to reuse a retired
slot number is indistinguishable from that bug at the wire level -- and is
handled the same way, as a fresh block with a fresh identity, not as
evidence the old one should be reopened.)

``Usage`` and ``Stop`` are hub types (:mod:`patchbay_llm.events`); this
module defines only the stream-local shapes: increments keyed by ``slot``,
and the ``Finish`` terminal that pairs a ``Stop`` with a ``Usage``.
"""

from dataclasses import dataclass
from typing import Union

from patchbay_llm.events import Stop, Usage

__all__ = [
    "TextDelta",
    "ThoughtDelta",
    "CallDelta",
    "SlotEnd",
    "Stop",
    "Usage",
    "Finish",
    "Delta",
]


@dataclass(frozen=True)
class TextDelta:
    """An increment of generated text for block ``slot``."""

    slot: int
    text: str


@dataclass(frozen=True)
class ThoughtDelta:
    """An increment of reasoning text for block ``slot``.

    ``signature`` arrives on the last delta of the slot.
    """

    slot: int
    text: str = ""
    signature: str | None = None


@dataclass(frozen=True)
class CallDelta:
    """An increment of a tool-call's arguments for block ``slot``.

    ``id`` and ``tool`` arrive on the first delta of the slot only.  ``args`` is
    a JSON *fragment*, not valid JSON alone -- it must not be parsed mid-stream.
    """

    slot: int
    id: str | None = None
    tool: str | None = None
    args: str = ""


@dataclass(frozen=True)
class Finish:
    """The terminal item of a stream that ran to completion.

    Carries both the stop reason and the usage; combining them enforces the
    invariant structurally -- you cannot have a completed call with no counts,
    and you cannot get counts twice.
    """

    stop: Stop
    usage: Usage
    detail: str = ""


@dataclass(frozen=True)
class SlotEnd:
    """Slot slot will receive no further deltas.

    Every slot receives exactly one SlotEnd, always before Finish. Since at
    most one slot is ever open, an engine that cannot determine closure any
    earlier may legally defer the one open slot's SlotEnd to immediately
    precede Finish — that is the maximally-conservative, still-correct
    implementation of this contract.
    """

    slot: int


Delta = Union[TextDelta, ThoughtDelta, CallDelta, SlotEnd, Finish]
