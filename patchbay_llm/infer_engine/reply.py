"""Draining, for tests and simple callers.

``collect`` is one helper, clearly labelled convenience -- not a second code
path: there is no non-streaming call to make, and ``collect`` is a thin fold
over the public stream.  ``Reply`` keeps the **blocks**, in order, so that
``as_message()`` is an identity and the tool loop is
``prompt.extend(reply.as_message(), results)`` with no translation step.

``collect`` drives off :func:`patchbay_llm.infer_engine.stream.stream_live_updates`
so that the one-slot-open-at-a-time contract is enforced exactly once.  Each
completed slot is joined directly into a :class:`Part` via
:func:`patchbay_llm.freeze.join` -- no separate conversion step, since a
prompt part and a journal content block are the same value.
"""

from dataclasses import dataclass
from typing import AsyncIterator

from patchbay_llm.freeze import join
from patchbay_llm.infer_engine.delta import Delta, Finish, Stop, Usage
from patchbay_llm.infer_engine.prompt import Media, Message, Part, ToolCall
from patchbay_llm.infer_engine.stream import SlotComplete, stream_live_updates

__all__ = ["Reply", "collect"]


@dataclass(frozen=True)
class Reply:
    """A completed reply: blocks in order, plus the stop reason and usage."""

    parts: tuple[Part, ...]  # Thought | Media("text/plain") | ToolCall, by slot order
    stop: Stop
    usage: Usage

    @property
    def text(self) -> str:
        """The text parts, joined."""
        out: list[str] = []
        for part in self.parts:
            if isinstance(part, Media) and part.mime == "text/plain":
                out.append(part.data.decode("utf-8", errors="replace"))
        return "".join(out)

    @property
    def calls(self) -> tuple[ToolCall, ...]:
        """The tool-call parts, in order."""
        return tuple(p for p in self.parts if isinstance(p, ToolCall))

    def as_message(self) -> Message:
        """The reply as an llm message -- the identity that closes the loop."""
        return Message("llm", self.parts)


async def collect(stream: AsyncIterator[Delta]) -> Reply:
    """Drain a stream into a :class:`Reply`.

    A ``collect`` that returns at all returns a completed reply; every other
    ending is an exception or a consumer that chose to stop and therefore never
    called ``collect``.
    """
    parts: list[Part] = []
    stop: Stop | None = None
    usage: Usage | None = None

    async for item in stream_live_updates(stream):
        if isinstance(item, Finish):
            stop = item.stop
            usage = item.usage
            continue
        if isinstance(item, SlotComplete):
            parts.append(join(item.updates))
            continue
        # LiveUpdate -- streamed increments; collect ignores them.

    if stop is None or usage is None:
        raise RuntimeError("stream ended without a Finish")

    return Reply(tuple(parts), stop, usage)
