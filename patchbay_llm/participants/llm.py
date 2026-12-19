"""The LLM participant: one inference call per step.

``LlmParticipant`` is constructor-injected with the engine to call, the
``render`` function translating theatre state into a prompt (theatre-owned,
since it depends on the theatre's state shape), the identity it answers to
as ``author``, and the model/knobs to call with. ``act`` performs one
inference call, yields live updates as it streams, then the finished
events -- ending, since there is no tool loop yet to continue, with its own
``turn_end``.

``accumulate`` is the fold this participant uses to turn one model call's
``Delta`` stream into journal ``Event``s: it mints the ``EventId`` for each
slot, joins each completed slot's increments into a ``ContentBlock``, and
shapes the usage event's theatre-defined ``meta``. It is exposed because
assigning ids and accumulating cumulative content is participant policy,
not something every participant need reimplement.
"""

from time import time
from typing import AsyncGenerator, AsyncIterator, Callable, Sequence

from patchbay_llm.events import Event, new_id
from patchbay_llm.freeze import join
from patchbay_llm.infer_engine.delta import Delta, Finish
from patchbay_llm.infer_engine.engine import InferEngine
from patchbay_llm.infer_engine.prompt import Prompt
from patchbay_llm.infer_engine.request import Knobs, Request
from patchbay_llm.infer_engine.stream import SlotComplete, stream_live_updates
from patchbay_llm.live_updates import LiveUpdate

__all__ = ["Render", "LlmParticipant", "accumulate"]

Render = Callable[[Sequence[Event], str], Prompt]


async def accumulate(
    stream: AsyncIterator[Delta],
    author: str,
) -> AsyncGenerator[Event | LiveUpdate, None]:
    """Fold one model call's Delta stream into Events, broadcasting LiveUpdates."""
    async for item in stream_live_updates(stream):
        if isinstance(item, Finish):
            yield Event(
                id=new_id(),
                ts=time(),
                kind="usage",
                author=author,
                meta={"usage": item.usage, "stop": item.stop, "detail": item.detail},
                complete=True,
            )
            return

        if isinstance(item, SlotComplete):
            block = join(item.updates)
            yield Event(
                id=item.id,
                ts=time(),
                kind=item.kind,
                content=(block,),
                author=author,
                complete=True,
            )
            continue

        # LiveUpdate -- pass through for live consumers.
        yield item  # type: ignore[misc]


class LlmParticipant:
    """One LLM in a theatre.  ``act`` is one inference call, streamed."""

    def __init__(
        self,
        engine: InferEngine,
        render: Render,
        author: str,
        model: str,
        knobs: Knobs = Knobs(),
    ) -> None:
        self.author = author
        self._engine = engine
        self._render = render
        self._model = model
        self._knobs = knobs

    async def act(
        self, state: Sequence[Event]
    ) -> AsyncGenerator[Event | LiveUpdate, None]:
        """Render state, call the engine, and accumulate the reply."""
        prompt = self._render(state, self.author)
        request = Request(model=self._model, prompt=prompt, knobs=self._knobs)
        async for item in accumulate(self._engine.run(request), self.author):
            yield item
        yield Event(
            id=new_id(),
            ts=time(),
            kind="turn_end",
            author=self.author,
            meta={"reason": "relinquished"},
            complete=True,
        )
