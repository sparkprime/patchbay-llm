"""The LLM participant: one inference call per step.

``LlmParticipant`` is constructor-injected with the engine to call, the
``render`` function translating theatre state into a prompt (theatre-owned,
since it depends on the theatre's state shape), the identity it answers to
as ``name``, the model/knobs to call with, and an optional
``system_prompt``.  The participant owns the system prompt as data and hands
it to ``render``, which decides how it appears in the prompt. ``act`` performs one
inference call, yields live updates as it streams, then the finished
events. Agent participants can call ``step`` repeatedly and supply a system
prompt for the active mode. It yields no ``turn_end``: the theatre supplies
it, reading from the usage event's
``stop`` whether the reply was cut off at ``max_output``.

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
from patchbay_llm.infer_engine.request import Knobs, Request, Tool
from patchbay_llm.infer_engine.stream import SlotComplete, stream_live_updates
from patchbay_llm.live_updates import LiveUpdate

__all__ = ["Render", "LlmParticipant", "accumulate"]

Render = Callable[[Sequence[Event], str, str | None], Prompt]


async def accumulate(
    stream: AsyncIterator[Delta],
    author: str,
) -> AsyncGenerator[Event | LiveUpdate, None]:
    """Fold one model call's Delta stream into Events, broadcasting LiveUpdates."""
    async for item in stream_live_updates(stream):
        if isinstance(item, Finish):
            yield Event(
                id=new_id(),
                timestamp=time(),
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
                timestamp=time(),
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
        name: str,
        model: str,
        knobs: Knobs = Knobs(),
        system_prompt: str | None = None,
    ) -> None:
        self.name = name
        self._engine = engine
        self._render = render
        self._model = model
        self._knobs = knobs
        self._system_prompt = system_prompt

    async def act(
        self, state: Sequence[Event]
    ) -> AsyncGenerator[Event | LiveUpdate, None]:
        """Render state, call the engine, and accumulate the reply."""
        async for item in self.step(state):
            yield item

    async def step(
        self,
        state: Sequence[Event],
        *,
        model: str | None = None,
        knobs: Knobs | None = None,
        tools: tuple[Tool, ...] = (),
        system_prompt: str | None = None,
    ) -> AsyncGenerator[Event | LiveUpdate, None]:
        """Run one inference step, optionally overriding the session defaults."""
        if system_prompt is None:
            system_prompt = self._system_prompt
        prompt = self._render(state, self.name, system_prompt)
        request = Request(
            model or self._model, prompt, tools=tools, knobs=knobs or self._knobs
        )
        async for item in accumulate(self._engine.run(request), self.name):
            yield item
