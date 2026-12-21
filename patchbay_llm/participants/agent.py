"""An assistant that executes the model's tool-call batches within a turn."""

from contextlib import aclosing
from dataclasses import dataclass, replace
from time import time
from typing import AsyncGenerator, Mapping, Sequence

from patchbay_llm.events import Event, Stop, ToolCall, new_id
from patchbay_llm.infer_engine.request import Effort, Knobs
from patchbay_llm.live_updates import LiveUpdate
from patchbay_llm.participants.llm import LlmParticipant
from patchbay_llm.tools import ToolDef
from patchbay_llm.tools.runner import Runner


@dataclass(frozen=True)
class Mode:
    """A system prompt and a named subset of the shared tool corpus."""

    name: str
    tools: tuple[str, ...]
    system_prompt: str = ""


@dataclass(frozen=True)
class Settings:
    """Initial session choices. Later choices are folded from the journal."""

    model: str
    mode: str
    knobs: Knobs = Knobs()


class AgentParticipant:
    """One session's model and tools. A turn uses one settings snapshot."""

    def __init__(
        self,
        llm: LlmParticipant,
        runner: Runner,
        tools: Mapping[str, ToolDef],
        modes: Mapping[str, Mode],
        models: tuple[str, ...],
        defaults: Settings,
    ) -> None:
        if defaults.model not in models or defaults.mode not in modes:
            raise ValueError("Session defaults must be offered as choices.")
        for mode in modes.values():
            if missing := set(mode.tools) - tools.keys():
                raise ValueError(
                    f"Mode {mode.name!r} references unknown tools: {missing}"
                )
        self.name = llm.name
        self.runner = runner
        self.tools = tools
        self.modes = modes
        self.models = models
        self.defaults = defaults
        self._llm = llm

    def choices(self) -> dict[str, Mapping[str, str]]:
        """Return the available choice IDs and display labels for each setting."""
        return {
            "mode": {key: mode.name for key, mode in self.modes.items()},
            "model": {model: model for model in self.models},
            "thought_level": {
                level.name.lower(): level.name.title() for level in Effort
            },
        }

    def settings(self, state: Sequence[Event]) -> Settings:
        """Fold config_change events into the session's current settings."""
        values = {
            "model": self.defaults.model,
            "mode": self.defaults.mode,
            "thought_level": self.defaults.knobs.think.name.lower(),
        }
        choices = self.choices()
        for event in state:
            if event.kind == "config_change":
                key, value = event.meta.get("key"), event.meta.get("value")
                if (
                    isinstance(key, str)
                    and isinstance(value, str)
                    and value in choices.get(key, {})
                ):
                    values[key] = value
        return Settings(
            values["model"],
            values["mode"],
            replace(
                self.defaults.knobs,
                think=Effort[values["thought_level"].upper()],
            ),
        )

    async def act(
        self, state: Sequence[Event]
    ) -> AsyncGenerator[Event | LiveUpdate, None]:
        """Run model steps and complete tool batches until the model gives up the floor."""
        settings = self.settings(state)
        mode = self.modes[settings.mode]
        available = {name: self.tools[name] for name in mode.tools}
        specs = tuple(tool.tool for tool in available.values())
        history = list(state)
        seen = {
            block.id
            for event in history
            for block in event.content
            if isinstance(block, ToolCall)
        }
        while True:
            calls: list[ToolCall] = []
            stop: object = None
            async with aclosing(
                self._llm.step(
                    history,
                    model=settings.model,
                    knobs=settings.knobs,
                    tools=specs,
                    system_prompt=mode.system_prompt,
                )
            ) as stream:
                async for item in stream:
                    if isinstance(item, Event):
                        if item.kind == "usage":
                            stop = item.meta.get("stop")
                        elif item.content and isinstance(
                            block := item.content[0], ToolCall
                        ):
                            if not block.id or block.id in seen:
                                block = replace(
                                    block, id=f"call_{str(new_id()).replace('-', '')}"
                                )
                                item = replace(item, content=(block,))
                            seen.add(block.id)
                            calls.append(block)
                        history.append(item)
                    yield item
            if not calls or stop is not Stop.TOOLS:
                return
            for call in calls:
                result = await self.runner.execute(call, available)
                event = Event(new_id(), time(), "tool_result", self.name, (result,))
                history.append(event)
                yield event
