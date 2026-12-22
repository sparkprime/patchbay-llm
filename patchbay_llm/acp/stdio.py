"""Run the classic theatre's ACP adapter over standard input and output."""

import asyncio
import sys
from dataclasses import replace
from typing import Collection, Iterable, Mapping

from patchbay_llm.acp.server import SessionEnv, run_acp
from patchbay_llm.classic_theatre.participant_llm import LlmParticipant, Mode, Settings
from patchbay_llm.classic_theatre.theatre import ASSISTANT
from patchbay_llm.infer_engine.catalogue import Catalogue
from patchbay_llm.infer_engine.engine import InferEngine
from patchbay_llm.tools import ToolDef, toolbox
from patchbay_llm.tools.jobs import job_tools
from patchbay_llm.tools.runner import Runner

__all__ = ["run_acp_stdio"]


async def run_acp_stdio(
    *,
    engine: InferEngine,
    tools: Iterable[ToolDef],
    modes: Mapping[str, Mode],
    models: tuple[str, ...],
    settings: Settings,
    catalogue: Catalogue | None = None,
    job_control_modes: Collection[str] = (),
) -> None:
    """Serve ACP over stdio with a fresh participant and runner for each session.

    Supply regular tools only. Modes listed in ``job_control_modes`` also get
    the wait and kill tools bound to their session's runner.
    """
    definitions = tuple(tools)
    job_modes = frozenset(job_control_modes)
    if unknown_modes := job_modes - modes.keys():
        raise ValueError(
            f"Job controls reference unknown modes: {sorted(unknown_modes)}"
        )

    def make_participant(env: SessionEnv) -> LlmParticipant:
        runner = Runner(env.cwd, listener=env.tool_listener, spill=True)
        controls = job_tools(runner) if job_modes else ()
        control_names = tuple(tool.tool.name for tool in controls)
        session_modes = {
            key: (
                replace(mode, tools=mode.tools + control_names)
                if key in job_modes
                else mode
            )
            for key, mode in modes.items()
        }
        return LlmParticipant(
            engine,
            ASSISTANT,
            runner,
            toolbox((*definitions, *controls)),
            session_modes,
            models,
            settings,
            catalogue=catalogue,
        )

    async def read_line() -> str | None:
        line = await asyncio.to_thread(sys.stdin.readline)
        return line.rstrip("\n") if line else None

    async def write_line(line: str) -> None:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    await run_acp(read_line, write_line, make_participant)
