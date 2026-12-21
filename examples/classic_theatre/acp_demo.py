"""ACP demo: wraps stdio, serves ACP via run_acp.

Stdio is the only transport patchbay-llm speaks. A browser UI reaches this
same agent by running it behind acp-demux, which owns the WebSocket layer
(and everything else a socket-shaped world needs)::

    acp-demux run --port 4097 -- .venv/bin/python examples/classic_theatre/acp_demo.py
"""

import asyncio
import sys

from patchbay_llm.classic_theatre.acp_server import SessionEnv, run_acp
from patchbay_llm.classic_theatre.conversation import ASSISTANT, render
from patchbay_llm.infer_engine.litellm import LitellmInferEngine
from patchbay_llm.infer_engine.request import Effort, Knobs
from patchbay_llm.participants.agent import AgentParticipant, Mode, Settings
from patchbay_llm.participants.llm import LlmParticipant
from patchbay_llm.tools import toolbox
from patchbay_llm.tools.examples import CALCULATOR, CLOCK
from patchbay_llm.tools.files import EDIT, READ
from patchbay_llm.tools.jobs import job_tools
from patchbay_llm.tools.process import BASH
from patchbay_llm.tools.runner import Runner

DEFAULT_MODELS: dict[str, str] = {
    "claude-haiku": "openrouter/anthropic/claude-haiku-4.5",
    "claude-sonnet": "openrouter/anthropic/claude-sonnet-4.5",
}


async def main() -> None:
    """Wire the engine, participant and stdio transport; run the ACP loop."""
    engine = LitellmInferEngine(models=DEFAULT_MODELS)
    loop = asyncio.get_running_loop()

    def make_agent(env: SessionEnv) -> AgentParticipant:
        runner = Runner(env.cwd, listener=env.tool_listener, spill=True)
        llm = LlmParticipant(engine, render, ASSISTANT, "claude-haiku")
        coding_tools = (BASH, READ, EDIT, *job_tools(runner))
        tools = toolbox((*coding_tools, CALCULATOR, CLOCK))
        modes = {
            "build": Mode(
                "Build",
                tuple(tool.tool.name for tool in coding_tools),
                system_prompt=(
                    "Implement the user's request in the workspace. Follow the project's conventions, "
                    "verify your changes with focused checks, and summarize the outcome concisely."
                ),
            ),
            "plan": Mode(
                "Plan",
                (READ.tool.name,),
                system_prompt=(
                    "Inspect the workspace as needed and propose a concise implementation plan. "
                    "Call out important tradeoffs and unresolved decisions. Do not modify files."
                ),
            ),
            "example": Mode(
                "Example",
                (CALCULATOR.tool.name, CLOCK.tool.name),
                system_prompt=(
                    "Give concise answers. Use the calculator for arithmetic "
                    "and the clock for the current date or time."
                ),
            ),
        }
        return AgentParticipant(
            llm,
            runner,
            tools,
            modes,
            tuple(DEFAULT_MODELS),
            Settings("claude-haiku", "example", Knobs(think=Effort.MEDIUM)),
        )

    async def read_line() -> str | None:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        return line.rstrip("\n") if line else None

    async def write_line(line: str) -> None:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    await run_acp(read_line, write_line, make_agent)


if __name__ == "__main__":
    asyncio.run(main())
