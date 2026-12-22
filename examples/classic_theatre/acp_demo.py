"""Configure a classic theatre and serve it over ACP stdio.

Stdio is the only transport patchbay-llm speaks. A browser UI reaches this
same agent by running it behind acp-demux, which owns the WebSocket layer
(and everything else a socket-shaped world needs)::

    acp-demux run --port 4097 -- .venv/bin/python examples/classic_theatre/acp_demo.py
"""

import asyncio

from patchbay_llm.acp.stdio import run_acp_stdio
from patchbay_llm.classic_theatre.participant_llm import Mode, Settings
from patchbay_llm.infer_engine.litellm import LitellmInferEngine
from patchbay_llm.infer_engine.request import Effort, Knobs
from patchbay_llm.tools.examples import CALCULATOR, CLOCK
from patchbay_llm.tools.files import EDIT, READ
from patchbay_llm.tools.process import BASH

DEFAULT_MODELS: dict[str, str] = {
    "claude-haiku": "openrouter/anthropic/claude-haiku-4.5",
    "claude-sonnet": "openrouter/anthropic/claude-sonnet-4.5",
}


async def main() -> None:
    """Run the ACP demo with its available models and modes."""
    engine = LitellmInferEngine(models=DEFAULT_MODELS)
    coding_tools = (BASH, READ, EDIT)
    await run_acp_stdio(
        engine=engine,
        tools=(*coding_tools, CALCULATOR, CLOCK),
        modes={
            "build": Mode(
                "Build",
                tuple(tool.tool.name for tool in coding_tools),
                system_prompt=(
                    "Implement the user's request in the workspace. "
                    "Follow the project's conventions, verify your changes with focused checks, "
                    "and summarize the outcome concisely."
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
        },
        models=tuple(DEFAULT_MODELS),
        settings=Settings("claude-haiku", "example", Knobs(think=Effort.MEDIUM)),
        catalogue=engine.catalogue,
        job_control_modes=("build",),
    )


if __name__ == "__main__":
    asyncio.run(main())
