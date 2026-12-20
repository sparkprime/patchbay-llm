"""ACP demo: wraps stdio, serves ACP via run_acp.

Stdio is the only transport patchbay-llm speaks. A browser UI reaches this
same agent by running it behind acp-demux, which owns the WebSocket layer
(and everything else a socket-shaped world needs)::

    acp-demux run --port 4097 -- .venv/bin/python examples/classic_theatre/acp_demo.py
"""

import asyncio
import sys

from patchbay_llm.classic_theatre.acp_server import run_acp
from patchbay_llm.classic_theatre.conversation import ASSISTANT, render
from patchbay_llm.infer_engine.litellm import LitellmInferEngine
from patchbay_llm.infer_engine.request import Effort, Knobs
from patchbay_llm.participants.llm import LlmParticipant

DEFAULT_MODELS: dict[str, str] = {
    "claude": "openrouter/anthropic/claude-haiku-4.5",
}


async def main() -> None:
    """Wire the engine, participant and stdio transport; run the ACP loop."""
    engine = LitellmInferEngine(models=DEFAULT_MODELS)
    participant = LlmParticipant(
        engine=engine,
        render=render,
        name=ASSISTANT,
        model="claude",
        knobs=Knobs(think=Effort.MEDIUM),
        system_prompt="You are a helpful assistant. Be concise.",
    )
    loop = asyncio.get_running_loop()

    async def read_line() -> str | None:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        return line.rstrip("\n") if line else None

    async def write_line(line: str) -> None:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    await run_acp(read_line, write_line, participant)


if __name__ == "__main__":
    asyncio.run(main())
