"""Demo: a terminal conversation with an agent that has calculator and clock tools.

Run::

    export OPENROUTER_API_KEY=sk-or-v1-...
    ~/modular_agents/patchbay-llm/.venv/bin/python examples/classic_theatre/repl_demo.py

The REPL needs no machinery of its own, so everything is here: one theatre,
the human and the model as equal participants in it, and three terminal
integration points -- an input callback the human participant awaits
whenever text is needed, a listener every streamed item is forwarded to, and
an out-of-band `Ctrl-C` handler that preempts the model's turn or, on the
human's turn, quits.

Type `exit` or `quit` (or Ctrl-D) to end the conversation cleanly.
`Ctrl-C` while the model is talking preempts its turn and the floor comes
straight back; a second `Ctrl-C`, on your turn, quits.

Input is a plain blocking `input()` on the human's turn -- nothing else is
running then, so blocking the loop is harmless.  That is also why `Ctrl-C`
is handled with `signal.signal` rather than `loop.add_signal_handler`: the
latter only schedules a callback on the loop, which cannot run while the loop
is blocked in `input()`, so `Ctrl-C` would do nothing until Enter.  End of
input reaches the theatre as `EOFError`.
"""

import asyncio
import os
import signal
import sys
from pathlib import Path
from types import FrameType

from patchbay_llm.classic_theatre.participant_llm import LlmParticipant, Mode, Settings
from patchbay_llm.classic_theatre.theatre import (
    ASSISTANT,
    HUMAN,
    Item,
    Listener,
    Theatre,
)
from patchbay_llm.events import Event, ToolCall
from patchbay_llm.infer_engine.litellm import LitellmInferEngine
from patchbay_llm.infer_engine.request import Effort, Knobs
from patchbay_llm.live_updates import MessageUpdate, ThoughtUpdate
from patchbay_llm.participants.human import HumanParticipant
from patchbay_llm.tools import toolbox
from patchbay_llm.tools.examples import CALCULATOR, CLOCK
from patchbay_llm.tools.runner import Runner

DEFAULT_MODELS: dict[str, str] = {
    "claude": "openrouter/anthropic/claude-haiku-4.5",
}


def say(text: str) -> None:
    """Print a chunk of the conversation as it streams."""
    print(text, end="", flush=True)


def terminal_listener() -> Listener:
    """Build the listener that renders every streamed item to the terminal.

    Thinking is wrapped in `<thinking>` / `</thinking>` as it streams; a
    completed LLM message gets a trailing newline; text already printed via
    live-update deltas is not re-printed when the final Event arrives; the
    human's own events are not echoed; each completed tool call is shown by
    name; an interrupted or failed model turn is reported.
    """
    seen: set[str] = set()
    thinking_open = False

    async def listener(item: Item) -> None:
        nonlocal thinking_open
        if isinstance(item, Event):
            if item.author == HUMAN:
                return
            if item.id in seen:
                if item.kind == "thought" and thinking_open:
                    say("</thinking>")
                    thinking_open = False
                elif item.kind == "message" and item.complete:
                    if thinking_open:
                        say("</thinking>")
                        thinking_open = False
                    say("\n")
            elif item.content and isinstance(call := item.content[0], ToolCall):
                say(f"\n[tool: {call.tool}]\n")
            elif item.kind == "turn_end":
                reason = item.meta.get("reason")
                if reason == "cancelled":
                    say("\n")
                elif reason == "cap":
                    say("[truncated: reached max_output]\n")
                elif reason == "error":
                    say(f"\n[error] {item.meta.get('error', '')}\n")
            return
        if isinstance(item, (MessageUpdate, ThoughtUpdate)):
            if not item.text:
                return
            seen.add(item.id)
            if isinstance(item, ThoughtUpdate):
                if not thinking_open:
                    say("<thinking>")
                    thinking_open = True
            elif thinking_open:
                say("</thinking>")
                thinking_open = False
            say(item.text)

    return listener


async def main() -> None:
    """Wire the theatre to a terminal; run until EOF, exit, quit or Ctrl-C."""
    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY is not set.")
    engine = LitellmInferEngine(models=DEFAULT_MODELS)
    runner = Runner(Path.cwd())
    tools = toolbox((CALCULATOR, CLOCK))
    participant = LlmParticipant(
        engine,
        ASSISTANT,
        runner,
        tools,
        {
            "example": Mode(
                "Example",
                tuple(tools),
                system_prompt="You are a helpful assistant in a terminal chat. Be concise.",
            ),
        },
        tuple(DEFAULT_MODELS),
        Settings("claude", "example", Knobs(think=Effort.MEDIUM, max_output=8192)),
        catalogue=engine.catalogue,
    )

    loop = asyncio.get_running_loop()
    awaiting_input = False

    async def source() -> str:
        """The input callback: block in `input()` for one non-empty line.

        Empty lines are re-read.  `exit`, `quit` and Ctrl-C close the
        theatre and return anyway: a closing theatre drops the line.  End of
        input raises `EOFError`, which ends the run.
        """
        nonlocal awaiting_input
        awaiting_input = True
        try:
            while True:
                text = input("> ")
                if text.strip() in ("exit", "quit"):
                    theatre.close()
                    return text
                if text.strip():
                    return text
        except KeyboardInterrupt:
            print()
            theatre.close()
            return ""
        finally:
            awaiting_input = False

    # The theatre: the human and the model as equal participants.  The
    # human's input arrives through a callback awaited on the human's turn;
    # every streamed item -- live updates and events alike -- is forwarded
    # to the subscription callback.
    theatre = Theatre(
        participants={
            HUMAN: HumanParticipant(source=source, name=HUMAN),
            ASSISTANT: participant,
        },
        listener=terminal_listener(),
    )

    # Control, out of band: on the human's turn the loop is blocked in
    # `input()`, so Ctrl-C raises KeyboardInterrupt right there (the default
    # behaviour) and source() turns it into a close().  Otherwise the model is
    # talking: preempt its turn.  The loop is not blocked then, but it may be
    # asleep in select(), so hand the cancel to it thread-safely to wake it.
    def on_sigint(_signum: int, _frame: FrameType | None) -> None:
        if awaiting_input:
            raise KeyboardInterrupt
        loop.call_soon_threadsafe(theatre.cancel)

    signal.signal(signal.SIGINT, on_sigint)

    # The performance: it ends when the input does (EOFError), or when
    # close() is called (exit, quit, Ctrl-C at the prompt), and then run()
    # simply returns.
    try:
        await theatre.run()
    except EOFError:
        pass
    finally:
        await runner.close()


if __name__ == "__main__":
    asyncio.run(main())
