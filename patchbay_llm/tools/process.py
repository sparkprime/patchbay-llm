"""Non-interactive Bash, with process-group cleanup on interruption."""

import asyncio
import os
import signal
from asyncio.subprocess import Process
from typing import Any, AsyncGenerator, Mapping

from patchbay_llm.infer_engine.request import Tool
from patchbay_llm.tools import Chunk, ToolContext, ToolDef, ToolFailed


def _signal_group(process: Process, sig: signal.Signals) -> bool:
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return False
    return True


async def _terminate(process: Process, reader: asyncio.StreamReader) -> None:
    if _signal_group(process, signal.SIGTERM):
        try:
            # Give the whole group a chance to close the output pipe.
            async with asyncio.timeout(0.5):
                while await reader.read(8192):
                    pass
                await process.wait()
        except TimeoutError:
            pass
        _signal_group(process, signal.SIGKILL)
    # wait() only owns the process, not our pipe. It completes even if a
    # process outside the group kept a copy of stdout open.
    await process.wait()


async def _bash(
    args: Mapping[str, Any], ctx: ToolContext
) -> AsyncGenerator[Chunk, None]:
    read_fd, write_fd = os.pipe()
    reader = asyncio.StreamReader()
    loop = asyncio.get_running_loop()
    with (
        os.fdopen(read_fd, "rb", buffering=0) as source,
        os.fdopen(write_fd, "wb", buffering=0) as sink,
    ):
        transport, _ = await loop.connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader), source
        )
        spawn = asyncio.create_task(
            asyncio.create_subprocess_exec(
                "bash",
                "-c",
                args["command"],
                cwd=ctx.cwd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=sink,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "PAGER": "cat", "GIT_PAGER": "cat"},
            )
        )
        process: Process | None = None
        try:
            try:
                process = await asyncio.shield(spawn)
            except asyncio.CancelledError:
                # Take ownership of the child even if cancellation happens during spawn.
                result = await asyncio.gather(spawn, return_exceptions=True)
                if isinstance(result[0], Process):
                    process = result[0]
                raise
            finally:
                sink.close()
            assert process is not None
            while data := await reader.read(8192):
                yield data
            ctx.exit_code = await process.wait()
        finally:
            try:
                if process is not None and ctx.exit_code is None:
                    await _terminate(process, reader)
                    ctx.exit_code = process.returncode
            finally:
                transport.close()
    if ctx.exit_code:
        raise ToolFailed("Bash command exited unsuccessfully.")


def _title(args: Mapping[str, Any]) -> str:
    command = args.get("command")
    return f"Run {command[:180]}" if isinstance(command, str) else "Bash"


BASH = ToolDef(
    Tool(
        "bash",
        "Run a non-interactive Bash command in the session workspace.",
        {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    ),
    _bash,
    kind="execute",
    terminal=True,
    title=_title,
)
