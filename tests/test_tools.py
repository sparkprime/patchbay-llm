"""Tool runtime contracts for bounded output, workspace edits and job controls."""

import asyncio
from pathlib import Path
from typing import Any, AsyncGenerator, Mapping

import pytest

from patchbay_llm.events import Media, ToolCall
from patchbay_llm.infer_engine.request import Tool
from patchbay_llm.tools import Chunk, ToolContext, ToolDef, toolbox
from patchbay_llm.tools.files import EDIT, READ
from patchbay_llm.tools.jobs import job_tools
from patchbay_llm.tools.output import Output
from patchbay_llm.tools.runner import Runner


def test_output_without_spill_is_bounded() -> None:
    """A single giant line can't defeat the byte cap; raw bytes stay intact."""
    output = Output(8, None)
    assert output.append(b"\xff" + b"a" * 10000) == b"\xffaaa"
    assert output.append(b"tail") == b""
    assert (
        output.preview_bytes()
        == b"\xffaaa\n[\xe2\x80\xa6 9997 bytes omitted; not stored]\ntail"
    )
    assert output.preview(since=10001) == "tail"


@pytest.mark.asyncio
async def test_file_tools_page_attach_and_edit(tmp_path: Path) -> None:
    """Read is paged and MIME-aware; edit matches uniquely and preserves CRLF."""
    runner = Runner(tmp_path)
    tools = toolbox((READ, EDIT))
    file = tmp_path / "some file.txt"
    file.write_bytes(b"top\r\nprint(1)  \r\nbottom\r\n")
    image = b"\x89PNG\r\n\x1a\n" + b"image data"
    (tmp_path / "unknown-extension").write_bytes(image)
    try:
        page = await runner.execute(
            ToolCall("1", "read", {"path": file.name, "offset": 2, "limit": 1}), tools
        )
        assert not page.failed
        assert b"2: print(1)" in page.content[0].data
        assert b"Next offset: 3" in page.content[0].data
        assert b"bottom" not in page.content[0].data
        media = await runner.execute(
            ToolCall("2", "read", {"path": "unknown-extension"}), tools
        )
        assert media.content[1:] == (Media("image/png", image),)

        edit = ToolCall(
            "3",
            "edit",
            {"path": file.name, "oldString": "print(1)\n", "newString": "print(2)\n"},
        )
        result = await runner.execute(edit, tools)
        assert not result.failed
        assert b"diff --git" in result.content[0].data
        assert file.read_bytes() == b"top\r\nprint(2)\r\nbottom\r\n"
        assert (await runner.execute(edit, tools)).failed
        file.write_text("a \na \na \n")
        ambiguous = ToolCall(
            "4", "edit", {"path": file.name, "oldString": "a\na\n", "newString": "b\n"}
        )
        assert (await runner.execute(ambiguous, tools)).failed
        assert file.read_text() == "a \na \na \n"
    finally:
        await runner.close()


@pytest.mark.asyncio
async def test_wait_and_kill_custom_tool(tmp_path: Path) -> None:
    """Custom tools can hand off, be observed with wait, and be cancelled."""
    gate = asyncio.Event()
    stopped = asyncio.Event()

    async def slow(
        _args: Mapping[str, Any], _ctx: ToolContext
    ) -> AsyncGenerator[Chunk, None]:
        try:
            yield "before the wait"
            await gate.wait()
            yield "after the wait"
            await asyncio.Future[None]()
        finally:
            stopped.set()

    runner = Runner(tmp_path, soft_timeout=0.02)
    tools = toolbox(
        (
            ToolDef(Tool("slow", "A custom tool", {"type": "object"}), slow),
            *job_tools(runner),
        )
    )
    try:
        result = await runner.execute(ToolCall("start", "slow", {}), tools)
        assert b"before the wait" in result.content[0].data
        job = next(iter(runner.jobs.values()))
        gate.set()
        result = await runner.execute(
            ToolCall("wait", "job_wait", {"id": job.id, "seconds": 0.02}), tools
        )
        assert b"after the wait" in result.content[0].data
        assert b"before the wait" not in result.content[0].data
        result = await runner.execute(
            ToolCall("kill", "job_kill", {"id": job.id}), tools
        )
        assert b"Cancelled" in result.content[0].data
        assert stopped.is_set()
    finally:
        await runner.close()
