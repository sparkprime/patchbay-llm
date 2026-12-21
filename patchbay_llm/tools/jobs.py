"""Model-facing controls for jobs handed off by a session runner."""

import asyncio
import math
from typing import Any, AsyncGenerator, Mapping

from patchbay_llm.infer_engine.request import Tool
from patchbay_llm.tools import Chunk, ToolContext, ToolDef, ToolFailed
from patchbay_llm.tools.runner import Job, Runner


def job_tools(runner: Runner) -> tuple[ToolDef, ToolDef]:
    """Bind wait and kill to the jobs belonging to this session."""

    def find(args: Mapping[str, Any]) -> Job:
        job = runner.jobs.get(args["id"])
        if job is None or not job.detached:
            raise ToolFailed("Unknown background job.")
        return job

    async def wait(
        args: Mapping[str, Any], _: ToolContext
    ) -> AsyncGenerator[Chunk, None]:
        job = find(args)
        seconds = float(args["seconds"])
        if not math.isfinite(seconds) or not 0 <= seconds <= 120:
            raise ToolFailed("Wait duration must be between 0 and 120 seconds.")
        await runner.wait(job, seconds)
        result = job.result("", since=job.cursor)
        job.cursor = job.output.total
        for part in result.content:
            yield part

    async def kill(
        args: Mapping[str, Any], _: ToolContext
    ) -> AsyncGenerator[Chunk, None]:
        job = find(args)
        runner.stop(job)
        if job.task is not None:
            await asyncio.shield(job.task)
        result = job.result("", since=job.cursor)
        job.cursor = job.output.total
        for part in result.content:
            yield part

    job_id = {
        "type": "string",
        "description": "Job id returned when a tool is still running.",
    }
    wait_tool = Tool(
        "job_wait",
        "Wait for a background job and retrieve its latest output.",
        {
            "type": "object",
            "properties": {"id": job_id, "seconds": {"type": "number"}},
            "required": ["id", "seconds"],
        },
    )
    kill_tool = Tool(
        "job_kill",
        "Stop a background job and retrieve its latest output.",
        {
            "type": "object",
            "properties": {"id": job_id},
            "required": ["id"],
        },
    )
    return ToolDef(wait_tool, wait, foreground_timeout=125), ToolDef(kill_tool, kill)
