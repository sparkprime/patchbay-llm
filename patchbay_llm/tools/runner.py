"""Session-owned jobs, foreground deadlines, and tool result rendering."""

import asyncio
import logging
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Awaitable, Callable, Literal, Mapping
from uuid import uuid4

from jsonschema import Draft202012Validator, validate
from jsonschema.exceptions import ValidationError

from patchbay_llm.events import Media, ToolCall, ToolResult
from patchbay_llm.tools import ToolContext, ToolDef, ToolFailed
from patchbay_llm.tools.output import Output

logger = logging.getLogger(__name__)
_MEDIA_LIMIT = 12 * 1024 * 1024


@dataclass
class Job:
    """One tool run. Its result for the model can precede its actual exit."""

    id: str
    call: ToolCall
    tool: ToolDef
    context: ToolContext
    output: Output
    started: float = field(default_factory=monotonic)
    ended: float | None = None
    detached: bool = False
    waiting: bool = False
    cancelled: bool = False
    error: str | None = None
    media: list[Media] = field(default_factory=list[Media])
    task: asyncio.Task[None] | None = None
    cursor: int = 0
    stopping: bool = False

    @property
    def status(self) -> Literal["in_progress", "cancelled", "failed", "completed"]:
        """The execution status, independent of the model's response budget."""
        if self.ended is None:
            return "in_progress"
        if self.cancelled:
            return "cancelled"
        return "failed" if self.error else "completed"

    def result(self, call_id: str, *, since: int = 0) -> ToolResult:
        """Build a bounded snapshot for the model."""
        elapsed = (self.ended if self.ended is not None else monotonic()) - self.started
        if self.ended is None:
            status = (
                f"Still running after {elapsed:.1f}s (job {self.id}). "
                f'Use job_wait(id="{self.id}", seconds=N) or job_kill(id="{self.id}").'
            )
        else:
            status = f"{self.status.capitalize()} after {elapsed:.1f}s."
        if self.context.exit_code is not None:
            status += f" Exit code: {self.context.exit_code}."
        if self.error:
            status += f" {self.error}"
        output = self.output.preview(since)
        text = "\n".join(filter(None, (output, status)))
        return ToolResult(
            call_id,
            (Media("text/plain", text.encode()), *self.media),
            bool(self.error or self.cancelled),
        )


Phase = Literal["started", "output", "background", "finished"]
JobListener = Callable[[Job, Phase, bytes], Awaitable[None]]


class Runner:
    """Execute custom tools with the same capture and lifecycle as builtins.

    Tools must cooperate with asyncio cancellation. A blocking implementation
    should use a subprocess if it needs to be independently stoppable.
    """

    def __init__(
        self,
        cwd: Path,
        *,
        listener: JobListener | None = None,
        spill: bool = False,
        spill_parent: Path | None = None,
        output_limit: int = 16 * 1024,
        soft_timeout: float = 30,
    ) -> None:
        if output_limit < 2 or soft_timeout <= 0:
            raise ValueError("Expected output_limit >= 2 and soft_timeout > 0")
        self.cwd = cwd.resolve()
        self._listener = listener
        self._spill = (
            TemporaryDirectory(  # pylint: disable=consider-using-with
                prefix="patchbay-llm-", dir=spill_parent
            )
            if spill
            else None
        )
        self._output_limit = output_limit
        self._soft_timeout = soft_timeout
        self.jobs: dict[str, Job] = {}
        self._closed = False

    @property
    def spill_dir(self) -> Path | None:
        """Absolute directory where the sandbox can read retained output."""
        return Path(self._spill.name).resolve() if self._spill is not None else None

    async def _notify(self, job: Job, phase: Phase, data: bytes = b"") -> None:
        if self._listener is not None:
            await self._listener(job, phase, data)

    async def _run(self, job: Job) -> None:
        try:
            await self._notify(job, "started")
            async with aclosing(job.tool.run(job.call.args, job.context)) as chunks:
                async for chunk in chunks:
                    if isinstance(chunk, Media) and chunk.mime != "text/plain":
                        if (
                            sum(len(m.data) for m in job.media) + len(chunk.data)
                            > _MEDIA_LIMIT
                        ):
                            raise ToolFailed(
                                "Tool media exceeded the attachment limit."
                            )
                        job.media.append(chunk)
                        continue
                    data = chunk.data if isinstance(chunk, Media) else chunk
                    data = data.encode() if isinstance(data, str) else data
                    preview = job.output.append(data)
                    await self._notify(job, "output", preview)
                    await asyncio.sleep(0)
        except asyncio.CancelledError:
            job.cancelled = True
        except ToolFailed as exc:
            job.error = str(exc)[:2000] or "Tool failed."
        except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Tool %s failed", job.call.tool)
            job.error = "Tool execution failed."
        finally:
            job.ended = monotonic()
            job.output.close()
        await self._notify(job, "finished")

    async def execute(self, call: ToolCall, tools: Mapping[str, ToolDef]) -> ToolResult:
        """Validate against the active mode and wait up to the foreground budget."""
        tool = tools.get(call.tool)
        if tool is None:
            return failure(
                call.id, f"Tool {call.tool!r} is not available in this mode."
            )
        try:
            validate(
                dict(call.args), dict(tool.tool.input_params), cls=Draft202012Validator
            )
        except ValidationError as error:
            return failure(call.id, f"Invalid tool arguments: {error.message[:1000]}")
        if self._closed:
            return failure(call.id, "The tool runner is closed.")
        job_id = uuid4().hex
        directory = self.spill_dir
        job = Job(
            job_id,
            call,
            tool,
            ToolContext(self.cwd),
            Output(
                self._output_limit,
                directory / f"{job_id}.log" if directory is not None else None,
            ),
        )
        self.jobs[job_id] = job
        task = asyncio.create_task(self._run(job))
        job.task = task
        try:
            await asyncio.wait(
                {task}, timeout=tool.foreground_timeout or self._soft_timeout
            )
            if job.ended is None:
                job.detached = True
                await self._notify(job, "background")
                job.cursor = job.output.total
            else:
                await asyncio.shield(task)
            return job.result(call.id)
        except asyncio.CancelledError:
            self.stop(job)
            await asyncio.shield(task)
            raise
        finally:
            if not job.detached:
                self.jobs.pop(job_id, None)

    def stop(self, job: Job) -> bool:
        """Request cancellation once, without interrupting cancellation cleanup."""
        if job.ended is not None or job.task is None or job.task.done() or job.stopping:
            return False
        job.stopping = True
        job.task.cancel()
        return True

    async def wait(self, job: Job, seconds: float) -> None:
        """Wait for an existing background job without cancelling it on timeout."""
        if job.task is not None and job.ended is None:
            job.waiting = True
            try:
                await self._notify(job, "background")
                await asyncio.wait({job.task}, timeout=seconds)
            finally:
                job.waiting = False
                await self._notify(job, "background")

    async def close(self) -> None:
        """Reap jobs before removing the optional spill directory."""
        self._closed = True
        jobs = list(self.jobs.values())
        for job in jobs:
            self.stop(job)
        await asyncio.gather(
            *(job.task for job in jobs if job.task is not None), return_exceptions=True
        )
        self.jobs.clear()
        if self._spill is not None:
            self._spill.cleanup()


def failure(call_id: str, message: str) -> ToolResult:
    """Build a model-visible error for a call that couldn't start."""
    return ToolResult(call_id, (Media("text/plain", message.encode()),), True)
