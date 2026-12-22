"""ACP v2 tool and display-terminal snapshots for one session."""

import base64
import codecs
import signal
from dataclasses import dataclass, field
from enum import Enum
from time import monotonic
from typing import Any

from patchbay_llm.events import Media, ToolCall, ToolResult
from patchbay_llm.tools import ToolDef
from patchbay_llm.tools.runner import Job, Phase

Update = dict[str, Any]


def _encoded(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _content(media: Media, call_id: str = "") -> Update:
    if media.mime in ("text/plain", "text/markdown"):
        block = {"type": "text", "text": media.data.decode(errors="replace")}
    elif media.mime.startswith("image/"):
        block = {"type": "image", "mimeType": media.mime, "data": _encoded(media.data)}
    else:
        block = {
            "type": "resource",
            "resource": {
                "uri": f"patchbay-tool:{call_id}",
                "mimeType": media.mime,
                "blob": _encoded(media.data),
            },
        }
    return {"type": "content", "content": block}


def _text(text: str) -> Update:
    return _content(Media("text/plain", text.encode()))


def _tool(call_id: str, **fields: Any) -> Update:
    return {"sessionUpdate": "tool_call_update", "toolCallId": call_id, **fields}


class Change(Enum):
    """Whether the foreground state snapshot may need re-sending."""

    BACKGROUND = "background"
    TOOL = "tool"


@dataclass
class _View:
    call: Update
    terminal: Update | None = None
    decoder: codecs.IncrementalDecoder = field(
        default_factory=lambda: codecs.getincrementaldecoder("utf-8")(errors="replace")
    )
    last_snapshot: float = field(default_factory=monotonic)


class ToolUpdates:
    """Project tool execution for ACP clients independently of model results."""

    def __init__(self) -> None:
        self._views: dict[str, _View] = {}
        self._active: dict[str, Job] = {}

    def pending(self, call: ToolCall, definition: ToolDef | None) -> Update:
        """Introduce the tool call before execution starts."""
        title = (
            definition.title(call.args)
            if definition is not None and definition.title is not None
            else call.tool
        )
        kind = definition.kind if definition is not None else "other"
        update = _tool(
            call.id,
            title=title,
            name=call.tool,
            kind=kind,
            status="pending",
            rawInput=dict(call.args),
        )
        self._views[call.id] = _View(update.copy())
        return update

    def get(self, *, call_id: str = "", terminal_id: str = "") -> Job | None:
        """Look up a job on which the protocol advertised cancellation."""
        if terminal_id:
            return next(
                (
                    job
                    for job in self._active.values()
                    if job.tool.terminal and job.id == terminal_id
                ),
                None,
            )
        return self._active.get(call_id)

    def background(self) -> list[Update]:
        """List only independent jobs, with terminals taking precedence."""
        return [
            (
                {"type": "terminal", "terminalId": job.id}
                if job.tool.terminal
                else {"type": "tool_call", "toolCallId": job.call.id}
            )
            for job in self._active.values()
            if job.detached and not job.waiting
        ]

    def replay(self, call_id: str) -> list[Update]:
        """Read a snapshot that can precede later buffered live updates."""
        view = self._views.get(call_id)
        if view is None:
            return []
        updates = [view.call.copy()]
        if view.terminal is not None:
            updates.append(view.terminal.copy())
        return updates

    def unstarted_result(self, result: ToolResult) -> Update | None:
        """Finalize a call rejected before the runtime created a job."""
        view = self._views.get(result.call)
        if view is None or view.call["status"] != "pending":
            return None
        update = _tool(
            result.call,
            status="failed" if result.failed else "completed",
            content=[_content(media, result.call) for media in result.content],
        )
        view.call.update(update)
        return update

    def finish_pending(self, status: str) -> list[Update]:
        """Close calls left queued when inference ends or is interrupted."""
        updates: list[Update] = []
        for call_id, view in self._views.items():
            if view.call["status"] == "pending":
                update = _tool(call_id, status=status)
                view.call.update(update)
                updates.append(update)
        return updates

    def observe(
        self, job: Job, phase: Phase, chunk: bytes
    ) -> tuple[list[Update], Change]:
        """Map a runner lifecycle update to v2 patch messages."""
        call_id = job.call.id
        view = self._views[call_id]
        if phase == "started":
            self._active[call_id] = job
            patch: Update = _tool(
                call_id, status="in_progress", capabilities={"cancel": {}}
            )
            if job.tool.terminal:
                view.terminal = {
                    "sessionUpdate": "terminal_update",
                    "terminalId": job.id,
                    "command": job.call.args.get("command"),
                    "cwd": str(job.context.cwd),
                    "capabilities": {"cancel": {}},
                }
                patch["content"] = [{"type": "terminal", "terminalId": job.id}]
            view.call.update(patch)
            return (
                [patch] if view.terminal is None else [patch, view.terminal.copy()]
            ), Change.TOOL
        if phase == "output":
            return self._output(view, job, chunk), Change.TOOL
        if phase == "background":
            if call_id not in self._active:
                return [], Change.TOOL
            return self._snapshot_output(view, job), Change.BACKGROUND
        self._active.pop(call_id, None)
        updates = self._finish(view, job)
        return updates, Change.BACKGROUND if job.detached else Change.TOOL

    def _output(self, view: _View, job: Job, chunk: bytes) -> list[Update]:
        if view.terminal is not None and chunk:
            previous = view.terminal.get("output", {}).get("data", "")
            view.terminal["output"] = {
                "data": _encoded(base64.b64decode(previous) + chunk)
            }
            return [
                {
                    "sessionUpdate": "terminal_output_chunk",
                    "terminalId": job.id,
                    "data": _encoded(chunk),
                }
            ]
        if chunk:
            text = view.decoder.decode(chunk)
            if text:
                content = _text(text)
                view.call["content"] = [*view.call.get("content", []), content]
                return [
                    {
                        "sessionUpdate": "tool_call_content_chunk",
                        "toolCallId": job.call.id,
                        "content": content,
                    }
                ]
        if monotonic() - view.last_snapshot >= 1:
            return self._snapshot_output(view, job)
        return []

    def _snapshot_output(self, view: _View, job: Job) -> list[Update]:
        view.last_snapshot = monotonic()
        preview = job.output.preview()
        if view.terminal is not None:
            output = {"data": _encoded(job.output.preview_bytes())}
            view.terminal["output"] = output
            return [
                {
                    "sessionUpdate": "terminal_update",
                    "terminalId": job.id,
                    "output": output,
                }
            ]
        if preview:
            content = [_text(preview)]
            view.call["content"] = content
            return [_tool(job.call.id, content=content)]
        return []

    def _finish(self, view: _View, job: Job) -> list[Update]:
        call_id = job.call.id
        result = job.result(
            call_id, since=job.output.total if view.terminal is not None else 0
        )
        content = [_content(media, call_id) for media in result.content]
        locations: list[Update] = []
        if job.output.path is not None and job.output.total:
            locations.append({"path": str(job.output.path)})
        if diff := job.context.diff:
            path = str(diff.path)
            change: Update = {
                "type": "diff",
                "changes": [{"operation": "modify", "path": path, "fileType": "text"}],
            }
            if len(diff.patch.encode()) <= 32 * 1024:
                change["patch"] = {"format": "git_patch", "text": diff.patch}
            locations.append({"path": path})
            content.append(change)
        updates: list[Update] = []
        if view.terminal is not None:
            content = [*view.call["content"], *content]
            code = job.context.exit_code
            if code is not None and code < 0:
                try:
                    exit_status: Update = {"signal": signal.Signals(-code).name}
                except ValueError:
                    exit_status = {"signal": str(-code)}
            else:
                exit_status = {"exitCode": code}
            view.terminal.update(
                output={"data": _encoded(job.output.preview_bytes())},
                exitStatus=exit_status,
                capabilities=None,
            )
            updates.append(view.terminal.copy())
        patch = _tool(
            call_id,
            status=job.status,
            capabilities=None,
            content=content,
            locations=locations,
            rawOutput={
                "exitCode": job.context.exit_code,
                "outputBytes": job.output.total,
            },
        )
        view.call.update(patch)
        updates.append(patch)
        return updates
