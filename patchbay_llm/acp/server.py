"""The ACP server: classic theatres, one per session, over newline-delimited JSON-RPC.

An `AcpServer` is not a theatre but the manager of a set of them.  It speaks
JSON-RPC over one transport, creates a theatre for each `session/new`, and
routes every later request to its session by id (`session/list` and
`session/resume` work over the sessions this server holds; they live in
memory, so a session does not outlive its server); the theatres themselves are
the arbiter of :mod:`patchbay_llm.classic_theatre.theatre`, unchanged.  What
the wire protocol adds is framing and two out-of-band controls.
In ACP v2, `session/prompt` holds messages until the human has the floor and
acknowledges them at insertion. Legacy callers use a single input cell.
`session/cancel` preempts the model's turn wherever it is; `session/close`
closes the theatre outright; `session/set_title` retitles a session without
touching its turn.

Each session runs one long-lived theatre task, which is what lets the
reader answer control messages at any time rather than only inside a turn.

This module takes an abstract `ReadLine`/`WriteLine` pair rather than
binding to `asyncio.StreamReader` or OS stdio.  The caller (typically an
example script) wraps stdio in those callables.  All state lives in the
`AcpServer` instance, so servers are independent of one another.

Tool execution and session settings are supplied through the agent factory.
"""

import asyncio
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import time
from typing import Any, Awaitable, Callable, cast

from patchbay_llm.acp.tool_updates import Change, ToolUpdates
from patchbay_llm.classic_theatre.participant_llm import LlmParticipant
from patchbay_llm.classic_theatre.theatre import (
    ASSISTANT,
    HUMAN,
    Conversation,
    Item,
    Theatre,
)
from patchbay_llm.events import Event, Media, Thought, ToolCall, ToolResult
from patchbay_llm.live_updates import LiveUpdate, MessageUpdate, ThoughtUpdate
from patchbay_llm.participants import Participant
from patchbay_llm.participants.human import HumanParticipant
from patchbay_llm.tools.runner import Job, JobListener, Phase

__all__ = [
    "AcpServer",
    "run_acp",
    "Rendezvous",
    "ReadLine",
    "WriteLine",
    "SessionEnv",
    "AgentFactory",
]

ReadLine = Callable[[], Awaitable[str | None]]
WriteLine = Callable[[str], Awaitable[None]]

SessionId = str


@dataclass(frozen=True)
class SessionEnv:
    """Resources provided to an agent factory for one session."""

    session_id: SessionId
    cwd: Path
    tool_listener: JobListener


AgentFactory = Callable[[SessionEnv], Participant]

_STOP_REASONS = {"cancelled": "cancelled", "cap": "max_tokens"}
"""Journal turn_end reasons that map to a distinct ACP stopReason.

Anything else -- `relinquished`, `error` -- is reported as `end_turn`:
ACP has no vocabulary for a failed turn yet.
"""


def _notify(session_id: SessionId, update: dict[str, Any]) -> str:
    """Build an ACP notification line."""
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": session_id, "update": update},
        }
    )


def _extract_prompt_text(blocks: list[dict[str, Any]]) -> str:
    """Extract text from ACP prompt blocks, ignoring non-text content."""
    parts: list[str] = []
    for b in blocks:
        bt = b.get("type")
        if bt == "text":
            parts.append(b.get("text", ""))
        elif bt == "resource_link":
            name = b.get("name", "")
            uri = b.get("uri", "")
            parts.append(f"[resource: {name} ({uri})]")
        else:
            parts.append(f"[unsupported content: {bt}]")
    return "".join(parts)


def _live_update_to_acp(item: LiveUpdate) -> dict[str, Any] | None:
    """Convert a LiveUpdate to an ACP update dict."""
    match item:
        case MessageUpdate(id=mid, text=t) if t:
            return {
                "sessionUpdate": "agent_message_chunk",
                "messageId": mid,
                "content": {"type": "text", "text": t},
            }
        case ThoughtUpdate(id=mid, text=t) if t:
            return {
                "sessionUpdate": "agent_thought_chunk",
                "messageId": mid,
                "content": {"type": "text", "text": t},
            }
        case _:
            return None


def _content_block(b: Media) -> dict[str, Any]:
    """Convert a Media block to an ACP ContentBlock."""
    return {"type": "text", "text": b.data.decode("utf-8")}


def _content_blocks(item: Event) -> list[dict[str, Any]]:
    """Convert an Event's Media content to ACP ContentBlocks."""
    return [_content_block(b) for b in item.content if isinstance(b, Media)]


def _event_to_acp(item: Event) -> dict[str, Any] | None:
    """Convert an Event to an ACP update dict."""
    if item.author != ASSISTANT:
        return None
    if item.kind == "message":
        return {
            "sessionUpdate": "agent_message",
            "messageId": item.id,
            "content": _content_blocks(item),
        }
    if item.kind == "thought":
        return {
            "sessionUpdate": "agent_thought",
            "messageId": item.id,
            "content": [
                {"type": "text", "text": b.text}
                for b in item.content
                if isinstance(b, Thought)
            ],
        }
    return None


def _replay_to_acp(item: Event) -> dict[str, Any] | None:
    """Convert a journalled Event to the update that replays it.

    Unlike the live conversion this includes the human's own messages: they
    are never echoed live, but a client rebuilding the transcript needs them.
    """
    if item.author == HUMAN and item.kind == "message":
        return {
            "sessionUpdate": "user_message",
            "messageId": item.id,
            "content": _content_blocks(item),
        }
    return _event_to_acp(item)


def _state_update_running() -> dict[str, Any]:
    """The running-state notification: the model's turn has begun."""
    return {"sessionUpdate": "state_update", "state": "running"}


def _state_update_idle(stop_reason: str | None = None) -> dict[str, Any]:
    """The idle-state notification: the theatre awaits the human again.

    `stop_reason` is left out when no turn has ended yet (a fresh session).
    """
    update: dict[str, Any] = {"sessionUpdate": "state_update", "state": "idle"}
    if stop_reason is not None:
        update["stopReason"] = stop_reason
    return update


def _same_dir(a: str, b: str) -> bool:
    """Whether two working-directory paths name the same directory."""
    return os.path.normpath(a) == os.path.normpath(b)


def _normalize_title(title: str) -> str:
    """Trim a session title and collapse its whitespace to single spaces."""
    return " ".join(title.split())


class Rendezvous:
    """The human's input cell: one slot, armed only while the theatre waits.

    `offer` (the frontend's side) succeeds only while a `get` (the
    participant's side) is parked waiting for the human's line; otherwise
    the offer is refused -- there is no queue and no type-ahead.  The cell
    is born armed, so a prompt offered before the theatre's run task has
    taken its first step is still delivered to it.  `on_armed` fires
    synchronously at every re-arming: the moment a pending prompt may be
    answered.
    """

    def __init__(self, on_armed: Callable[[], None] | None = None) -> None:
        self._on_armed = on_armed
        self._future: asyncio.Future[str] | None = (
            asyncio.get_running_loop().create_future()
        )

    @property
    def armed(self) -> bool:
        """True while the theatre is parked waiting for the human's line."""
        return self._future is not None and not self._future.done()

    def offer(self, text: str) -> bool:
        """Deliver `text` to a waiting `get`; `False` if nobody waits."""
        future = self._future
        if future is None or future.done():
            return False
        future.set_result(text)
        return True

    async def get(self) -> str:
        """Park until an offer arrives; the cell stays armed while parked."""
        future = self._future
        if future is None:
            future = asyncio.get_running_loop().create_future()
            self._future = future
            if self._on_armed is not None:
                self._on_armed()
        try:
            return await future
        finally:
            self._future = None


@dataclass(frozen=True)
class _Prompt:
    text: str
    accepted: asyncio.Future[str | None]


class _Session:
    """One theatre with a prompt queue and a projection of its tool jobs."""

    def __init__(
        self,
        session_id: SessionId,
        participant: Participant | AgentFactory,
        write_line: WriteLine,
        cwd: str,
        v2: bool,
    ) -> None:
        self._session_id = session_id
        self._write_line = write_line
        self._held: list[dict[str, Any]] | None = None
        self._replaying = asyncio.Lock()
        self._tool_lock = asyncio.Lock()
        self._shutdown: asyncio.Task[None] | None = None
        self._tool_updates = ToolUpdates()
        self.v2 = v2
        self.foreground = False
        self.closing = False
        self._prompts: asyncio.Queue[_Prompt | None] = asyncio.Queue()
        self._inserting: _Prompt | None = None
        self.cwd = cwd
        self.created_at = time()
        self.title: str | None = None
        self.ready: asyncio.Future[None] | None = None
        self.stop: str | None = None
        self._turn_error: str | None = None
        self.agent: LlmParticipant | None = None
        if not isinstance(participant, Participant):
            participant = participant(
                SessionEnv(session_id, Path(cwd).resolve(), self._listen_job)
            )
        if isinstance(participant, LlmParticipant):
            self.agent = participant
        self.rendezvous = Rendezvous(on_armed=self._on_armed)
        self.theatre = Theatre(
            participants={
                HUMAN: HumanParticipant(source=self._human_source, name=HUMAN),
                ASSISTANT: participant,
            },
            listener=self._listen,
        )
        self.run_task = asyncio.create_task(self.theatre.run())
        self.run_task.add_done_callback(self._finished)

    @property
    def state(self) -> Conversation:
        """The session's journal, for inspection by tests and tooling."""
        return self.theatre.state

    @property
    def updated_at(self) -> float:
        """When the session last did anything: its newest event, else its creation."""
        if self.state:
            return max(self.created_at, self.state[-1].timestamp)
        return self.created_at

    def info(self) -> dict[str, Any]:
        """The session's `SessionInfo`, as `session/list` reports it."""
        updated = datetime.fromtimestamp(self.updated_at, timezone.utc)
        info: dict[str, Any] = {
            "sessionId": self._session_id,
            "cwd": self.cwd,
            "updatedAt": updated.isoformat(),
        }
        if self.title is not None:
            info["title"] = self.title
        return info

    async def resume(self, replay: bool) -> None:
        """Bring a client up to date: optional history replay, then current state.

        With `replay`, the journal so far goes out as history, then
        `replay_complete`.  The theatre keeps running meanwhile; whatever it
        says during the replay is held and sent after the marker, so
        everything between request and marker is history.  Either way the
        current foreground state follows, last.
        """
        async with self._replaying:
            if replay:
                history: list[dict[str, Any]] = []
                for event in self.state:
                    if event.kind == "tool_call":
                        for block in event.content:
                            if isinstance(block, ToolCall):
                                history.extend(self._tool_updates.replay(block.id))
                    elif (update := _replay_to_acp(event)) is not None:
                        history.append(update)
                self._held = []
                try:
                    for update in history:
                        await self._write(update)
                    await self._write({"sessionUpdate": "replay_complete"})
                    while self._held:  # no await between this check and the reset
                        await self._write(self._held.pop(0))
                finally:
                    self._held = None
            await self._send_state()

    async def _human_source(self) -> str:
        """Give the theatre one prompt, after reporting the last turn's end."""
        if not self.v2:
            return await self.rendezvous.get()
        if self.foreground:
            await self._idle()
        self._inserting = await self._prompts.get()
        return self._inserting.text if self._inserting is not None else ""

    async def submit(self, text: str) -> str | None:
        """Hold a prompt until it appears in the journal or is cancelled."""
        if self.closing or self.run_task.done():
            return None
        accepted: asyncio.Future[str | None] = (
            asyncio.get_running_loop().create_future()
        )
        self._prompts.put_nowait(_Prompt(text, accepted))
        return await accepted

    def cancel(self) -> None:
        """Drop held prompts and preempt foreground work, leaving background jobs alone."""
        self._discard_prompts()
        self.theatre.cancel(include_next=self.v2)

    def _discard_prompts(self) -> None:
        while not self._prompts.empty():
            prompt = self._prompts.get_nowait()
            if prompt is not None and not prompt.accepted.done():
                prompt.accepted.set_result(None)

    async def _idle(self) -> None:
        self.foreground = False
        await self._send_state()

    async def _send_state(self) -> None:
        async with self._tool_lock:
            await self._write_state()

    async def _write_state(self) -> None:
        update = (
            _state_update_running()
            if self.foreground
            else _state_update_idle(self.stop)
        )
        if self.agent is not None:
            update["background"] = self._tool_updates.background()
        if not self.foreground and self.stop == "error":
            update["error"] = {
                "code": -32603,
                "message": self._turn_error or "The turn failed.",
            }
        await self.update(update)

    def config_options(self) -> list[dict[str, Any]]:
        """Build ACP's current configuration from the session journal."""
        if self.agent is None:
            return []
        settings = self.agent.settings(self.state)
        current = {
            "mode": settings.mode,
            "model": settings.model,
            "thought_level": settings.knobs.think.name.lower(),
        }
        names = {"mode": "Mode", "model": "Model", "thought_level": "Thinking effort"}
        return [
            {
                "configId": key,
                "name": names[key],
                "category": key,
                "type": "select",
                "currentValue": current[key],
                "options": [
                    {"value": value, "name": label} for value, label in choices.items()
                ],
            }
            for key, choices in self.agent.choices().items()
        ]

    def stop_job(self, *, call_id: str = "", terminal_id: str = "") -> bool:
        """Accept a tool-specific cancellation without cancelling the turn."""
        job = self._tool_updates.get(call_id=call_id, terminal_id=terminal_id)
        return (
            job is not None and self.agent is not None and self.agent.runner.stop(job)
        )

    def _on_armed(self) -> None:
        """The theatre is ready for input again: answer the pending prompt."""
        if self.ready is not None and not self.ready.done():
            self.ready.set_result(None)

    def close(self) -> None:
        """End the session's performance.

        The theatre does not interrupt a human turn, so if it is parked on
        the input cell, release it: the empty line is dropped, not journalled.
        """
        if self.closing:
            return
        self.closing = True
        self._discard_prompts()
        self.theatre.close()
        if self.v2:
            self._prompts.put_nowait(None)
        else:
            self.rendezvous.offer("")
        self._shutdown = asyncio.create_task(self._cleanup())

    async def shutdown(self) -> None:
        """Close the theatre and reap tools before returning to the client."""
        self.close()
        assert self._shutdown is not None
        await asyncio.shield(self._shutdown)

    async def _cleanup(self) -> None:
        try:
            await asyncio.gather(self.run_task, return_exceptions=True)
        finally:
            if self.agent is not None:
                await self.agent.runner.close()
            if self.v2 and self.foreground:
                self.stop = "cancelled"
                await self._idle()
            # A replay that started before close must finish before the close response.
            async with self._replaying:
                pass

    def _finished(self, task: asyncio.Task[None]) -> None:
        """The run ended (close, or teardown): release any pending prompt."""
        if not task.cancelled():
            task.exception()  # retrieve it, so it is not "never retrieved"
        if self.ready is not None and not self.ready.done():
            self.ready.set_result(None)
        self._discard_prompts()
        if self._inserting is not None and not self._inserting.accepted.done():
            self._inserting.accepted.set_result(None)

    async def _listen_job(self, job: Job, phase: Phase, data: bytes) -> None:
        async with self._tool_lock:
            updates, change = self._tool_updates.observe(job, phase, data)
            for update in updates:
                await self.update(update)
            if change is Change.BACKGROUND:
                await self._write_state()

    async def _listen(self, item: Item) -> None:
        """The theatre's listener: journal items as ACP session updates."""
        if isinstance(item, Event):
            if self.v2 and item.author == HUMAN and item.kind == "message":
                self.foreground = True
                prompt, self._inserting = self._inserting, None
                if prompt is not None and not prompt.accepted.done():
                    prompt.accepted.set_result(item.id)
                user_update = _replay_to_acp(item)
                assert user_update is not None
                await self.update(user_update)
                return
            if item.kind == "turn_end":
                if item.author == HUMAN:
                    self.foreground = True
                    await self._send_state()
                else:
                    reason = item.meta.get("reason", "")
                    self.stop = _STOP_REASONS.get(reason, "end_turn")
                    if self.v2 and reason == "error":
                        self.stop = "error"
                        self._turn_error = str(item.meta.get("error", ""))[:1000]
                    status = "cancelled" if self.stop == "cancelled" else "failed"
                    for patch in self._tool_updates.finish_pending(status):
                        await self.update(patch)
                    if not self.v2:
                        self.foreground = False
                return
            if item.author != ASSISTANT:
                return
            update = _event_to_acp(item)
            for block in item.content:
                if isinstance(block, ToolCall):
                    definition = (
                        self.agent.tools.get(block.tool)
                        if self.agent is not None
                        else None
                    )
                    await self.update(self._tool_updates.pending(block, definition))
                elif isinstance(block, ToolResult):
                    if (
                        final := self._tool_updates.unstarted_result(block)
                    ) is not None:
                        await self.update(final)
        else:
            update = _live_update_to_acp(item)
        if update is not None:
            await self.update(update)

    async def update(self, update: dict[str, Any]) -> None:
        """Send one live session/update notification, or hold it during a replay."""
        if self._held is not None:
            self._held.append(update)
            return
        await self._write(update)

    async def _write(self, update: dict[str, Any]) -> None:
        """Write one session/update notification."""
        await self._write_line(_notify(self._session_id, update))


def _result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    """Build a JSON-RPC success response."""
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    """Build a JSON-RPC error response."""
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": code, "message": message},
    }


class AcpServer:
    """Hosts one theatre per ACP session over a single transport.

    `handle` answers one JSON-RPC request; `serve` is the read loop that
    feeds it.  `sessions` is the live registry, public for inspection by
    tests and tooling: a session closed by the client leaves it, one closed
    by `close()` stays so its journal can still be read.
    """

    def __init__(
        self, participant: Participant | AgentFactory, write_line: WriteLine
    ) -> None:
        self.sessions: dict[SessionId, _Session] = {}
        self._participant = participant
        self._transport = write_line
        self._write_lock = asyncio.Lock()
        self._v2 = not isinstance(participant, Participant)

    async def _write_line(self, line: str) -> None:
        async with self._write_lock:
            await self._transport(line)

    async def serve(self, read_line: ReadLine) -> None:
        """Read requests until the client disconnects, then close every session.

        `read_line` returns one line of input (or None at EOF).  Each
        session's theatre keeps running while requests are answered.
        """
        tasks: set["asyncio.Task[None]"] = set()

        try:
            while True:
                line = await read_line()
                if line is None:
                    break
                task = asyncio.create_task(self._handle_line(line))
                tasks.add(task)
                task.add_done_callback(tasks.discard)

            if self._v2:
                # Start dispatched requests but don't wait for running turns on EOF.
                await asyncio.sleep(0)
                self.close()
            await asyncio.gather(*tasks)
        finally:
            await asyncio.gather(
                *(session.shutdown() for session in self.sessions.values()),
                return_exceptions=True,
            )

    def close(self) -> None:
        """Bring every session's performance down, so nothing is left parked.

        A session whose run already ended -- closed, or torn down with its
        loop -- takes this as a no-op.
        """
        for session in list(self.sessions.values()):
            session.close()

    async def handle(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Handle a JSON-RPC request. Returns a response dict or None."""
        params = request.get("params", {})
        req_id = request.get("id")

        match request.get("method"):
            case "initialize":
                return self._initialize(req_id, params)
            case "session/new":
                return self._session_new(req_id, params)
            case "session/prompt":
                return await self._session_prompt(req_id, params)
            case "session/cancel":
                session = self.sessions.get(params.get("sessionId", ""))
                if session is not None and not session.closing:
                    session.cancel()
                return None
            case "session/list":
                return self._session_list(req_id, params)
            case "session/resume":
                return await self._session_resume(req_id, params)
            case "session/close":
                return await self._session_close(req_id, params)
            case "session/set_config_option":
                return await self._set_config_option(req_id, params)
            case "session/set_title":
                return await self._set_title(req_id, params)
            case "tool_call/cancel" | "terminal/cancel" as method:
                return self._cancel_job(req_id, params, method)
            case _:
                return _error(req_id, -32601, "Method not found")

    async def _handle_line(self, line: str) -> None:
        """Parse one line, handle it, and write the response if there is one."""
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            return  # Ignore malformed JSON

        response = await self.handle(request)
        if response is not None and response.get("id") is not None:
            await self._write_line(json.dumps(response))

    def _initialize(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        self._v2 = self._v2 or params.get("protocolVersion") == 2
        return _result(
            req_id,
            {
                "protocolVersion": 2 if self._v2 else "2",
                "info": {"name": "patchbay-llm", "version": "0.1.0"},
                "capabilities": {"session": {"title": {}}},
            },
        )

    def _session_new(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        cwd = params.get("cwd")
        if not isinstance(cwd, str) or not cwd:
            return _error(req_id, -32602, "cwd is required")
        if self._v2 and not os.path.isabs(cwd):
            return _error(req_id, -32602, "cwd must be absolute")
        session_id = str(uuid.uuid4())
        session = _Session(
            session_id, self._participant, self._write_line, cwd, self._v2
        )
        self.sessions[session_id] = session
        return _result(
            req_id, {"sessionId": session_id, "configOptions": session.config_options()}
        )

    async def _session_prompt(
        self, req_id: Any, params: dict[str, Any]
    ) -> dict[str, Any]:
        session_id = params.get("sessionId", "")
        session = self.sessions.get(session_id)
        if session is None or session.closing:
            return self._missing_session(req_id, params)
        if session.v2:
            return await self._insert_prompt(session, req_id, params)
        if session.ready is not None:
            return _error(req_id, -32002, "Session is busy")
        text = _extract_prompt_text(params.get("prompt", []))
        session.ready = asyncio.get_running_loop().create_future()
        if not session.rendezvous.offer(text):
            session.ready = None
            return _error(req_id, -32002, "Session is not waiting for input")
        await session.ready
        session.ready = None
        await session.update(_state_update_idle(session.stop or "end_turn"))
        return _result(req_id, {})

    @property
    def _unknown_session(self) -> int:
        return -32002 if self._v2 else -32001

    def _missing_session(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        response = _error(req_id, self._unknown_session, "Unknown session")
        if self._v2:
            response["error"]["data"] = {"sessionId": params.get("sessionId", "")}
        return response

    async def _insert_prompt(
        self, session: _Session, req_id: Any, params: dict[str, Any]
    ) -> dict[str, Any]:
        raw: object = params.get("prompt")
        if not isinstance(raw, list):
            return _error(req_id, -32602, "Expected text or resource links in prompt")
        blocks: list[dict[str, Any]] = []
        for item in cast(list[object], raw):
            if not isinstance(item, dict):
                return _error(req_id, -32602, "Expected an ACP content block")
            block = cast(dict[str, Any], item)
            match block.get("type"):
                case "text" if isinstance(block.get("text"), str):
                    blocks.append(block)
                case "resource_link" if isinstance(
                    block.get("uri"), str
                ) and isinstance(block.get("name"), str):
                    blocks.append(block)
                case _:
                    return _error(
                        req_id, -32602, "Expected text or resource links in prompt"
                    )
        message_id = await session.submit(_extract_prompt_text(blocks))
        if message_id is None:
            return _error(req_id, -32800, "Prompt cancelled before insertion")
        return _result(req_id, {"messageId": message_id})

    def _session_list(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        """List the live sessions, newest activity first, in a single page."""
        if params.get("cursor") is not None:
            return _error(req_id, -32602, "Unknown cursor")
        cwd = params.get("cwd")
        sessions = [
            s for s in self.sessions.values() if cwd is None or _same_dir(s.cwd, cwd)
        ]
        sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return _result(
            req_id, {"sessions": [s.info() for s in sessions], "nextCursor": None}
        )

    async def _session_resume(
        self, req_id: Any, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Re-attach to a live session, optionally replaying its history."""
        session = self.sessions.get(params.get("sessionId", ""))
        if session is None or session.closing:
            return self._missing_session(req_id, params)
        cwd = params.get("cwd")
        if not isinstance(cwd, str) or not cwd:
            return _error(req_id, -32602, "cwd is required")
        if not _same_dir(session.cwd, cwd):
            return _error(req_id, -32602, "cwd does not match the session's")
        replay_from = params.get("replayFrom")
        if replay_from is not None and not (
            isinstance(replay_from, dict)
            and cast(dict[str, Any], replay_from).get("type") == "start"
        ):
            return _error(req_id, -32602, "Unsupported replayFrom")
        await session.resume(replay=replay_from is not None)
        return _result(req_id, {"configOptions": session.config_options()})

    async def _session_close(
        self, req_id: Any, params: dict[str, Any]
    ) -> dict[str, Any]:
        session_id = params.get("sessionId", "")
        session = self.sessions.get(session_id)
        if session is None:
            return (
                _result(req_id, {})
                if self._v2
                else _error(req_id, -32001, "Unknown session")
            )
        await session.shutdown()
        self.sessions.pop(session_id, None)
        return _result(req_id, {})

    async def _set_config_option(
        self, req_id: Any, params: dict[str, Any]
    ) -> dict[str, Any]:
        session = self.sessions.get(params.get("sessionId", ""))
        if session is None or session.closing:
            return self._missing_session(req_id, params)
        key, value = params.get("configId"), params.get("value")
        if (
            session.agent is None
            or params.get("type") != "id"
            or not isinstance(key, str)
            or not isinstance(value, str)
            or value not in session.agent.choices().get(key, {})
        ):
            return _error(req_id, -32602, "Unknown configuration option or value")
        session.theatre.change_config(key, value)
        options = session.config_options()
        await session.update(
            {"sessionUpdate": "config_option_update", "configOptions": options}
        )
        return _result(req_id, {"configOptions": session.config_options()})

    async def _set_title(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        """Retitle a session: normalize the title, persist it, confirm it.

        Retitling is out-of-band -- it never touches the theatre, so it is
        safe mid-turn.  Other clients hear the new title through the
        `session_info_update` notification, and `session/list` reports it.
        """
        session = self.sessions.get(params.get("sessionId", ""))
        if session is None or session.closing:
            return self._missing_session(req_id, params)
        raw = params.get("title")
        if not isinstance(raw, str):
            return _error(req_id, -32602, "title is required")
        title = _normalize_title(raw)
        if not title:
            return _error(req_id, -32602, "title must not be empty")
        session.title = title
        await session.update({"sessionUpdate": "session_info_update", "title": title})
        return _result(req_id, {"title": title})

    def _cancel_job(
        self, req_id: Any, params: dict[str, Any], method: str
    ) -> dict[str, Any]:
        session = self.sessions.get(params.get("sessionId", ""))
        if session is None or session.closing:
            return self._missing_session(req_id, params)
        key = "terminalId" if method == "terminal/cancel" else "toolCallId"
        value = params.get(key)
        if isinstance(value, str) and value:
            if (
                session.stop_job(terminal_id=value)
                if key == "terminalId"
                else session.stop_job(call_id=value)
            ):
                return _result(req_id, {})
        return _error(req_id, -32602, "Unknown or non-cancellable job")


async def run_acp(
    read_line: ReadLine,
    write_line: WriteLine,
    participant: Participant | AgentFactory,
) -> None:
    """Serve ACP over `read_line`/`write_line` until the client disconnects."""
    await AcpServer(participant, write_line).serve(read_line)
