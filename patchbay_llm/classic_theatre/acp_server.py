"""The ACP server: classic theatres, one per session, over newline-delimited JSON-RPC.

An `AcpServer` is not a theatre but the manager of a set of them.  It speaks
JSON-RPC over one transport, creates a theatre for each `session/new`, and
routes every later request to its session by id; the theatres themselves are
the arbiter of :mod:`patchbay_llm.classic_theatre.theatre`, unchanged.  What
the wire protocol adds is framing and two out-of-band controls.
`session/prompt` offers text to the session's theatre through a `Rendezvous`
-- a single cell, not a queue: the offer succeeds only while the theatre is
parked waiting for the human's line, and is refused otherwise.
`session/cancel` preempts the model's turn wherever it is; `session/close`
closes the theatre outright.

Each session runs one long-lived theatre task, which is what lets the
reader answer control messages at any time rather than only inside a turn:
a prompt is answered when the theatre next comes ready for input -- with
the turn's stop reason, and never before the human could speak again.

This module takes an abstract `ReadLine`/`WriteLine` pair rather than
binding to `asyncio.StreamReader` or OS stdio.  The caller (typically an
example script) wraps stdio in those callables.  All state lives in the
`AcpServer` instance, so servers are independent of one another.

No persistence, no tools, no usage reporting yet.
"""

import asyncio
import json
import uuid
from typing import Any, Awaitable, Callable

from patchbay_llm.classic_theatre.conversation import (
    ASSISTANT,
    HUMAN,
    Conversation,
)
from patchbay_llm.classic_theatre.theatre import Item, Theatre
from patchbay_llm.events import Event, Media
from patchbay_llm.live_updates import LiveUpdate, MessageUpdate, ThoughtUpdate
from patchbay_llm.participants import Participant
from patchbay_llm.participants.human import HumanParticipant

__all__ = ["AcpServer", "run_acp", "Rendezvous", "ReadLine", "WriteLine"]

ReadLine = Callable[[], Awaitable[str | None]]
WriteLine = Callable[[str], Awaitable[None]]

SessionId = str

_STOP_REASONS = {"cancelled": "cancelled", "cap": "max_tokens"}
"""Journal turn_end reasons that map to a distinct ACP stopReason.

Anything else -- `relinquished`, `error` -- is reported as `end_turn`:
ACP has no vocabulary for a failed turn yet.
"""


def _notify(session_id: SessionId, update: dict[str, Any]) -> str:
    """Build an ACP notification line."""
    return json.dumps(
        {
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


def _event_to_acp(item: Event) -> dict[str, Any] | None:
    """Convert an Event to an ACP update dict."""
    if item.author != ASSISTANT:
        return None
    if item.kind == "message":
        return {
            "sessionUpdate": "agent_message",
            "messageId": item.id,
            "content": [
                _content_block(b) for b in item.content if isinstance(b, Media)
            ],
        }
    if item.kind == "thought":
        return {
            "sessionUpdate": "agent_thought",
            "messageId": item.id,
            "content": [
                _content_block(b) for b in item.content if isinstance(b, Media)
            ],
        }
    return None


def _state_update_running() -> dict[str, Any]:
    """The running-state notification: the model's turn has begun."""
    return {"state": "running"}


def _state_update_idle(stop_reason: str) -> dict[str, Any]:
    """The idle-state notification: the theatre awaits the human again."""
    return {"state": "idle", "stopReason": stop_reason}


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
        return self._future is not None

    def offer(self, text: str) -> bool:
        """Deliver `text` to a waiting `get`; `False` if nobody waits."""
        future = self._future
        if future is None:
            return False
        self._future = None
        future.set_result(text)
        return True

    async def get(self) -> str:
        """Park until an offer arrives; the cell stays armed while parked."""
        if self._future is None:
            self._future = asyncio.get_running_loop().create_future()
            if self._on_armed is not None:
                self._on_armed()
        try:
            return await self._future
        finally:
            self._future = None


class _Session:
    """One ACP session: the frontend of one theatre, its input cell, and the run task.

    The run task starts at construction and parks the input cell.
    `session/prompt` offers to that cell and is answered only when the
    theatre comes ready for input again -- the cell re-arming after the
    model's turn -- which is also when the idle update goes out, so a
    client can never pipeline the next prompt into a theatre that is not
    waiting for it.
    """

    def __init__(
        self,
        session_id: SessionId,
        participant: Participant,
        write_line: WriteLine,
    ) -> None:
        self._session_id = session_id
        self._write_line = write_line
        self.ready: asyncio.Future[None] | None = None
        self.stop = "end_turn"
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

    async def _human_source(self) -> str:
        """The theatre's view of the human's input: the cell."""
        return await self.rendezvous.get()

    def _on_armed(self) -> None:
        """The theatre is ready for input again: answer the pending prompt."""
        if self.ready is not None and not self.ready.done():
            self.ready.set_result(None)

    def close(self) -> None:
        """End the session's performance.

        The theatre does not interrupt a human turn, so if it is parked on
        the input cell, release it: the empty line is dropped, not journalled.
        """
        self.theatre.close()
        self.rendezvous.offer("")

    def _finished(self, task: asyncio.Task[None]) -> None:
        """The run ended (close, or teardown): release any pending prompt."""
        if not task.cancelled():
            task.exception()  # retrieve it, so it is not "never retrieved"
        if self.ready is not None and not self.ready.done():
            self.ready.set_result(None)

    async def _listen(self, item: Item) -> None:
        """The theatre's listener: journal items as ACP session updates."""
        if isinstance(item, Event):
            if item.kind == "turn_end":
                if item.author == HUMAN:
                    await self._update(_state_update_running())
                else:
                    self.stop = _STOP_REASONS.get(
                        item.meta.get("reason", ""), "end_turn"
                    )
                return
            if item.author != ASSISTANT:
                return
            update = _event_to_acp(item)
        else:
            update = _live_update_to_acp(item)
        if update is not None:
            await self._update(update)

    async def _update(self, update: dict[str, Any]) -> None:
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

    def __init__(self, participant: Participant, write_line: WriteLine) -> None:
        self.sessions: dict[SessionId, _Session] = {}
        self._participant = participant
        self._write_line = write_line

    async def serve(self, read_line: ReadLine) -> None:
        """Read requests until the client disconnects, then close every session.

        `read_line` returns one line of input (or None at EOF).  Each
        session's theatre keeps running while requests are answered.
        """
        tasks: set["asyncio.Task[None]"] = set()

        while True:
            line = await read_line()
            if line is None:
                break
            task = asyncio.create_task(self._handle_line(line))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        await asyncio.gather(*tasks)
        self.close()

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
                return self._initialize(req_id)
            case "session/new":
                return self._session_new(req_id, params)
            case "session/prompt":
                return await self._session_prompt(req_id, params)
            case "session/cancel":
                session = self.sessions.get(params.get("sessionId", ""))
                if session is not None:
                    session.theatre.cancel()
                return None
            case "session/close":
                return self._session_close(req_id, params)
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

    @staticmethod
    def _initialize(req_id: Any) -> dict[str, Any]:
        return _result(
            req_id,
            {
                "protocolVersion": "2",
                "info": {"name": "patchbay-llm", "version": "0.1.0"},
                "capabilities": {"session": {}},
            },
        )

    def _session_new(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        if "cwd" not in params:
            return _error(req_id, -32602, "cwd is required")
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = _Session(
            session_id, self._participant, self._write_line
        )
        return _result(req_id, {"sessionId": session_id, "configOptions": []})

    async def _session_prompt(
        self, req_id: Any, params: dict[str, Any]
    ) -> dict[str, Any]:
        session_id = params.get("sessionId", "")
        session = self.sessions.get(session_id)
        if session is None:
            return _error(req_id, -32001, "Unknown session")
        if session.ready is not None:
            return _error(req_id, -32002, "Session is busy")
        text = _extract_prompt_text(params.get("prompt", []))
        session.ready = asyncio.get_running_loop().create_future()
        if not session.rendezvous.offer(text):
            session.ready = None
            return _error(req_id, -32002, "Session is not waiting for input")
        await session.ready
        session.ready = None
        await self._write_line(_notify(session_id, _state_update_idle(session.stop)))
        return _result(req_id, {})

    def _session_close(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        session_id = params.get("sessionId", "")
        session = self.sessions.get(session_id)
        if session is None:
            return _error(req_id, -32001, "Unknown session")
        session.close()
        del self.sessions[session_id]
        return _result(req_id, {})


async def run_acp(
    read_line: ReadLine,
    write_line: WriteLine,
    participant: Participant,
) -> None:
    """Serve ACP over `read_line`/`write_line` until the client disconnects."""
    await AcpServer(participant, write_line).serve(read_line)
