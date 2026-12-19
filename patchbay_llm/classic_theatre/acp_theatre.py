"""The ACP theatre: a JSON-RPC consumer of the classic theatre shape.

Mirrors :mod:`repl_theatre`'s turn loop, replacing terminal I/O with ACP's
newline-delimited JSON-RPC wire protocol, plus cancellation, which a
synchronous REPL has no use for: ``session/cancel`` cancels the session's
in-flight turn task; the turn loop catches the resulting
``asyncio.CancelledError``, journals whatever was mid-emission as a
truncated (``complete=False``) event, and reports the turn as idle with
``stopReason: "cancelled"``.

This module takes an abstract ``ReadLine``/``WriteLine`` pair rather than binding
to ``asyncio.StreamReader`` or OS stdio.  The caller (typically an example script)
wraps stdio in those callables.

No persistence, no tools, no usage reporting yet.
"""

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from time import time
from typing import (
    Any,
    Awaitable,
    Callable,
)

from patchbay_llm.classic_theatre.conversation import (
    ASSISTANT,
    HUMAN,
    Conversation,
    append_event,
    message,
    turn_at,
    turn_end,
)
from patchbay_llm.events import Event, Media
from patchbay_llm.freeze import event_kind, join_partial
from patchbay_llm.live_updates import (
    LiveUpdate,
    MessageUpdate,
    ThoughtUpdate,
)
from patchbay_llm.participants.llm import LlmParticipant

ReadLine = Callable[[], Awaitable[str | None]]
WriteLine = Callable[[str], Awaitable[None]]


@dataclass
class _Session:
    state: Conversation = ()
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    task: "asyncio.Task[None] | None" = None


SessionId = str

sessions: dict[SessionId, _Session] = {}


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
    return {"state": "running"}


def _state_update_idle(stop_reason: str) -> dict[str, Any]:
    return {"state": "idle", "stopReason": stop_reason}


def _truncated_event(updates: list[LiveUpdate], author: str) -> Event:
    """A ``complete=False`` Event for a slot cancelled mid-emission."""
    return Event(
        id=updates[0].id,
        ts=time(),
        kind=event_kind(updates),
        content=(join_partial(updates),),
        author=author,
        complete=False,
    )


async def _handle_prompt(
    session: _Session,
    session_id: SessionId,
    prompt_blocks: list[dict[str, Any]],
    participant: LlmParticipant,
    write_line: WriteLine,
) -> dict[str, Any]:
    """Handle a session/prompt request — the turn loop."""
    async with session.lock:
        session.task = asyncio.current_task()
        try:
            text = _extract_prompt_text(prompt_blocks)
            session.state = append_event(session.state, message(HUMAN, text))
            session.state = append_event(session.state, turn_end(HUMAN, "relinquished"))

            await write_line(_notify(session_id, _state_update_running()))

            stop_reason = "end_turn"
            while turn_at(session.state) == ASSISTANT:
                open_updates: list[LiveUpdate] = []
                try:
                    async for item in participant.act(session.state):
                        if isinstance(item, Event):
                            open_updates = []
                            session.state = append_event(session.state, item)
                            update = _event_to_acp(item)
                        else:
                            open_updates.append(item)
                            update = _live_update_to_acp(item)
                        if update is not None:
                            await write_line(_notify(session_id, update))
                except asyncio.CancelledError:
                    if open_updates:
                        session.state = append_event(
                            session.state, _truncated_event(open_updates, ASSISTANT)
                        )
                    session.state = append_event(
                        session.state, turn_end(ASSISTANT, "cancelled")
                    )
                    stop_reason = "cancelled"
                    break

            await write_line(_notify(session_id, _state_update_idle(stop_reason)))
            return {}
        finally:
            session.task = None


async def _handle_request(
    request: dict[str, Any],
    participant: LlmParticipant,
    write_line: WriteLine,
) -> dict[str, Any] | None:
    """Handle a JSON-RPC request. Returns a response dict or None."""
    method = request.get("method")
    params = request.get("params", {})
    req_id = request.get("id")

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2",
                "info": {"name": "patchbay-llm", "version": "0.1.0"},
                "capabilities": {"session": {}},
            },
        }

    if method == "session/new":
        if "cwd" not in params:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "cwd is required"},
            }
        session_id = str(uuid.uuid4())
        sessions[session_id] = _Session()
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"sessionId": session_id, "configOptions": []},
        }

    if method == "session/prompt":
        session_id = params.get("sessionId", "")
        if session_id not in sessions:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32001, "message": "Unknown session"},
            }
        result = await _handle_prompt(
            sessions[session_id],
            session_id,
            params.get("prompt", []),
            participant,
            write_line,
        )
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": result,
        }

    if method == "session/cancel":
        session_id = params.get("sessionId", "")
        session = sessions.get(session_id)
        if session is not None and session.task is not None:
            session.task.cancel()
        return None

    if method == "session/close":
        session_id = params.get("sessionId", "")
        if session_id not in sessions:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32001, "message": "Unknown session"},
            }
        del sessions[session_id]
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {},
        }

    # Unknown method
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": "Method not found"},
    }


async def run_acp(
    read_line: ReadLine,
    write_line: WriteLine,
    participant: LlmParticipant,
) -> None:
    """Run the ACP protocol.

    ``read_line`` returns one line of input (or None at EOF).
    ``write_line`` sends one line of output.
    """
    tasks: set[asyncio.Task[None]] = set()

    async def handler(line: str):
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            return  # Ignore malformed JSON

        response = await _handle_request(request, participant, write_line)
        if response is not None and response.get("id") is not None:
            await write_line(json.dumps(response))

    while True:
        line = await read_line()
        if line is None:
            break
        task = asyncio.create_task(handler(line))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    await asyncio.gather(*tasks)
