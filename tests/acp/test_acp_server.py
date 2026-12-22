"""End-to-end tests for the ACP server."""

import asyncio
import json
from typing import Any, AsyncIterator, Sequence

import pytest

from patchbay_llm.acp.server import (
    AcpServer,
    AgentFactory,
    SessionEnv,
    run_acp,
)
from patchbay_llm.classic_theatre.participant_llm import accumulate
from patchbay_llm.classic_theatre.theatre import ASSISTANT
from patchbay_llm.events import Event
from patchbay_llm.infer_engine.delta import (
    Delta,
    Finish,
    SlotEnd,
    Stop,
    TextDelta,
    Usage,
)
from patchbay_llm.infer_engine.engine import InferEngine
from patchbay_llm.infer_engine.prompt import Prompt
from patchbay_llm.infer_engine.request import Request
from patchbay_llm.live_updates import LiveUpdate
from patchbay_llm.participants import Participant


class FakeEngine(InferEngine):
    """Fake inference engine that yields a pre-built delta sequence."""

    def __init__(self, deltas: list[Delta]) -> None:
        self._deltas = deltas

    def run(self, request: Request) -> AsyncIterator[Delta]:
        """Yield the pre-built delta sequence, ignoring the request."""
        del request
        return self._iter()

    async def _iter(self) -> AsyncIterator[Delta]:
        for delta in self._deltas:
            yield delta


class _HangingEngine(InferEngine):
    """Yields one TextDelta, then hangs until cancelled.

    ``chunk_sent`` is set only once the *consumer* has already pulled the
    first delta and asked for the next -- i.e. once the chunk is guaranteed
    to have been journalled and written -- which is what makes the
    cancellation test below race-free without polling.
    """

    def __init__(self) -> None:
        self.chunk_sent = asyncio.Event()
        self._hang = asyncio.Event()

    def run(self, request: Request) -> AsyncIterator[Delta]:
        del request
        return self._iter()

    async def _iter(self) -> AsyncIterator[Delta]:
        yield TextDelta(0, "partial reply")
        self.chunk_sent.set()
        await self._hang.wait()  # never set; only cancellation ends this


class _PlainParticipant:
    """Exercise ACP's generic participant path without agent configuration."""

    name = ASSISTANT

    def __init__(self, engine: InferEngine) -> None:
        self._engine = engine

    def act(self, state: Sequence[Event]) -> AsyncIterator[Event | LiveUpdate]:
        """Stream the scripted reply independently of the journal."""
        del state
        return accumulate(self._engine.run(Request("claude", Prompt())), self.name)


def _participant(engine: InferEngine) -> Participant:
    return _PlainParticipant(engine)


def _agent_factory(engine: InferEngine) -> AgentFactory:
    """Wrap an engine as a v2 agent factory that ignores its environment."""

    def make(env: SessionEnv) -> Participant:
        del env
        return _participant(engine)

    return make


class _Capturer:
    """Captures write_line calls into a list."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    async def capture(self, line: str) -> None:
        """Append a line to the capture list."""
        self.lines.append(line)


def _strip_lines(lines: list[str]) -> list[dict[str, Any]]:
    """Parse JSON lines from the capture."""
    result: list[dict[str, Any]] = []
    for line in lines:
        if line.strip():
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return result


@pytest.mark.asyncio
async def test_run_acp_initialize() -> None:
    """Initialize request returns protocol version and capabilities."""
    cap = _Capturer()
    input_queue: asyncio.Queue[str | None] = asyncio.Queue()
    input_queue.put_nowait(
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    )
    input_queue.put_nowait(None)

    async def read_line() -> str | None:
        return await input_queue.get()

    await run_acp(
        read_line,
        cap.capture,
        _participant(FakeEngine([])),
    )

    lines = _strip_lines(cap.lines)
    assert len(lines) == 1
    assert lines[0]["jsonrpc"] == "2.0"
    assert lines[0]["id"] == 1
    result = lines[0]["result"]
    assert result["protocolVersion"] == "2"
    assert result["info"]["name"] == "patchbay-llm"
    assert "session" in result["capabilities"]


@pytest.mark.asyncio
async def test_run_acp_session_new() -> None:
    """session/new creates a session and returns sessionId."""
    cap = _Capturer()
    input_queue: asyncio.Queue[str | None] = asyncio.Queue()
    input_queue.put_nowait(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session/new",
                "params": {"cwd": "/tmp"},
            }
        )
    )
    input_queue.put_nowait(None)

    async def read_line() -> str | None:
        return await input_queue.get()

    await run_acp(
        read_line,
        cap.capture,
        _participant(FakeEngine([])),
    )

    lines = _strip_lines(cap.lines)
    assert len(lines) == 1
    assert lines[0]["result"]["sessionId"] is not None
    assert lines[0]["result"]["configOptions"] == []


@pytest.mark.asyncio
async def test_run_acp_method_not_found() -> None:
    """Unknown methods return method not found error."""
    cap = _Capturer()
    input_queue: asyncio.Queue[str | None] = asyncio.Queue()
    input_queue.put_nowait(
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "session/fork", "params": {}})
    )
    input_queue.put_nowait(None)

    async def read_line() -> str | None:
        return await input_queue.get()

    await run_acp(
        read_line,
        cap.capture,
        _participant(FakeEngine([])),
    )

    lines = _strip_lines(cap.lines)
    assert len(lines) == 1
    assert lines[0]["error"]["code"] == -32601


@pytest.mark.asyncio
async def test_run_acp_session_prompt_roundtrip() -> None:
    """session/new then session/prompt with the returned sessionId succeeds."""
    cap = _Capturer()
    input_queue: asyncio.Queue[str | None] = asyncio.Queue()

    deltas: list[Delta] = [
        TextDelta(slot=0, text="hello"),
        SlotEnd(slot=0),
        Finish(
            stop=Stop.END,
            usage=Usage(
                model="m", input=10, cache_read=0, cache_write=0, output=5, thought=0
            ),
        ),
    ]

    async def read_line() -> str | None:
        return await input_queue.get()

    async def send_prompt_after_new() -> None:
        while not cap.lines:
            await asyncio.sleep(0.01)
        new_response = json.loads(cap.lines[0])
        sid = new_response["result"]["sessionId"]
        input_queue.put_nowait(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "hi"}],
                    },
                }
            )
        )
        input_queue.put_nowait(None)

    input_queue.put_nowait(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session/new",
                "params": {"cwd": "/tmp"},
            }
        )
    )

    task = asyncio.create_task(send_prompt_after_new())

    await run_acp(
        read_line,
        cap.capture,
        _participant(FakeEngine(deltas)),
    )
    await task

    lines = _strip_lines(cap.lines)
    # session/new response + notifications + session/prompt response
    assert len(lines) >= 2
    new_response = lines[0]
    assert new_response["id"] == 1
    sid = new_response["result"]["sessionId"]
    assert sid  # non-empty
    # Find the session/prompt response (has id: 2); notifications have method instead
    prompt_responses = [l for l in lines if l.get("id") == 2]
    assert len(prompt_responses) == 1
    assert "error" not in prompt_responses[0]


@pytest.mark.asyncio
async def test_run_acp_session_prompt_unknown_session() -> None:
    """session/prompt with an unknown sessionId returns -32001."""
    cap = _Capturer()
    input_queue: asyncio.Queue[str | None] = asyncio.Queue()
    input_queue.put_nowait(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "session/prompt",
                "params": {
                    "sessionId": "nope",
                    "prompt": [{"type": "text", "text": "hi"}],
                },
            }
        )
    )
    input_queue.put_nowait(None)

    async def read_line() -> str | None:
        return await input_queue.get()

    await run_acp(
        read_line,
        cap.capture,
        _participant(FakeEngine([])),
    )

    lines = _strip_lines(cap.lines)
    assert len(lines) == 1
    assert lines[0]["error"]["code"] == -32001


@pytest.mark.asyncio
async def test_run_acp_prompt_while_busy_is_refused() -> None:
    """session/prompt during an in-flight turn is refused, not queued.

    The session's input cell is a rendezvous, not a queue: only the offer
    the theatre is parked waiting for can be delivered, and a second
    prompt while a turn is running gets a JSON-RPC error.
    """
    cap = _Capturer()
    input_queue: asyncio.Queue[str | None] = asyncio.Queue()
    engine = _HangingEngine()

    async def read_line() -> str | None:
        return await input_queue.get()

    async def drive() -> None:
        input_queue.put_nowait(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/new",
                    "params": {"cwd": "/tmp"},
                }
            )
        )
        while not cap.lines:
            await asyncio.sleep(0.01)
        sid = json.loads(cap.lines[0])["result"]["sessionId"]
        input_queue.put_nowait(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "hi"}],
                    },
                }
            )
        )
        await engine.chunk_sent.wait()  # the first turn is mid-flight

        input_queue.put_nowait(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "again"}],
                    },
                }
            )
        )
        while not [l for l in cap.lines if json.loads(l).get("id") == 3]:
            await asyncio.sleep(0.01)

        input_queue.put_nowait(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "method": "session/cancel",
                    "params": {"sessionId": sid},
                }
            )
        )
        input_queue.put_nowait(None)

    driver = asyncio.create_task(drive())
    await run_acp(
        read_line,
        cap.capture,
        _participant(engine),
    )
    await driver

    refused = [json.loads(l) for l in cap.lines if json.loads(l).get("id") == 3]
    assert len(refused) == 1
    assert refused[0]["error"]["code"] == -32002


@pytest.mark.asyncio
async def test_run_acp_session_cancel_truncates_the_turn() -> None:
    """session/cancel interrupts an in-flight turn.

    Whatever was mid-emission is journalled as a ``complete=False`` event,
    the turn ends with reason ``cancelled``, and the client is told
    ``state_update: idle, stopReason: cancelled``.
    """
    cap = _Capturer()
    input_queue: asyncio.Queue[str | None] = asyncio.Queue()
    engine = _HangingEngine()

    async def read_line() -> str | None:
        return await input_queue.get()

    async def drive() -> str:
        input_queue.put_nowait(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session/new",
                    "params": {"cwd": "/tmp"},
                }
            )
        )
        while not cap.lines:
            await asyncio.sleep(0.01)
        sid = json.loads(cap.lines[0])["result"]["sessionId"]

        input_queue.put_nowait(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session/prompt",
                    "params": {
                        "sessionId": sid,
                        "prompt": [{"type": "text", "text": "hi"}],
                    },
                }
            )
        )
        # Set only once the chunk has already been consumed and journalled
        # (see _HangingEngine) -- no arbitrary sleep needed to avoid a race.
        await engine.chunk_sent.wait()

        input_queue.put_nowait(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "method": "session/cancel",
                    "params": {"sessionId": sid},
                }
            )
        )
        input_queue.put_nowait(None)
        return sid

    driver = asyncio.create_task(drive())
    server = AcpServer(_participant(engine), cap.capture)
    await server.serve(read_line)
    sid = await driver

    state = server.sessions[sid].state
    truncated = [e for e in state if e.kind == "message" and e.complete is False]
    assert len(truncated) == 1

    ends = [e for e in state if e.kind == "turn_end" and e.author == ASSISTANT]
    assert ends[-1].meta["reason"] == "cancelled"

    idle_updates = [
        json.loads(l)["params"]["update"]
        for l in cap.lines
        if json.loads(l).get("method") == "session/update"
        and json.loads(l)["params"]["update"].get("state") == "idle"
    ]
    assert idle_updates
    assert idle_updates[-1]["stopReason"] == "cancelled"


def _request(req_id: int, method: str, **params: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}


def _reply_deltas() -> list[Delta]:
    return [
        TextDelta(slot=0, text="hello"),
        SlotEnd(slot=0),
        Finish(
            stop=Stop.END,
            usage=Usage(
                model="m", input=1, cache_read=0, cache_write=0, output=1, thought=0
            ),
        ),
    ]


async def _new_session(server: AcpServer, cwd: str = "/tmp") -> str:
    response = await server.handle(_request(1, "session/new", cwd=cwd))
    assert response is not None
    await asyncio.sleep(0)  # let the session's run task park on its input cell
    return response["result"]["sessionId"]


async def _shutdown(server: AcpServer) -> None:
    server.close()
    await asyncio.gather(
        *(s.run_task for s in server.sessions.values()), return_exceptions=True
    )


def _updates(cap: _Capturer) -> list[dict[str, Any]]:
    return [
        l["params"]["update"]
        for l in _strip_lines(cap.lines)
        if l.get("method") == "session/update"
    ]


@pytest.mark.asyncio
async def test_session_list_filters_by_cwd_and_orders_newest_first() -> None:
    """session/list reports every live session, newest activity first."""
    cap = _Capturer()
    server = AcpServer(_participant(FakeEngine(_reply_deltas())), cap.capture)
    older = await _new_session(server, "/a")
    newer = await _new_session(server, "/b")
    server.sessions[older].created_at -= 100

    response = await server.handle(_request(2, "session/list"))
    assert response is not None
    listed = response["result"]["sessions"]
    assert [s["sessionId"] for s in listed] == [newer, older]
    assert [s["cwd"] for s in listed] == ["/b", "/a"]
    assert all("updatedAt" in s for s in listed)

    response = await server.handle(_request(3, "session/list", cwd="/a/"))
    assert response is not None
    assert [s["sessionId"] for s in response["result"]["sessions"]] == [older]

    response = await server.handle(_request(4, "session/list", cursor="next"))
    assert response is not None
    assert response["error"]["code"] == -32602
    await _shutdown(server)


@pytest.mark.asyncio
async def test_session_list_drops_closed_sessions() -> None:
    """A session closed by the client is no longer listed."""
    server = AcpServer(_participant(FakeEngine([])), _Capturer().capture)
    sid = await _new_session(server)
    await server.handle(_request(2, "session/close", sessionId=sid))
    response = await server.handle(_request(3, "session/list"))
    assert response is not None
    assert response["result"]["sessions"] == []


@pytest.mark.asyncio
async def test_initialize_advertises_the_title_capability() -> None:
    """initialize advertises `session/set_title` in both protocol flavors."""
    for participant in (_participant(FakeEngine([])), _agent_factory(FakeEngine([]))):
        server = AcpServer(participant, _Capturer().capture)
        response = await server.handle(_request(1, "initialize"))
        assert response is not None
        assert response["result"]["capabilities"]["session"]["title"] == {}


@pytest.mark.asyncio
async def test_set_title_normalizes_notifies_and_lists() -> None:
    """set_title stores a normalized title, notifies, and lists it back."""
    cap = _Capturer()
    server = AcpServer(_participant(FakeEngine([])), cap.capture)
    sid = await _new_session(server)

    response = await server.handle(
        _request(2, "session/set_title", sessionId=sid, title="  Fix  the\nlogin\tbug ")
    )
    assert response is not None
    assert response["result"] == {"title": "Fix the login bug"}
    assert _updates(cap) == [
        {"sessionUpdate": "session_info_update", "title": "Fix the login bug"}
    ]

    response = await server.handle(_request(3, "session/list"))
    assert response is not None
    assert [s["title"] for s in response["result"]["sessions"]] == ["Fix the login bug"]

    response = await server.handle(
        _request(4, "session/set_title", sessionId=sid, title="Second title")
    )
    assert response is not None
    assert response["result"] == {"title": "Second title"}
    assert server.sessions[sid].title == "Second title"

    response = await server.handle(
        _request(5, "session/set_title", sessionId="nope", title="x")
    )
    assert response is not None
    assert response["error"]["code"] == -32001
    await _shutdown(server)


@pytest.mark.asyncio
async def test_set_title_rejects_bad_requests() -> None:
    """Unknown sessions (v2) and blank or non-string titles are refused."""
    server = AcpServer(_agent_factory(FakeEngine([])), _Capturer().capture)
    sid = await _new_session(server)

    async def error(**params: Any) -> dict[str, Any]:
        response = await server.handle(_request(2, "session/set_title", **params))
        assert response is not None
        assert "error" in response
        return response["error"]

    assert await error(sessionId="nope", title="t") == {
        "code": -32002,
        "message": "Unknown session",
        "data": {"sessionId": "nope"},
    }
    assert (await error(sessionId=sid))["code"] == -32602
    assert (await error(sessionId=sid, title=None))["code"] == -32602
    assert (await error(sessionId=sid, title=42))["code"] == -32602
    assert (await error(sessionId=sid, title=" \n\t "))["code"] == -32602

    response = await server.handle(_request(3, "session/close", sessionId=sid))
    assert response is not None
    assert "error" not in response


@pytest.mark.asyncio
async def test_set_title_works_while_a_turn_runs() -> None:
    """Retitling is out-of-band: it succeeds mid-turn."""
    engine = _HangingEngine()
    server = AcpServer(_participant(engine), _Capturer().capture)
    sid = await _new_session(server)
    prompt = asyncio.create_task(
        server.handle(
            _request(
                2,
                "session/prompt",
                sessionId=sid,
                prompt=[{"type": "text", "text": "hi"}],
            )
        )
    )
    async with asyncio.timeout(5):
        await engine.chunk_sent.wait()  # the model's turn is now mid-flight

    response = await server.handle(
        _request(3, "session/set_title", sessionId=sid, title="mid-turn rename")
    )
    assert response is not None
    assert response["result"] == {"title": "mid-turn rename"}
    assert server.sessions[sid].title == "mid-turn rename"

    server.sessions[sid].cancel()
    response = await prompt
    assert response is not None
    assert "error" not in response
    await _shutdown(server)


@pytest.mark.asyncio
async def test_session_resume_rejects_bad_requests() -> None:
    """Unknown sessions, a missing or other cwd, and odd cursors are refused."""
    server = AcpServer(_participant(FakeEngine([])), _Capturer().capture)
    sid = await _new_session(server)

    async def code(**params: Any) -> int:
        response = await server.handle(_request(2, "session/resume", **params))
        assert response is not None
        return response["error"]["code"]

    assert await code(sessionId="nope", cwd="/tmp") == -32001
    assert await code(sessionId=sid) == -32602
    assert await code(sessionId=sid, cwd="/elsewhere") == -32602
    assert await code(sessionId=sid, cwd="/tmp", replayFrom={"type": "later"}) == -32602
    assert await code(sessionId=sid, cwd="/tmp", replayFrom="start") == -32602
    await _shutdown(server)


@pytest.mark.asyncio
async def test_session_resume_without_replay_only_syncs_state() -> None:
    """Resuming without replayFrom sends no history and no replay_complete."""
    cap = _Capturer()
    server = AcpServer(_participant(FakeEngine(_reply_deltas())), cap.capture)
    sid = await _new_session(server)
    await server.handle(
        _request(
            2, "session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "hi"}]
        )
    )
    cap.lines.clear()

    response = await server.handle(
        _request(3, "session/resume", sessionId=sid, cwd="/tmp")
    )
    assert response is not None
    assert "error" not in response
    updates = _updates(cap)
    assert [u["sessionUpdate"] for u in updates] == ["state_update"]
    assert updates[0]["state"] == "idle"
    await _shutdown(server)


@pytest.mark.asyncio
async def test_session_resume_replays_history_then_marks_it_complete() -> None:
    """Replay sends both sides of the conversation, then replay_complete, then state."""
    cap = _Capturer()
    server = AcpServer(_participant(FakeEngine(_reply_deltas())), cap.capture)
    sid = await _new_session(server)
    await server.handle(
        _request(
            2, "session/prompt", sessionId=sid, prompt=[{"type": "text", "text": "hi"}]
        )
    )
    cap.lines.clear()

    response = await server.handle(
        _request(
            3,
            "session/resume",
            sessionId=sid,
            cwd="/tmp",
            replayFrom={"type": "start"},
        )
    )
    assert response is not None
    assert "error" not in response
    updates = _updates(cap)
    assert [u["sessionUpdate"] for u in updates] == [
        "user_message",
        "agent_message",
        "replay_complete",
        "state_update",
    ]
    assert updates[0]["content"] == [{"type": "text", "text": "hi"}]
    assert updates[1]["content"] == [{"type": "text", "text": "hello"}]
    assert updates[0]["messageId"] != updates[1]["messageId"]
    assert updates[3] == {
        "sessionUpdate": "state_update",
        "state": "idle",
        "stopReason": "end_turn",
    }
    await _shutdown(server)


class _ReleasableEngine(InferEngine):
    """Yields one chunk, then waits for `release` before finishing the reply."""

    def __init__(self) -> None:
        self.chunk_sent = asyncio.Event()
        self.release = asyncio.Event()

    def run(self, request: Request) -> AsyncIterator[Delta]:
        del request
        return self._iter()

    async def _iter(self) -> AsyncIterator[Delta]:
        yield TextDelta(0, "hel")
        self.chunk_sent.set()
        await self.release.wait()
        for delta in _reply_deltas()[1:]:
            yield delta


@pytest.mark.asyncio
async def test_session_resume_holds_live_updates_until_replay_is_complete() -> None:
    """What the running turn says during a replay goes out after replay_complete."""
    engine = _ReleasableEngine()
    gate = asyncio.Event()
    blocking = False
    cap = _Capturer()

    async def slow_write(line: str) -> None:
        cap.lines.append(line)
        if blocking:
            await gate.wait()

    server = AcpServer(_participant(engine), slow_write)
    sid = await _new_session(server)
    prompt = asyncio.create_task(
        server.handle(
            _request(
                2,
                "session/prompt",
                sessionId=sid,
                prompt=[{"type": "text", "text": "hi"}],
            )
        )
    )
    await engine.chunk_sent.wait()
    cap.lines.clear()

    blocking = True
    resume = asyncio.create_task(
        server.handle(
            _request(
                3,
                "session/resume",
                sessionId=sid,
                cwd="/tmp",
                replayFrom={"type": "start"},
            )
        )
    )
    await asyncio.sleep(0.01)  # the replay is now stuck writing its first update
    engine.release.set()
    await asyncio.sleep(0.01)  # the turn finishes meanwhile
    blocking = False
    gate.set()
    await resume
    await prompt

    kinds = [u["sessionUpdate"] for u in _updates(cap)]
    marker = kinds.index("replay_complete")
    assert kinds[:marker] == ["user_message"]
    assert "agent_message" in kinds[marker + 1 :]
    assert kinds.count("replay_complete") == 1
    await _shutdown(server)
