"""Exercise the public ACP tool loop with scripted inference and real Bash."""

import asyncio
import json
from io import StringIO
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import pytest

from patchbay_llm.acp.server import (
    AcpServer,
    AgentFactory,
    ReadLine,
    SessionEnv,
    WriteLine,
)
from patchbay_llm.acp.stdio import run_acp_stdio
from patchbay_llm.classic_theatre.participant_llm import LlmParticipant, Mode, Settings
from patchbay_llm.classic_theatre.theatre import ASSISTANT
from patchbay_llm.events import Media, Stop, ToolResult, Usage
from patchbay_llm.infer_engine.delta import CallDelta, Delta, Finish, SlotEnd, TextDelta
from patchbay_llm.infer_engine.engine import InferEngine
from patchbay_llm.infer_engine.request import Effort, Request
from patchbay_llm.infer_engine.validation import check
from patchbay_llm.tools import toolbox
from patchbay_llm.tools.examples import CALCULATOR, CLOCK
from patchbay_llm.tools.jobs import job_tools
from patchbay_llm.tools.process import BASH
from patchbay_llm.tools.runner import Job, Phase, Runner


class Script(InferEngine):
    """Consume one scripted reply per request and check each resulting prompt."""

    def __init__(self, *replies: tuple[Delta, ...]) -> None:
        self.requests: list[Request] = []
        self._replies = iter(replies)

    def run(self, request: Request) -> AsyncIterator[Delta]:
        assert not check(request.prompt)
        self.requests.append(request)
        return self._stream(next(self._replies))

    async def _stream(self, reply: tuple[Delta, ...]) -> AsyncIterator[Delta]:
        for delta in reply:
            yield delta


async def test_stdio_builds_a_runner_for_each_session(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Stdio setup creates isolated runners and enables job tools by mode."""
    monkeypatch.setattr("sys.stdin", StringIO("request\n"))

    async def ignore_job(_job: Job, _phase: Phase, _data: bytes) -> None:
        pass

    async def serve(
        read: ReadLine, write: WriteLine, make_participant: AgentFactory
    ) -> None:
        assert await read() == "request"
        assert await read() is None
        await write("response")
        first = make_participant(SessionEnv("first", tmp_path, ignore_job))
        second = make_participant(SessionEnv("second", tmp_path, ignore_job))
        assert isinstance(first, LlmParticipant) and isinstance(second, LlmParticipant)
        try:
            assert first.runner is not second.runner
            assert first.runner.cwd == second.runner.cwd == tmp_path.resolve()
            assert first.runner.spill_dir != second.runner.spill_dir
            assert first.modes["build"].tools == ("calculator", "job_wait", "job_kill")
            assert first.modes["example"].tools == ("calculator",)
            assert first.tools["job_wait"] is not second.tools["job_wait"]
            assert first.settings(()).mode == "example"
        finally:
            await first.runner.close()
            await second.runner.close()

    monkeypatch.setattr("patchbay_llm.acp.stdio.run_acp", serve)
    await run_acp_stdio(
        engine=Script(),
        tools=(CALCULATOR,),
        modes={
            "build": Mode("Build", ("calculator",)),
            "example": Mode("Example", ("calculator",)),
        },
        models=("model",),
        settings=Settings("model", "example"),
        job_control_modes=("build",),
    )
    assert capsys.readouterr().out == "response\n"


def finish(stop: Stop = Stop.END) -> Finish:
    """Build a terminal delta."""
    return Finish(stop, Usage("model", 1, 0, 0, 1, 0))


def call(slot: int, tool: str, **args: Any) -> tuple[Delta, Delta]:
    """Build a complete tool slot."""
    return CallDelta(slot, f"call{slot}", tool, json.dumps(args)), SlotEnd(slot)


class Client:
    """Capture update order and issue requests through the ACP server."""

    def __init__(
        self, engine: Script, tmp: Path, *, coding: bool = False, timeout: float = 0.2
    ) -> None:
        self.updates: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.aggregate: list[dict[str, Any]] = []
        self.runners: list[Runner] = []
        self.cwd = tmp

        async def capture(line: str) -> None:
            packet = json.loads(line)
            assert packet["jsonrpc"] == "2.0"
            self.aggregate.append(packet)
            self.updates.put_nowait(packet["params"]["update"])

        def make_agent(env: SessionEnv) -> LlmParticipant:
            runner = Runner(
                env.cwd,
                spill=coding,
                spill_parent=tmp,
                listener=env.tool_listener,
                soft_timeout=timeout,
                output_limit=128,
            )
            self.runners.append(runner)
            tools = (
                toolbox((BASH, *job_tools(runner)))
                if coding
                else toolbox((CALCULATOR, CLOCK))
            )
            return LlmParticipant(
                engine,
                ASSISTANT,
                runner,
                tools,
                {
                    "build": Mode("Build", tuple(tools), system_prompt="Build prompt"),
                    "plan": Mode("Plan", (), system_prompt="Plan prompt"),
                },
                ("a", "b"),
                Settings("a", "build"),
            )

        self.server = AcpServer(make_agent, capture)

    async def request(self, method: str, **params: Any) -> dict[str, Any]:
        """Return the result or error object."""
        response = await self.server.handle(
            {"id": 1, "method": method, "params": params}
        )
        assert response is not None
        return response

    async def new(self) -> str:
        """Create a session in the test workspace."""
        response = await self.request("session/new", cwd=str(self.cwd))
        return response["result"]["sessionId"]

    async def prompt(self, sid: str, text: str = "go") -> str:
        """Get the inserted message ID, before the turn finishes."""
        response = await self.request(
            "session/prompt", sessionId=sid, prompt=[{"type": "text", "text": text}]
        )
        return response["result"]["messageId"]

    async def until(self, match: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
        """Read the next matching update, with a test failure on timeout."""
        async with asyncio.timeout(5):
            while True:
                update = await self.updates.get()
                if match(update):
                    return update


def results(request: Request) -> list[ToolResult]:
    """Extract tool answers supplied to the model."""
    return [
        part
        for message in request.prompt.messages
        for part in message.parts
        if isinstance(part, ToolResult)
    ]


@pytest.mark.asyncio
async def test_session_config_and_multi_tool_turn(tmp_path: Path) -> None:
    """One request can call multiple tools; mode choices are session-local and enforced."""
    engine = Script(
        (
            *call(0, "calculator", expression="6*7"),
            *call(1, "clock"),
            finish(Stop.TOOLS),
        ),
        (TextDelta(0, "done"), SlotEnd(0), finish()),
        (*call(0, "calculator", expression="1+1"), finish(Stop.TOOLS)),
        (finish(),),
        (finish(),),
    )
    client = Client(engine, tmp_path)
    first, second = await client.new(), await client.new()
    for key, value in (("model", "b"), ("thought_level", "high")):
        response = await client.request(
            "session/set_config_option",
            sessionId=first,
            configId=key,
            type="id",
            value=value,
        )
        assert "result" in response
    try:
        message_id = await client.prompt(first)
        await client.until(lambda u: u.get("state") == "idle")
        assert [r.model for r in engine.requests] == ["b", "b"]
        assert all(
            request.prompt.directives == (Media("text/plain", b"Build prompt"),)
            and [tool.name for tool in request.tools] == ["calculator", "clock"]
            for request in engine.requests
        )
        assert engine.requests[0].knobs.think is Effort.HIGH
        answers = results(engine.requests[1])
        assert [r.call for r in answers] == ["call0", "call1"]
        assert answers[0].content[0].data.startswith(b"42")
        assert b"+00:00" in answers[1].content[0].data
        assert any(
            p["params"]["update"].get("messageId") == message_id
            for p in client.aggregate
        )
        assert "result" in await client.request(
            "session/set_config_option",
            sessionId=first,
            configId="mode",
            type="id",
            value="plan",
        )
        await client.prompt(first)
        await client.until(lambda u: u.get("state") == "idle")
        for request in engine.requests[2:4]:
            assert request.model == "b"
            assert request.prompt.directives == (Media("text/plain", b"Plan prompt"),)
            assert not request.tools
        answer = results(engine.requests[3])[-1]
        assert answer.failed and b"not available" in answer.content[0].data
        await client.prompt(second)
        await client.until(lambda u: u.get("state") == "idle")
        assert engine.requests[4].model == "a"
        assert engine.requests[4].prompt.directives == (
            Media("text/plain", b"Build prompt"),
        )
    finally:
        for sid in (first, second):
            await client.request("session/close", sessionId=sid)


@pytest.mark.asyncio
async def test_background_bash_replay_and_cancel(tmp_path: Path) -> None:
    """A detached Bash terminal stays live while idle; its complete log is readable."""
    engine = Script(
        (
            *call(
                0,
                "bash",
                command="printf '%0400d\\n' 0; printf '%s\\n' \"$PWD\"; sleep 60",
            ),
            finish(Stop.TOOLS),
        ),
        (finish(),),
    )
    client = Client(engine, tmp_path, coding=True)
    sid = await client.new()
    directory = client.runners[0].spill_dir
    assert directory is not None
    try:
        await client.prompt(sid)
        idle = await client.until(lambda u: u.get("state") == "idle")
        terminal = idle["background"][0]["terminalId"]
        answer = results(engine.requests[1])[0].content[0].data
        assert b"bytes omitted" in answer and b"Still running" in answer
        log = directory / f"{terminal}.log"
        assert str(log).encode() in answer
        assert log.read_bytes() == b"0" * 400 + b"\n" + str(tmp_path).encode() + b"\n"

        before = len(client.aggregate)
        response = await client.request(
            "session/resume",
            sessionId=sid,
            cwd=str(tmp_path),
            replayFrom={"type": "start"},
        )
        assert "result" in response
        replay = [packet["params"]["update"] for packet in client.aggregate[before:]]
        assert any(u.get("terminalId") == terminal for u in replay)
        assert replay[-2]["sessionUpdate"] == "replay_complete"
        assert replay[-1]["background"] == idle["background"]

        assert "result" in await client.request(
            "terminal/cancel", sessionId=sid, terminalId=terminal
        )
        stopped = await client.until(
            lambda u: u.get("toolCallId") == "call0" and u.get("status") == "cancelled"
        )
        assert stopped["capabilities"] is None
        await client.until(
            lambda u: u.get("state") == "idle" and u.get("background") == []
        )
        assert log.exists()
    finally:
        await client.request("session/close", sessionId=sid)
    assert not directory.exists()


@pytest.mark.asyncio
async def test_cancel_one_tool_then_answer_a_held_prompt(tmp_path: Path) -> None:
    """Cancel a foreground tool without cancelling its turn or a queued user message."""
    engine = Script(
        (*call(0, "bash", command="sleep 60"), finish(Stop.TOOLS)),
        (finish(),),
        (finish(),),
    )
    client = Client(engine, tmp_path, coding=True, timeout=30)
    sid = await client.new()
    async with asyncio.timeout(5):
        try:
            first = await client.prompt(sid)
            await client.until(
                lambda u: u.get("toolCallId") == "call0"
                and u.get("status") == "in_progress"
            )
            held = asyncio.create_task(client.prompt(sid, "second"))
            await asyncio.sleep(0)
            assert not held.done()
            response = await client.request(
                "tool_call/cancel", sessionId=sid, toolCallId="call0"
            )
            assert "result" in response
            assert await held != first
            await client.until(lambda u: u.get("state") == "idle")
            await client.until(lambda u: u.get("state") == "idle")
            assert len(engine.requests) == 3
            result = results(engine.requests[1])[0]
            assert result.failed and b"Cancelled" in result.content[0].data
        finally:
            await client.request("session/close", sessionId=sid)
