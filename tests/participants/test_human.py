"""Contract tests for the human participant: one line, one turn."""

import pytest

from patchbay_llm.events import Media
from patchbay_llm.participants.human import HumanParticipant


@pytest.mark.asyncio
async def test_act_yields_one_message_and_no_turn_end() -> None:
    """One line of input becomes one complete message; the theatre ends the turn."""

    async def source() -> str:
        return "hello"

    human = HumanParticipant(source=source, name="human")

    items = [item async for item in human.act(())]

    assert [i.kind for i in items] == ["message"]
    first = items[0]
    assert first.author == "human"
    assert first.complete is True
    block = first.content[0]
    assert isinstance(block, Media)
    assert block.data == b"hello"


@pytest.mark.asyncio
async def test_act_propagates_source_errors() -> None:
    """A source that raises ends the act with the same error -- input ran out."""

    async def source() -> str:
        raise EOFError

    human = HumanParticipant(source=source, name="human")

    with pytest.raises(EOFError):
        _ = [item async for item in human.act(())]
