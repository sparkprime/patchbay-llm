"""The classic LLM participant's journal-to-prompt projection."""

from patchbay_llm.classic_theatre.participant_llm import (
    _render,  # pyright: ignore[reportPrivateUsage]
)
from patchbay_llm.classic_theatre.participant_llm import (
    _role_for,  # pyright: ignore[reportPrivateUsage]
)
from patchbay_llm.classic_theatre.theatre import ASSISTANT
from patchbay_llm.events import Event, EventId, Media, PartialToolCall, Thought, new_id


def test_role_for_llm_author_maps_to_llm() -> None:
    """The author matching llm_author collapses to the 'llm' role."""
    assert _role_for("assistant", "assistant") == "llm"


def test_role_for_other_author_maps_to_user() -> None:
    """Any author other than llm_author collapses to the 'user' role."""
    assert _role_for("alice", "assistant") == "user"


def test_role_for_none_author_maps_to_user() -> None:
    """A None author (no one responsible) collapses to the 'user' role."""
    assert _role_for(None, "assistant") == "user"


# ── render: conversation state -> prompt ────────────────────────────────────


def _content_ev(kind: str, author: str | None, *blocks: object) -> Event:
    return Event(
        id=EventId(str(new_id())),
        timestamp=0.0,
        kind=kind,
        author=author,
        content=tuple(blocks),  # type: ignore[arg-type]
        complete=True,
    )


def test_render_collapses_non_llm_authors_to_user() -> None:
    """Everyone except llm_author maps to the ``user`` role."""
    state = [
        _content_ev("message", "alice", Media("text/plain", b"hi")),
        _content_ev("message", ASSISTANT, Media("text/plain", b"hello")),
        _content_ev("message", "bob", Media("text/plain", b"hey")),
    ]
    prompt = _render(state, ASSISTANT)
    assert [m.role for m in prompt.messages] == ["user", "llm", "user"]


def test_render_puts_system_prompt_in_directives() -> None:
    """A system prompt becomes the prompt's directives."""
    state = [_content_ev("message", "alice", Media("text/plain", b"hi"))]
    prompt = _render(state, ASSISTANT, "Be brief.")
    assert prompt.directives == (Media("text/plain", b"Be brief."),)
    assert [m.role for m in prompt.messages] == ["user"]


def test_render_without_system_prompt_has_no_directives() -> None:
    """``None`` or an empty system prompt leaves directives empty."""
    state = [_content_ev("message", "alice", Media("text/plain", b"hi"))]
    assert not _render(state, ASSISTANT).directives
    assert not _render(state, ASSISTANT, None).directives
    assert not _render(state, ASSISTANT, "").directives


def test_render_does_not_merge_adjacent_same_role() -> None:
    """Adjacent same-role messages are kept separate; the engine adapter owns merging."""
    state = [
        _content_ev("message", "alice", Media("text/plain", b"hi")),
        _content_ev("message", "bob", Media("text/plain", b"hey")),
    ]
    prompt = _render(state, ASSISTANT)
    # Two distinct user messages, not one merged message.
    assert len(prompt.messages) == 2
    assert all(m.role == "user" for m in prompt.messages)


def test_render_skips_non_content_kinds() -> None:
    """Events whose kind is not in the content vocabulary are dropped."""
    state = [
        _content_ev("message", "alice", Media("text/plain", b"hi")),
        _content_ev("usage", ASSISTANT),  # meta-less usage event
        _content_ev("turn_end", "alice"),
    ]
    prompt = _render(state, ASSISTANT)
    assert len(prompt.messages) == 1
    assert prompt.messages[0].role == "user"


def test_render_drops_signature_less_thought() -> None:
    """A Thought with no signature cannot be replayed, so it is dropped."""
    state = [_content_ev("thought", ASSISTANT, Thought("hmm", signature=None))]
    prompt = _render(state, ASSISTANT)
    assert prompt.messages[0].parts == ()


def test_render_keeps_signed_thought() -> None:
    """A Thought with a signature is shown."""
    state = [_content_ev("thought", ASSISTANT, Thought("hmm", signature="sig"))]
    prompt = _render(state, ASSISTANT)
    assert prompt.messages[0].parts == (Thought("hmm", signature="sig"),)


def test_render_drops_partial_tool_call() -> None:
    """A PartialToolCall has no parsed args and is never shown to a model."""
    state = [
        _content_ev(
            "tool_call", ASSISTANT, PartialToolCall("c1", "get_weather", '{"ci')
        )
    ]
    prompt = _render(state, ASSISTANT)
    assert prompt.messages[0].parts == ()
