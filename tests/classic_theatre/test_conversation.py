"""Contract tests for the conversation state shape, folds, and render (DESIGN2 §3, §5.2)."""

from time import time

from patchbay_llm.classic_theatre.conversation import (
    ASSISTANT,
    HUMAN,
    Conversation,
    append_event,
    render,
    role_for,
    turn_at,
    turn_end,
)
from patchbay_llm.events import Event, EventId, Media, PartialToolCall, Thought, new_id


def _ev(
    kind: str,
    author: str,
    *,
    complete: bool = True,
    content: tuple[Media, ...] = (),
) -> Event:
    return Event(
        id=new_id(),
        timestamp=time(),
        kind=kind,
        content=content,
        author=author,
        complete=complete,
    )


def test_append_only_extends_the_tuple() -> None:
    """The one-line default integration rule (DESIGN2 §3)."""
    state: Conversation = ()
    e1 = _ev("message", HUMAN)
    e2 = _ev("message", ASSISTANT)
    assert append_event(state, e1) == (e1,)
    assert append_event(append_event(state, e1), e2) == (e1, e2)


def test_turn_at_empty_state_is_the_human() -> None:
    """An empty conversation is the human's turn."""
    assert turn_at(()) == HUMAN


def test_turn_at_alternates_on_last_author() -> None:
    """Absent a turn_end, the last content author's counterpart is next."""
    state = (
        _ev("message", HUMAN),
        _ev("message", ASSISTANT),
    )
    assert turn_at(state) == HUMAN


def test_turn_at_picks_assistant_after_a_single_human_message() -> None:
    """One message from the human means the assistant is next."""
    state = (_ev("message", HUMAN),)
    assert turn_at(state) == ASSISTANT


def test_turn_end_hands_off_to_the_other_participant() -> None:
    """A turn_end by the assistant means the human is next (explicit handoff)."""
    state = (
        _ev("message", HUMAN),
        _ev("message", ASSISTANT),
        turn_end(ASSISTANT, "relinquished"),
    )
    assert turn_at(state) == HUMAN


def test_turn_end_by_human_hands_off_to_the_assistant() -> None:
    """A turn_end by the human hands the floor to the assistant."""
    state = (
        _ev("message", HUMAN),
        turn_end(HUMAN, "relinquished"),
    )
    assert turn_at(state) == ASSISTANT


def test_turn_at_skips_usage_and_config_events() -> None:
    """usage and config_change are authored but not content; turn_at ignores
    them and keys off the last content/turn_end author."""
    state = (
        _ev("message", HUMAN),
        _ev("message", ASSISTANT),
        _ev("usage", ASSISTANT),
        _ev("config_change", HUMAN),
        turn_end(ASSISTANT, "relinquished"),
    )
    assert turn_at(state) == HUMAN


def test_turn_end_event_carries_reason() -> None:
    """``turn_end`` records who relinquished and why."""
    e = turn_end(ASSISTANT, "relinquished")
    assert e.kind == "turn_end"
    assert e.author == ASSISTANT
    assert e.meta["reason"] == "relinquished"
    assert e.complete is True


# ── role_for: author -> Role collapse ───────────────────────────────────────


def test_role_for_llm_author_maps_to_llm() -> None:
    """The author matching llm_author collapses to the 'llm' role."""
    assert role_for("assistant", "assistant") == "llm"


def test_role_for_other_author_maps_to_user() -> None:
    """Any author other than llm_author collapses to the 'user' role."""
    assert role_for("alice", "assistant") == "user"


def test_role_for_none_author_maps_to_user() -> None:
    """A None author (no one responsible) collapses to the 'user' role."""
    assert role_for(None, "assistant") == "user"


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
    prompt = render(state, ASSISTANT)
    assert [m.role for m in prompt.messages] == ["user", "llm", "user"]


def test_render_puts_system_prompt_in_directives() -> None:
    """A system prompt becomes the prompt's directives."""
    state = [_content_ev("message", "alice", Media("text/plain", b"hi"))]
    prompt = render(state, ASSISTANT, "Be brief.")
    assert prompt.directives == (Media("text/plain", b"Be brief."),)
    assert [m.role for m in prompt.messages] == ["user"]


def test_render_without_system_prompt_has_no_directives() -> None:
    """``None`` or an empty system prompt leaves directives empty."""
    state = [_content_ev("message", "alice", Media("text/plain", b"hi"))]
    assert not render(state, ASSISTANT).directives
    assert not render(state, ASSISTANT, None).directives
    assert not render(state, ASSISTANT, "").directives


def test_render_does_not_merge_adjacent_same_role() -> None:
    """Adjacent same-role messages are kept separate; the engine adapter owns merging."""
    state = [
        _content_ev("message", "alice", Media("text/plain", b"hi")),
        _content_ev("message", "bob", Media("text/plain", b"hey")),
    ]
    prompt = render(state, ASSISTANT)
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
    prompt = render(state, ASSISTANT)
    assert len(prompt.messages) == 1
    assert prompt.messages[0].role == "user"


def test_render_drops_signature_less_thought() -> None:
    """A Thought with no signature cannot be replayed, so it is dropped."""
    state = [_content_ev("thought", ASSISTANT, Thought("hmm", signature=None))]
    prompt = render(state, ASSISTANT)
    assert prompt.messages[0].parts == ()


def test_render_keeps_signed_thought() -> None:
    """A Thought with a signature is shown."""
    state = [_content_ev("thought", ASSISTANT, Thought("hmm", signature="sig"))]
    prompt = render(state, ASSISTANT)
    assert prompt.messages[0].parts == (Thought("hmm", signature="sig"),)


def test_render_drops_partial_tool_call() -> None:
    """A PartialToolCall has no parsed args and is never shown to a model."""
    state = [
        _content_ev(
            "tool_call", ASSISTANT, PartialToolCall("c1", "get_weather", '{"ci')
        )
    ]
    prompt = render(state, ASSISTANT)
    assert prompt.messages[0].parts == ()
