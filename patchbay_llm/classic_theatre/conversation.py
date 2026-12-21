"""The conversation: the minimal theatre's state shape, folds, and render.

``Conversation`` is a linear, append-only tuple of events -- the simplest
possible ``State``, and the only shape this theatre needs.  ``append_only``
is the integration rule that earns the convention its name; ``turn_at`` is
the two-party alternation fold the REPL and ACP theatres use to decide
whose turn is next; ``render`` is this theatre's translation of state into
a prompt.

A classic theatre has exactly two participants -- one ``HUMAN`` and one
``ASSISTANT`` -- so the participant identities are fixed constants, not
constructor-injected names.  Every event in the journal carries an ``author``
field drawn from this two-element set.

These are theatre-level concerns, not substrate: a different theatre
(preemptible, concurrent, search) would define its own ``turn_at``, its own
``integrate``, and its own ``render`` over the same ``Event`` substrate and
the same participants -- ``render`` depends on the shape of ``State``, which
is why it lives with that shape rather than at the substrate level.
"""

from time import time
from typing import Any, Literal, Mapping, Sequence

from patchbay_llm.events import (
    ContentBlock,
    Event,
    Media,
    PartialToolCall,
    Thought,
    ToolCall,
    ToolResult,
    new_id,
)
from patchbay_llm.infer_engine.prompt import Message, Part, Prompt, Role

__all__ = [
    "Conversation",
    "ParticipantName",
    "HUMAN",
    "ASSISTANT",
    "append_event",
    "turn_at",
    "turn_end",
    "role_for",
    "render",
]

Conversation = tuple[Event, ...]

ParticipantName = Literal["human", "assistant"]
HUMAN: ParticipantName = "human"
ASSISTANT: ParticipantName = "assistant"

_CONTENT_KINDS = ("message", "thought", "tool_call", "tool_result")


def append_event(state: Conversation, event: Event) -> Conversation:
    """Return a new conversation with the event appended."""
    return state + (event,)


def turn_at(state: Conversation) -> ParticipantName:
    """Two-party strict alternation.

    The next participant is whoever did *not* author the most recent content
    event or ``turn_end``.  An empty state is the human's turn (the human
    always speaks first).  ``turn_end`` is the explicit handoff signal; absent
    one, the last author of a content event is the speaker whose turn just
    ended -- both collapse to the same answer under strict alternation.
    """
    for e in reversed(state):
        if e.kind == "turn_end" or e.kind in _CONTENT_KINDS:
            assert e.author is not None
            return ASSISTANT if e.author == HUMAN else HUMAN
    return HUMAN


def turn_end(
    participant: ParticipantName, reason: str = "relinquished", **meta: Any
) -> Event:
    """A ``turn_end`` event: ``participant`` relinquished the floor for ``reason``.

    ``meta.reason`` is one of ``relinquished`` (the participant chose to
    stop), ``cancelled`` (the theatre cut it off), ``cap`` (a limit was hit),
    or ``error``.  Extra `meta` keywords ride alongside -- e.g. the theatre
    records what a failed participant raised as ``error=<detail>``.
    """
    return Event(
        id=new_id(),
        timestamp=time(),
        kind="turn_end",
        author=participant,
        meta={"reason": reason, **meta},
        complete=True,
    )


def role_for(author: str | None, llm_author: str) -> Role:
    """Collapse an event's author to a prompt role: ``llm_author`` or ``user``."""
    if author == llm_author:
        return "llm"
    return "user"


def _promptable(block: ContentBlock) -> Part | None:
    """``block`` as a prompt part, or ``None`` if it must not be shown.

    A :class:`PartialToolCall` has no parsed args and is therefore never
    shown to a model.  A :class:`Thought` without its signature cannot be
    replayed to a provider that requires one, so it is dropped rather than
    sent malformed.
    """
    if isinstance(block, PartialToolCall):
        return None
    if isinstance(block, Thought) and block.signature is None:
        return None
    return block


def render(
    state: Sequence[Event], llm_author: str, system_prompt: str | None = None
) -> Prompt:
    """Turn conversation state into a prompt.

    Takes ``Sequence[Event]`` rather than ``Conversation`` specifically: it
    only ever iterates, so it imposes no more than the shape it actually
    needs -- and matches the ``Render`` shape a participant is constructed
    with (:mod:`patchbay_llm.participants.llm`).

    A non-empty ``system_prompt`` becomes the prompt's directives; otherwise
    there are none.

    Everyone except ``llm_author`` is represented as a single user role; that
    collapse is forced by the inference vocabulary's binary ``Role``.
    Adjacent same-role messages are *not* merged here: the wire-format
    alternation requirement is a per-provider concern, owned by each
    ``InferEngine`` adapter (see ``litellm.py``'s ``_merge``), and re-merging
    here would be a second, drifting copy of the same rule.
    """
    messages: list[Message] = []
    pending: dict[str, None] = {}
    for e in state:
        if e.kind == "turn_end" and pending:
            messages.append(_interrupted_results(pending))
            pending.clear()
        if e.kind not in _CONTENT_KINDS:
            continue
        role = role_for(e.author, llm_author)
        parts = tuple(p for b in e.content if (p := _promptable(b)) is not None)
        if e.kind == "tool_result":
            results: list[ToolResult] = []
            for part in parts:
                if isinstance(part, ToolResult) and part.call in pending:
                    del pending[part.call]
                    if not e.complete:
                        part = ToolResult(
                            part.call,
                            part.content + (Media("text/plain", b"[interrupted]"),),
                            True,
                        )
                    results.append(part)
            if results:
                messages.append(Message("user", tuple(results)))
            continue
        if not e.complete and not parts:
            continue
        calls = [p for p in parts if isinstance(p, ToolCall)]
        # Adjacent assistant blocks in a model reply share one tool-call batch.
        if (
            role == "llm"
            and (calls or pending)
            and messages
            and messages[-1].role == "llm"
        ):
            previous = messages.pop()
            parts = previous.parts + parts
        elif pending:
            messages.append(_interrupted_results(pending))
            pending.clear()
        pending.update(dict.fromkeys(p.id for p in calls))
        messages.append(Message(role, parts))
    if pending:
        messages.append(_interrupted_results(pending))
    directives: tuple[Part, ...] = ()
    if system_prompt:
        directives = (Media("text/plain", system_prompt.encode()),)
    return Prompt(directives=directives, messages=tuple(messages))


def _interrupted_results(pending: Mapping[str, None]) -> Message:
    return Message(
        "user",
        tuple(
            ToolResult(
                call, (Media("text/plain", b"Tool execution was interrupted."),), True
            )
            for call in pending
        ),
    )
