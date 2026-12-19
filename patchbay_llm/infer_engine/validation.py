"""Validation helpers shipped with the API.

``check_stream`` verifies the stream ordering contract documented in
:mod:`patchbay_llm.infer_engine.delta`:

1. at most one slot is open at a time -- a delta naming a slot other than
   the one currently open is a contract violation;
2. every ``SlotEnd`` matches the currently open slot (a ``SlotEnd`` with
   nothing open, or for a different slot number, is a violation);
3. no slot is still open when ``Finish`` arrives;
4. ``Finish`` is the last item of a stream that ran to completion, and there
   is at most one ``Finish``.

This is the same invariant :func:`patchbay_llm.infer_engine.stream.stream_live_updates`
enforces inline (raising ``StreamContractError``); ``check_stream`` is the
reusable, engine-agnostic form of it, usable against any synthetic ``Delta``
sequence without a network or journal.

``check`` validates a :class:`Prompt` against the referential invariants that
the type system cannot express.
"""

from dataclasses import dataclass
from typing import Iterable

from patchbay_llm.infer_engine.delta import Delta, Finish, SlotEnd
from patchbay_llm.infer_engine.prompt import Prompt, Thought, ToolCall, ToolResult

__all__ = ["Problem", "check", "check_stream"]


@dataclass(frozen=True)
class Problem:
    """A validation problem found by :func:`check`."""

    message: str


def check(prompt: Prompt) -> tuple[Problem, ...]:
    """Validate a prompt.  An empty result means the prompt is valid.

    The invariants that matter are referential (which the type system cannot
    express), so there is one mechanism instead of splitting ``Part`` into
    ``UserPart`` / ``LlmPart``.
    """
    problems: list[Problem] = []

    # Directives may not contain ToolCall/ToolResult -- those are conversational.
    for part in prompt.directives:
        if isinstance(part, ToolCall | ToolResult):
            problems.append(
                Problem(f"directives must not contain {type(part).__name__}")
            )

    seen_calls: set[str] = set()
    pending_calls: set[str] = set()

    for msg in prompt.messages:
        if msg.role == "user":
            for part in msg.parts:
                if isinstance(part, Thought):
                    problems.append(Problem("Thought may only appear in llm messages"))
                if isinstance(part, ToolCall):
                    problems.append(Problem("ToolCall may only appear in llm messages"))
                if isinstance(part, ToolResult):
                    if part.call not in seen_calls:
                        problems.append(
                            Problem(
                                f"ToolResult references unknown ToolCall id {part.call!r}"
                            )
                        )
                    pending_calls.discard(part.call)
        else:  # llm
            # Every ToolCall from the previous llm message must be answered before
            # this one arrives.
            if pending_calls:
                problems.append(
                    Problem(
                        f"unanswered ToolCall(s) before next llm message: {sorted(pending_calls)}"
                    )
                )
                pending_calls.clear()
            for part in msg.parts:
                if isinstance(part, ToolResult):
                    problems.append(
                        Problem("ToolResult may only appear in user messages")
                    )
                if isinstance(part, ToolCall):
                    seen_calls.add(part.id)
                    pending_calls.add(part.id)

    # Trailing unanswered ToolCalls (the model just called tools) are normal --
    # the round is not finished yet -- so they are not flagged here.
    return tuple(problems)


def check_stream(deltas: Iterable[Delta]) -> None:
    """Assert the stream ordering contract.  Raises ``AssertionError`` on violation.

    The contract is the one documented in :mod:`patchbay_llm.infer_engine.delta`:
    at most one slot is open at a time, every ``SlotEnd`` matches the open slot,
    no slot is open at ``Finish``, and ``Finish`` is last and unique.
    """
    saw_finish = False
    open_slot: int | None = None
    for delta in deltas:
        if saw_finish:
            raise AssertionError("delta arrived after Finish")
        if isinstance(delta, Finish):
            if open_slot is not None:
                raise AssertionError(f"Finish arrived with slot {open_slot} still open")
            saw_finish = True
            continue
        if isinstance(delta, SlotEnd):
            if open_slot is None:
                raise AssertionError(f"SlotEnd({delta.slot}) arrived with no slot open")
            if open_slot != delta.slot:
                raise AssertionError(
                    f"SlotEnd({delta.slot}) does not match the open slot "
                    f"({open_slot})"
                )
            open_slot = None
            continue
        # A content delta (TextDelta / ThoughtDelta / CallDelta).
        if open_slot is not None and open_slot != delta.slot:
            raise AssertionError(
                f"delta for slot {delta.slot} arrived while slot "
                f"{open_slot} is still open"
            )
        if open_slot is None:
            open_slot = delta.slot
