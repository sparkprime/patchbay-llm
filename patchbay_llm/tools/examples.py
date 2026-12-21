"""Small starter tools for an agent without workspace access."""

import ast
import math
import operator
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Callable, Mapping

from patchbay_llm.infer_engine.request import Tool
from patchbay_llm.tools import Chunk, ToolContext, ToolDef, ToolFailed

_OPERATIONS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: lambda left, right: left / right,
    ast.FloorDiv: lambda left, right: left // right,
    ast.Mod: operator.mod,
    ast.Pow: math.pow,
}


def _number(node: ast.expr) -> float:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        value = float(node.value)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _number(node.operand)
        if isinstance(node.op, ast.USub):
            value = -value
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
        left, right = _number(node.left), _number(node.right)
        value = float(_OPERATIONS[type(node.op)](left, right))
    else:
        raise ToolFailed("Use arithmetic operators and numeric literals only.")
    if not math.isfinite(value):
        raise ToolFailed("Result is outside the finite numeric range.")
    return value


async def _calculate(
    args: Mapping[str, Any], _: ToolContext
) -> AsyncGenerator[Chunk, None]:
    expression: str = args["expression"].strip()
    if len(expression) > 500:
        raise ToolFailed("Expression exceeds 500 characters.")
    try:
        value = _number(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ValueError, TypeError, ArithmeticError) as exc:
        raise ToolFailed(f"Invalid arithmetic expression: {exc}") from exc
    yield str(value)


async def _clock(
    _: Mapping[str, Any], _ctx: ToolContext
) -> AsyncGenerator[Chunk, None]:
    yield datetime.now(timezone.utc).isoformat(timespec="seconds")


CALCULATOR = ToolDef(
    Tool(
        "calculator",
        "Evaluate a numeric arithmetic expression.",
        {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    ),
    _calculate,
)

CLOCK = ToolDef(
    Tool(
        "clock",
        "Get the current date and time in UTC.",
        {
            "type": "object",
            "properties": {},
        },
    ),
    _clock,
)
