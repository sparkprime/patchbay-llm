"""Model facts, prices and token counts.

``Catalogue`` is a separate interface from ``InferEngine`` because model
facts, prices and token counts are static-data lookups -- no network call
is ever needed to answer them, unlike everything ``InferEngine`` does.
Keeping it dependency-free means budgeting and cost accounting can run with
no engine, no API key and no live connection at all.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal
from typing import Mapping

from patchbay_llm.events import Usage
from patchbay_llm.infer_engine.prompt import Prompt
from patchbay_llm.infer_engine.request import Effort

__all__ = ["Rate", "Facts", "Catalogue"]


@dataclass(frozen=True)
class Rate:
    """Currency units per token, one entry per category."""

    input: Decimal
    cache_read: Decimal
    cache_write: Decimal
    output: Decimal


@dataclass(frozen=True)
class Facts:
    """Quantities that are both reliable and load-bearing.  No capability booleans.

    ``thinking`` maps each :class:`Effort` to the token budget the adapter will
    actually request (0 means unsupported -> effort-style provider).
    ``rates`` is ``(threshold, Rate)`` pairs ascending by threshold; the
    threshold is the total prompt-token count above which the rate applies.
    """

    model: str
    window: int
    max_output: int
    breakpoints: int
    breakpoint_min: int
    thinking: Mapping[Effort, int]
    rates: tuple[tuple[int, Rate], ...]


class Catalogue(ABC):
    """A second, separate interface -- no network, no inference."""

    @abstractmethod
    def facts(self, model: str) -> Facts:
        """Return the reliable, load-bearing quantities for ``model``."""

    @abstractmethod
    def price(self, usage: Usage) -> Decimal:
        """Return the computed cost for a usage record."""

    @abstractmethod
    def measure(self, prompt: Prompt, model: str) -> int:
        """Return an approximate token count for ``prompt`` under ``model``."""
