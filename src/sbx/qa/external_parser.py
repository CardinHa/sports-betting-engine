from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PickSpec:
    game_hint: str
    market: str
    side: str
    price_american: int
    stake_units: float | None = None
    line: float | None = None


@dataclass
class ParseResult:
    spec: PickSpec
    confidence: float
    ambiguities: list[str]


class ParseUnavailable(Exception):
    """Raised when free-form parsing cannot be done (no LLM, Ollama down)."""


_MARKET_ALIASES = {
    "ml": "moneyline",
    "moneyline": "moneyline",
    "total": "total",
    "totals": "total",
    "ou": "total",
    "runline": "runline",
    "rl": "runline",
    "spread": "runline",
}


def _normalize_market(m: str) -> str:
    key = m.lower().strip()
    if key not in _MARKET_ALIASES:
        raise ValueError(f"unknown market: {m}")
    return _MARKET_ALIASES[key]


def parse_structured(flags: dict[str, Any]) -> PickSpec:
    if "game" not in flags:
        raise ValueError("game is required")
    if "market" not in flags:
        raise ValueError("market is required")
    if "side" not in flags:
        raise ValueError("side is required")

    market = _normalize_market(str(flags["market"]))
    price = int(flags.get("price", -110))
    stake = flags.get("stake")
    stake_units = float(stake) if stake is not None else None
    line = flags.get("line")
    line_val = float(line) if line is not None else None

    return PickSpec(
        game_hint=str(flags["game"]),
        market=market,
        side=str(flags["side"]),
        price_american=price,
        stake_units=stake_units,
        line=line_val,
    )


def parse_freeform(text: str, llm) -> ParseResult:
    """Parse a free-form pick string using an LLMClient.

    Raises ParseUnavailable if llm is None or raises LLMUnavailable.
    """
    if llm is None:
        raise ParseUnavailable("no LLM client available")
    try:
        spec = llm.parse_pick(text)
    except Exception as e:
        from sbx.qa.llm import LLMUnavailable
        if isinstance(e, (LLMUnavailable, ValueError, TypeError)):
            raise ParseUnavailable(str(e)) from e
        raise
    return ParseResult(spec=spec, confidence=0.9, ambiguities=[])
