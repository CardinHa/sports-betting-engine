from __future__ import annotations

from typing import Protocol, runtime_checkable

from sbx.qa.external_parser import PickSpec


class LLMUnavailable(Exception):
    """Raised when the LLM backend is unreachable or returns an error."""


@runtime_checkable
class LLMClient(Protocol):
    def phrase(self, answer, *, history: list[tuple[str, str]] = ...) -> str: ...
    def parse_pick(self, text: str) -> PickSpec: ...


class StubLLMClient:
    """Deterministic client used in tests and when SBX_USE_MOCKS=1."""

    def __init__(
        self,
        *,
        canned_prose: str = "Stub response — the pick is grounded in the provided facts.",
        raise_on_phrase: bool = False,
        raise_on_parse: bool = False,
    ) -> None:
        self._canned = canned_prose
        self._raise_phrase = raise_on_phrase
        self._raise_parse = raise_on_parse

    def phrase(self, answer, *, history: list[tuple[str, str]] = ()) -> str:
        if self._raise_phrase:
            raise LLMUnavailable("stub configured to fail")
        return self._canned

    def parse_pick(self, text: str) -> PickSpec:
        if self._raise_parse:
            raise LLMUnavailable("stub configured to fail")
        return PickSpec(
            game_hint="NYY@BOS",
            market="moneyline",
            side="NYY",
            price_american=-150,
            stake_units=2.0,
        )


def get_llm_client() -> LLMClient:
    """Factory. Returns StubLLMClient when SBX_USE_MOCKS=1.
    Task 8 extends this with the real OllamaClient path."""
    from sbx.core.config import get_settings
    settings = get_settings()
    if settings.use_mocks:
        return StubLLMClient()
    raise LLMUnavailable("real LLM client not yet implemented (see Task 8)")
