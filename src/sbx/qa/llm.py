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


import json
import math

import httpx


_PHRASE_SYS_PROMPT = """\
You are a sports-betting research assistant. You only phrase answers using
the numeric facts you are given. NEVER invent percentages, odds, or ratios.
If the user asks about a number you weren't given, say 'I don't have that number.'
Keep the response under 120 words.
"""

_PARSE_SYS_PROMPT = """\
You parse a free-form betting pick into JSON with keys:
  game_hint (string like "NYY@BOS"), market ("moneyline"|"total"|"runline"),
  side (string), price_american (int), stake_units (number or null).
Respond with a single JSON object and nothing else.
"""


class OllamaClient:
    def __init__(
        self, model: str, base_url: str = "http://localhost:11434",
        timeout_s: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._transport: httpx.BaseTransport | None = None  # test injection hook

    def _client(self) -> httpx.Client:
        kwargs = {"timeout": self.timeout_s, "base_url": self.base_url}
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return httpx.Client(**kwargs)

    def _generate(self, system: str, user: str) -> str:
        try:
            with self._client() as http:
                resp = http.post("/api/generate", json={
                    "model": self.model,
                    "system": system,
                    "prompt": user,
                    "stream": False,
                })
            if resp.status_code == 404:
                raise LLMUnavailable(f"model '{self.model}' not found in Ollama")
            if resp.status_code != 200:
                raise LLMUnavailable(f"ollama returned {resp.status_code}")
            return resp.json().get("response", "").strip()
        except httpx.TransportError as e:
            raise LLMUnavailable(f"cannot reach ollama: {e}") from e

    def phrase(self, answer, *, history: list[tuple[str, str]] = ()) -> str:
        facts = json.dumps(answer.numeric_facts, indent=2)
        points = "\n- ".join(answer.talking_points)
        user = (
            f"Numeric facts (use ONLY these numbers):\n{facts}\n\n"
            f"Talking points to cover:\n- {points}\n"
        )
        if history:
            prior = "\n".join(f"User: {u}\nAssistant: {a}" for u, a in history)
            user = f"{prior}\n\n{user}"
        return self._generate(_PHRASE_SYS_PROMPT, user)

    def parse_pick(self, text: str) -> PickSpec:
        from sbx.qa.external_parser import _normalize_market
        raw = self._generate(_PARSE_SYS_PROMPT, text)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise LLMUnavailable(f"parse_pick: model returned non-JSON: {raw[:100]}") from e
        try:
            market = _normalize_market(str(data.get("market", "moneyline")))
            price = int(data.get("price_american", -110))
            stake_raw = data.get("stake_units")
            stake = float(stake_raw) if stake_raw is not None else None
            if stake is not None and not math.isfinite(stake):
                raise ValueError(f"non-finite stake_units: {stake_raw}")
        except (ValueError, TypeError) as e:
            raise LLMUnavailable(f"parse_pick: invalid field in {raw[:100]}: {e}") from e
        return PickSpec(
            game_hint=str(data.get("game_hint", "")),
            market=market,
            side=str(data.get("side", "")),
            price_american=price,
            stake_units=stake,
        )


def get_llm_client() -> LLMClient:
    from sbx.core.config import get_settings
    settings = get_settings()
    if settings.use_mocks:
        return StubLLMClient()
    return OllamaClient(
        model=settings.ollama_model,
        base_url=settings.ollama_url,
        timeout_s=settings.ollama_timeout_s,
    )
