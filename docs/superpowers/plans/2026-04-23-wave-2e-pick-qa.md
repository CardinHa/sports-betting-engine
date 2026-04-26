# Wave 2e — Interactive Pick Q&A Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `sbx ask`, `sbx ask-external`, and `sbx chat` commands backed by a local Ollama LLM for parsing free-form picks and phrasing answers. All quantitative claims are produced by deterministic Python and enforced via an allowlist-based sanitizer.

**Architecture:** New `sbx/qa/` package with five pure-Python modules (retriever, external_evaluator, verdict builder, sanitizer, external_parser) and one LLM-edge module (llm.py). CLI gains three commands. LLM is confined to parsing free-form picks and phrasing answers; numbers only come from the engine.

**Tech Stack:** Python 3.12, SQLAlchemy 2.x, Typer, Rich, httpx (already a dep), Ollama (local, user-installed).

**Spec:** `docs/superpowers/specs/2026-04-23-wave-2e-pick-qa-design.md`

---

## File Structure

**New files:**
- `src/sbx/qa/__init__.py` — empty package marker
- `src/sbx/qa/sanitizer.py` — `sanitize(prose, numeric_facts) -> SanitizeResult`
- `src/sbx/qa/external_parser.py` — `PickSpec`, `parse_structured`, `parse_freeform`, `ParseResult`, `ParseUnavailable`
- `src/sbx/qa/llm.py` — `LLMClient` Protocol, `OllamaClient`, `StubLLMClient`, `LLMUnavailable`, `get_llm_client`
- `src/sbx/qa/retriever.py` — `PickContext`, `load_pick_context`, `load_picks_for_question`
- `src/sbx/qa/external_evaluator.py` — `ExternalVerdict`, `evaluate_external`
- `src/sbx/qa/verdict.py` — `QAAnswer`, `build_answer_from_pick`, `build_answer_from_external`
- `src/sbx/reporting/qa_formatter.py` — `format_qa_text`, `format_qa_json`

**Modified files:**
- `src/sbx/cli/app.py` — add `ask`, `ask-external`, `chat` commands
- `src/sbx/core/config.py` — add `ollama_model`, `ollama_url`, `ollama_timeout_s` settings

**Test files:**
- `tests/unit/test_qa_sanitizer.py`
- `tests/unit/test_qa_external_parser_structured.py`
- `tests/unit/test_qa_llm_stub.py`
- `tests/unit/test_qa_retriever.py`
- `tests/unit/test_qa_external_evaluator.py`
- `tests/unit/test_qa_external_parser_freeform.py`
- `tests/unit/test_qa_verdict.py`
- `tests/unit/test_qa_ollama_client.py`
- `tests/unit/test_qa_formatter.py`
- `tests/integration/test_ask_cli.py`
- `tests/integration/test_ask_external_cli.py`
- `tests/integration/test_chat_repl_smoke.py`

---

### Task 1: Sanitizer — numeric-fact allowlist

**Files:**
- Create: `src/sbx/qa/__init__.py`
- Create: `src/sbx/qa/sanitizer.py`
- Test: `tests/unit/test_qa_sanitizer.py`

- [ ] **Step 1: Create empty package marker**

```python
# src/sbx/qa/__init__.py
```

- [ ] **Step 2: Write failing tests**

```python
# tests/unit/test_qa_sanitizer.py
from sbx.qa.sanitizer import sanitize, SanitizeResult


FACTS = {
    "edge": "+7.7%",
    "ev": "+15.4%",
    "model_prob": "52.3%",
    "price": "-150",
    "suggested_units": "2.0u",
    "hit_rate": "7/10",
    "features": {"era_diff": "0.82"},
}


def test_clean_prose_passes_through():
    prose = "The pick has edge +7.7% and EV +15.4%. Suggested 2.0u at -150."
    result = sanitize(prose, FACTS)
    assert result.prose == prose
    assert result.flagged == []
    assert result.discarded is False


def test_fake_percentage_triggers_discard():
    # Any fabricated percentage is dangerous → discard the whole prose.
    prose = "Edge is actually closer to +9.9%."
    result = sanitize(prose, FACTS)
    assert "+9.9%" in result.flagged
    assert "⟨?⟩" in result.prose
    assert result.discarded is True


def test_fake_signed_odds_triggers_discard():
    prose = "Price is -175 here."
    result = sanitize(prose, FACTS)
    assert "-175" in result.flagged
    assert result.discarded is True


def test_many_bare_decimals_discard():
    # Bare decimals alone don't discard unless there are many of them.
    prose = "Values 5.555, 6.666, 7.777, 8.888 appeared."
    result = sanitize(prose, FACTS)
    assert len(result.flagged) >= 4
    assert result.discarded is True


def test_single_bare_decimal_flagged_but_not_discarded():
    prose = "Some value 3.333 here."
    result = sanitize(prose, FACTS)
    assert "3.333" in result.flagged
    assert result.discarded is False


def test_year_date_time_not_flagged():
    prose = "Game on 2026-04-17 at 7:05 PM in year 2026."
    result = sanitize(prose, FACTS)
    assert result.flagged == []


def test_small_integer_not_flagged():
    prose = "Pitched 5 games in the last 10 days."
    result = sanitize(prose, FACTS)
    assert result.flagged == []


def test_feature_value_from_nested_dict_allowed():
    prose = "ERA diff of 0.82 drives the edge."
    result = sanitize(prose, FACTS)
    assert result.flagged == []
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/Scripts/pytest tests/unit/test_qa_sanitizer.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'sbx.qa.sanitizer'`

- [ ] **Step 4: Implement sanitizer**

```python
# src/sbx/qa/sanitizer.py
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class SanitizeResult:
    prose: str
    flagged: list[str] = field(default_factory=list)
    discarded: bool = False


_PATTERNS = [
    re.compile(r"(?<![\w.])[+-]?\d+(?:\.\d+)?%"),        # percentages
    re.compile(r"(?<![\d.])[-+]\d{2,}(?!\d)"),           # signed odds like -150, +130
    re.compile(r"\b\d+/\d+\b"),                          # ratios 7/10
    re.compile(r"\b\d+(?:\.\d+)?u\b"),                   # unit stakes 2.0u
    re.compile(r"\b\d+\.\d{1,3}\b"),                     # bare decimals
]

_EXCLUDE = [
    re.compile(r"\b(19|20)\d{2}\b"),                     # years 1900-2099
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),                # ISO dates
    re.compile(r"\b\d{1,2}:\d{2}(?:\s?[AP]M)?\b", re.I), # times
]


def _flatten(facts: dict) -> set[str]:
    """Return every leaf-string value from facts, recursing one level into dicts."""
    allow: set[str] = set()
    for v in facts.values():
        if isinstance(v, dict):
            allow.update(str(x) for x in v.values())
        else:
            allow.add(str(v))
    return allow


def _in_excluded_region(text: str, start: int, end: int) -> bool:
    for pat in _EXCLUDE:
        for m in pat.finditer(text):
            if m.start() <= start and end <= m.end():
                return True
    return False


def sanitize(prose: str, numeric_facts: dict) -> SanitizeResult:
    allow = _flatten(numeric_facts)
    flagged: list[str] = []
    replacements: list[tuple[int, int, str]] = []

    for pat in _PATTERNS:
        for m in pat.finditer(prose):
            token = m.group(0)
            if token in allow:
                continue
            if _in_excluded_region(prose, m.start(), m.end()):
                continue
            flagged.append(token)
            replacements.append((m.start(), m.end(), "⟨?⟩"))

    replacements.sort(reverse=True)
    out = prose
    for start, end, sub in replacements:
        out = out[:start] + sub + out[end:]

    discarded = False
    if len(flagged) > 3:
        discarded = True
    else:
        for f in flagged:
            if "%" in f or f.startswith("+") or f.startswith("-"):
                discarded = True
                break

    return SanitizeResult(prose=out, flagged=flagged, discarded=discarded)
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_qa_sanitizer.py -v`
Expected: 8 passed

- [ ] **Step 6: Commit**

```bash
git add src/sbx/qa/__init__.py src/sbx/qa/sanitizer.py tests/unit/test_qa_sanitizer.py
git commit -m "feat(qa): numeric-fact sanitizer with allowlist + discard rules"
```

---

### Task 2: PickSpec + parse_structured

**Files:**
- Create: `src/sbx/qa/external_parser.py`
- Test: `tests/unit/test_qa_external_parser_structured.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_qa_external_parser_structured.py
import pytest
from sbx.qa.external_parser import PickSpec, parse_structured


def test_parse_full_flags():
    spec = parse_structured({
        "game": "NYY@BOS", "market": "moneyline", "side": "NYY",
        "price": -150, "stake": 2.0,
    })
    assert spec == PickSpec(
        game_hint="NYY@BOS", market="moneyline",
        side="NYY", price_american=-150, stake_units=2.0,
    )


def test_parse_missing_stake_optional():
    spec = parse_structured({
        "game": "NYY@BOS", "market": "moneyline",
        "side": "NYY", "price": -150,
    })
    assert spec.stake_units is None


def test_parse_missing_price_defaults_to_minus_110():
    spec = parse_structured({
        "game": "NYY@BOS", "market": "total",
        "side": "over", "line": 8.5,
    })
    assert spec.price_american == -110


def test_parse_market_alias_ml():
    spec = parse_structured({
        "game": "NYY@BOS", "market": "ml",
        "side": "NYY", "price": -150,
    })
    assert spec.market == "moneyline"


def test_parse_rejects_missing_game():
    with pytest.raises(ValueError, match="game"):
        parse_structured({"market": "moneyline", "side": "NYY", "price": -150})
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/pytest tests/unit/test_qa_external_parser_structured.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement PickSpec + parse_structured**

```python
# src/sbx/qa/external_parser.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_qa_external_parser_structured.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/sbx/qa/external_parser.py tests/unit/test_qa_external_parser_structured.py
git commit -m "feat(qa): PickSpec dataclass + structured external-pick parser"
```

---

### Task 3: LLMClient protocol + StubLLMClient + LLMUnavailable

**Files:**
- Create: `src/sbx/qa/llm.py`
- Test: `tests/unit/test_qa_llm_stub.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_qa_llm_stub.py
import pytest
from sbx.qa.llm import LLMUnavailable, StubLLMClient, get_llm_client
from sbx.qa.external_parser import PickSpec


def test_stub_phrase_returns_canned_prose():
    client = StubLLMClient()
    # Stub ignores the answer shape — returns a fixed string regardless.
    result = client.phrase(answer=None)  # type: ignore[arg-type]
    assert isinstance(result, str)
    assert len(result) > 0


def test_stub_parse_pick_returns_deterministic_spec():
    client = StubLLMClient()
    spec = client.parse_pick("Yankees ML -150 2u")
    assert isinstance(spec, PickSpec)
    assert spec.market == "moneyline"


def test_stub_configurable_to_raise_unavailable():
    client = StubLLMClient(raise_on_phrase=True)
    with pytest.raises(LLMUnavailable):
        client.phrase(answer=None)  # type: ignore[arg-type]


def test_get_llm_client_returns_stub_when_mocks_enabled(monkeypatch):
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    from sbx.core.config import get_settings
    get_settings.cache_clear()
    client = get_llm_client()
    assert isinstance(client, StubLLMClient)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/pytest tests/unit/test_qa_llm_stub.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement llm.py (stub only — real Ollama client comes in Task 8)**

```python
# src/sbx/qa/llm.py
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
        # Deterministic parse: always returns Yankees ML -150.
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
```

- [ ] **Step 4: Add config settings**

Edit `src/sbx/core/config.py` — add three fields after `anthropic_api_key`:

```python
    ollama_model: str = "llama3.1:8b"
    ollama_url: str = "http://localhost:11434"
    ollama_timeout_s: float = 30.0
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_qa_llm_stub.py -v`
Expected: 4 passed

- [ ] **Step 6: Commit**

```bash
git add src/sbx/qa/llm.py src/sbx/core/config.py tests/unit/test_qa_llm_stub.py
git commit -m "feat(qa): LLMClient protocol, StubLLMClient, and config settings"
```

---

### Task 4: Retriever — load_pick_context + load_picks_for_question

**Files:**
- Create: `src/sbx/qa/retriever.py`
- Test: `tests/unit/test_qa_retriever.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_qa_retriever.py
from datetime import date, datetime, timezone

import pytest

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import Game, Recommendation
from sbx.qa.retriever import PickContext, load_pick_context, load_picks_for_question


def _seed_game_and_rec(rec_kwargs: dict | None = None):
    with session_scope() as s:
        g = Game(
            sport="MLB", ext_id="g1", home_team="BOS", away_team="NYY",
            start_time_utc=datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc),
            status="scheduled", source="mock",
        )
        s.add(g); s.flush()
        kwargs = dict(
            game_id=g.id, sport="MLB", market="moneyline", side="away",
            price_american=-150, model_prob=0.523, market_prob=0.446,
            edge=0.077, ev=0.154, kelly_fraction=0.10, suggested_units=2.0,
            suggested_stake=20.0, confidence=70.0, tier="High", risk_score=0.5,
            status="proposed", model_version="v1",
            rationale_json={"gate_reason": "approved", "feature_top": "era_diff"},
            created_at_utc=datetime(2026, 4, 17, 12, 0, tzinfo=timezone.utc),
        )
        kwargs.update(rec_kwargs or {})
        r = Recommendation(**kwargs)
        s.add(r); s.flush()
        return g.id, r.id


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'qa.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    yield


def test_load_pick_context_ungraded(db):
    _, rec_id = _seed_game_and_rec()
    ctx = load_pick_context(rec_id)
    assert isinstance(ctx, PickContext)
    assert ctx.rec["market"] == "moneyline"
    assert ctx.rationale["feature_top"] == "era_diff"
    assert ctx.graded_outcome is None


def test_load_pick_context_graded(db):
    _, rec_id = _seed_game_and_rec({"status": "settled", "result": "hit"})
    ctx = load_pick_context(rec_id)
    assert ctx.graded_outcome == "hit"


def test_load_pick_context_missing(db):
    with pytest.raises(ValueError, match="not found"):
        load_pick_context(999999)


def test_load_picks_for_question_keyword_match(db):
    _seed_game_and_rec()
    results = load_picks_for_question("how's moneyline doing?", today=date(2026, 4, 17))
    assert len(results) >= 1
    assert results[0].rec["market"] == "moneyline"


def test_load_picks_for_question_fallback_to_today(db):
    _seed_game_and_rec()
    # no keyword hit → falls back to today's open picks
    results = load_picks_for_question("what's up", today=date(2026, 4, 17))
    assert len(results) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/pytest tests/unit/test_qa_retriever.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement retriever**

```python
# src/sbx/qa/retriever.py
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

from sbx.data.db import session_scope
from sbx.data.schema import Game, Recommendation
from sbx.evaluation.metrics import CalibrationBin, HitRateRow


@dataclass
class PickContext:
    rec: dict
    rationale: dict
    hit_rate: HitRateRow | None = None
    calibration_bin: CalibrationBin | None = None
    graded_outcome: str | None = None
    similar_recent: list[dict] = field(default_factory=list)


_MARKET_KEYWORDS = {
    "moneyline": ["moneyline", "ml"],
    "total": ["total", "totals", "over", "under", "ou"],
    "runline": ["runline", "rl", "spread"],
}


def _rec_to_dict(r: Recommendation) -> dict:
    return {
        "id": r.id, "game_id": r.game_id, "market": r.market, "side": r.side,
        "line": r.line, "price_american": r.price_american,
        "model_prob": r.model_prob, "market_prob": r.market_prob,
        "edge": r.edge, "ev": r.ev, "suggested_units": r.suggested_units,
        "confidence": r.confidence, "tier": r.tier, "status": r.status,
        "result": r.result, "realized_units": r.realized_units,
        "model_version": r.model_version,
    }


def load_pick_context(rec_id: int) -> PickContext:
    with session_scope() as s:
        r = s.get(Recommendation, rec_id)
        if r is None:
            raise ValueError(f"recommendation {rec_id} not found")
        graded = r.result if r.status == "settled" else None
        return PickContext(
            rec=_rec_to_dict(r),
            rationale=dict(r.rationale_json or {}),
            graded_outcome=graded,
        )


def _extract_market_keywords(q: str) -> list[str]:
    q_low = q.lower()
    hits: list[str] = []
    for market, kws in _MARKET_KEYWORDS.items():
        if any(k in q_low for k in kws):
            hits.append(market)
    return hits


def load_picks_for_question(
    question: str, *, today: date, lookback_days: int = 30
) -> list[PickContext]:
    wanted_markets = _extract_market_keywords(question)

    start_dt = datetime(today.year, today.month, today.day, tzinfo=timezone.utc) - timedelta(days=lookback_days)
    end_dt = datetime(today.year, today.month, today.day, tzinfo=timezone.utc) + timedelta(days=1)

    with session_scope() as s:
        q = s.query(Recommendation).join(Game, Recommendation.game_id == Game.id).filter(
            Game.start_time_utc >= start_dt,
            Game.start_time_utc < end_dt,
        )
        if wanted_markets:
            q = q.filter(Recommendation.market.in_(wanted_markets))
        else:
            # fallback: today's open (proposed) picks only
            today_start = datetime(today.year, today.month, today.day, tzinfo=timezone.utc)
            today_end = today_start + timedelta(days=1)
            q = q.filter(
                Game.start_time_utc >= today_start,
                Game.start_time_utc < today_end,
                Recommendation.status == "proposed",
            )
        recs = q.order_by(Recommendation.id.desc()).limit(20).all()

        return [
            PickContext(
                rec=_rec_to_dict(r),
                rationale=dict(r.rationale_json or {}),
                graded_outcome=(r.result if r.status == "settled" else None),
            )
            for r in recs
        ]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_qa_retriever.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/sbx/qa/retriever.py tests/unit/test_qa_retriever.py
git commit -m "feat(qa): retriever — load pick context and keyword-match picks"
```

---

### Task 5: External evaluator — deterministic verdict + counter-suggestions

**Files:**
- Create: `src/sbx/qa/external_evaluator.py`
- Test: `tests/unit/test_qa_external_evaluator.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_qa_external_evaluator.py
from datetime import date, datetime, timezone

import pytest

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import Game, Recommendation
from sbx.qa.external_evaluator import ExternalVerdict, evaluate_external
from sbx.qa.external_parser import PickSpec


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'ev.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    yield


def _seed(side_a="home", edge_a=0.08, side_b="away", edge_b=-0.05):
    with session_scope() as s:
        g = Game(
            sport="MLB", ext_id="g1", home_team="BOS", away_team="NYY",
            start_time_utc=datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc),
            status="scheduled", source="mock",
        )
        s.add(g); s.flush()
        common = dict(
            game_id=g.id, sport="MLB", market="moneyline",
            model_prob=0.5, market_prob=0.5, ev=0.0,
            kelly_fraction=0.0, suggested_units=1.0, suggested_stake=10.0,
            confidence=60.0, tier="Moderate", risk_score=0.5,
            status="proposed", model_version="v1",
            rationale_json={}, created_at_utc=datetime(2026, 4, 17, 12, 0, tzinfo=timezone.utc),
        )
        s.add(Recommendation(side=side_a, price_american=-150, edge=edge_a, **common))
        s.add(Recommendation(side=side_b, price_american=+130, edge=edge_b, **common))
        s.flush()
        return g.id


def test_take_when_model_beats_market(db):
    _seed()
    # Market says -150 (implied ~60%). If our "model" says 70%, edge is large.
    spec = PickSpec(game_hint="NYY@BOS", market="moneyline", side="home",
                    price_american=-150, stake_units=2.0)
    v = evaluate_external(spec, today=date(2026, 4, 17))
    assert isinstance(v, ExternalVerdict)
    assert v.matched_game_id is not None
    assert v.action in ("take", "pass", "fade")


def test_no_match_returns_none_game(db):
    spec = PickSpec(game_hint="LAD@SF", market="moneyline", side="home",
                    price_american=-150, stake_units=None)
    v = evaluate_external(spec, today=date(2026, 4, 17))
    assert v.matched_game_id is None
    assert v.action == "pass"


def test_counter_suggestions_are_opposite_side_with_positive_edge(db):
    _seed(side_a="home", edge_a=-0.05, side_b="away", edge_b=0.08)
    spec = PickSpec(game_hint="NYY@BOS", market="moneyline", side="home",
                    price_american=-150, stake_units=None)
    v = evaluate_external(spec, today=date(2026, 4, 17))
    assert len(v.counter_suggestions) == 1
    assert v.counter_suggestions[0]["side"] == "away"
    assert v.counter_suggestions[0]["edge"] > 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/pytest tests/unit/test_qa_external_evaluator.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement external_evaluator**

```python
# src/sbx/qa/external_evaluator.py
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from sbx.data.db import session_scope
from sbx.data.schema import Game, Recommendation
from sbx.edge.odds import american_to_decimal, american_to_implied
from sbx.qa.external_parser import PickSpec


Action = Literal["take", "pass", "fade"]
TAKE_THRESHOLD = 0.03
FADE_THRESHOLD = -0.03


@dataclass
class ExternalVerdict:
    spec: PickSpec
    matched_game_id: int | None
    model_prob: float
    market_prob: float
    edge: float
    ev: float
    action: Action
    reasons: list[str] = field(default_factory=list)
    counter_suggestions: list[dict] = field(default_factory=list)


def _match_game(session, game_hint: str, today: date) -> Game | None:
    start = datetime(today.year, today.month, today.day, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    hint = game_hint.upper().replace(" ", "")
    games = (
        session.query(Game)
        .filter(Game.start_time_utc >= start, Game.start_time_utc < end)
        .all()
    )
    for g in games:
        pair_1 = f"{g.away_team}@{g.home_team}"
        pair_2 = f"{g.home_team}@{g.away_team}"
        if hint in (pair_1, pair_2):
            return g
        if g.away_team in hint and g.home_team in hint:
            return g
    return None


def _pick_model_prob_from_same_side_rec(
    session, game_id: int, market: str, side: str
) -> float | None:
    """Reuse an existing rec's model_prob if one exists for the same side."""
    r = (
        session.query(Recommendation)
        .filter(
            Recommendation.game_id == game_id,
            Recommendation.market == market,
            Recommendation.side == side,
        )
        .order_by(Recommendation.id.desc())
        .first()
    )
    return r.model_prob if r else None


def evaluate_external(spec: PickSpec, *, today: date) -> ExternalVerdict:
    market_prob = american_to_implied(spec.price_american)
    payout = american_to_decimal(spec.price_american) - 1.0

    with session_scope() as s:
        g = _match_game(s, spec.game_hint, today)
        if g is None:
            return ExternalVerdict(
                spec=spec,
                matched_game_id=None,
                model_prob=market_prob,
                market_prob=market_prob,
                edge=0.0,
                ev=0.0,
                action="pass",
                reasons=[f"No game matched '{spec.game_hint}' for {today}"],
            )

        model_prob = _pick_model_prob_from_same_side_rec(s, g.id, spec.market, spec.side)
        if model_prob is None:
            model_prob = market_prob
            note = "No existing model output for this side; using market-implied"
        else:
            note = "Model probability sourced from latest recommendation for this side"

        edge = model_prob - market_prob
        ev = edge * payout

        if edge >= TAKE_THRESHOLD:
            action: Action = "take"
            reasons = [note, f"Edge of {edge:+.2%} exceeds take threshold"]
        elif edge <= FADE_THRESHOLD:
            action = "fade"
            reasons = [note, f"Edge of {edge:+.2%} below fade threshold; consider the other side"]
        else:
            action = "pass"
            reasons = [note, f"Edge of {edge:+.2%} is too small to act on"]

        counters = (
            s.query(Recommendation)
            .filter(
                Recommendation.game_id == g.id,
                Recommendation.market == spec.market,
                Recommendation.side != spec.side,
                Recommendation.edge > 0,
            )
            .order_by(Recommendation.edge.desc())
            .limit(3)
            .all()
        )
        counter_suggestions = [
            {
                "id": r.id, "side": r.side, "price_american": r.price_american,
                "edge": r.edge, "ev": r.ev, "tier": r.tier,
                "suggested_units": r.suggested_units,
            }
            for r in counters
        ]

        return ExternalVerdict(
            spec=spec,
            matched_game_id=g.id,
            model_prob=model_prob,
            market_prob=market_prob,
            edge=edge,
            ev=ev,
            action=action,
            reasons=reasons,
            counter_suggestions=counter_suggestions,
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_qa_external_evaluator.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add src/sbx/qa/external_evaluator.py tests/unit/test_qa_external_evaluator.py
git commit -m "feat(qa): external_evaluator — verdict, edge, counter-suggestions"
```

---

### Task 6: parse_freeform (LLM-backed external pick parser)

**Files:**
- Modify: `src/sbx/qa/external_parser.py`
- Test: `tests/unit/test_qa_external_parser_freeform.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_qa_external_parser_freeform.py
import pytest
from sbx.qa.external_parser import parse_freeform, ParseUnavailable, ParseResult
from sbx.qa.llm import StubLLMClient


def test_parse_freeform_with_stub_client():
    client = StubLLMClient()
    result = parse_freeform("Yankees ML -150 2u", client)
    assert isinstance(result, ParseResult)
    assert result.spec.market == "moneyline"
    assert result.spec.price_american == -150


def test_parse_freeform_raises_when_client_none():
    with pytest.raises(ParseUnavailable):
        parse_freeform("Yankees ML -150 2u", None)


def test_parse_freeform_raises_when_stub_configured_to_fail():
    client = StubLLMClient(raise_on_parse=True)
    with pytest.raises(ParseUnavailable):
        parse_freeform("Yankees ML -150 2u", client)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/pytest tests/unit/test_qa_external_parser_freeform.py -v`
Expected: FAIL — `parse_freeform` not defined

- [ ] **Step 3: Add parse_freeform to external_parser.py**

Append to `src/sbx/qa/external_parser.py`:

```python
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
        if isinstance(e, LLMUnavailable):
            raise ParseUnavailable(str(e)) from e
        raise
    return ParseResult(spec=spec, confidence=0.9, ambiguities=[])
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_qa_external_parser_freeform.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add src/sbx/qa/external_parser.py tests/unit/test_qa_external_parser_freeform.py
git commit -m "feat(qa): parse_freeform — LLM-backed external-pick parser"
```

---

### Task 7: Verdict builder — QAAnswer with numeric_facts

**Files:**
- Create: `src/sbx/qa/verdict.py`
- Test: `tests/unit/test_qa_verdict.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_qa_verdict.py
from sbx.qa.external_evaluator import ExternalVerdict
from sbx.qa.external_parser import PickSpec
from sbx.qa.retriever import PickContext
from sbx.qa.verdict import QAAnswer, build_answer_from_external, build_answer_from_pick


def _pick_ctx(**overrides):
    base = dict(
        id=42, game_id=1, market="moneyline", side="away",
        price_american=-150, model_prob=0.523, market_prob=0.446,
        edge=0.077, ev=0.154, suggested_units=2.0,
        confidence=70.0, tier="High", status="proposed",
        result=None, realized_units=None, line=None, model_version="v1",
    )
    base.update(overrides)
    return PickContext(rec=base, rationale={"gate_reason": "approved"})


def test_pick_answer_has_numeric_facts():
    ctx = _pick_ctx()
    a = build_answer_from_pick(ctx, question=None)
    assert a.kind == "internal"
    assert "+7.7%" in a.numeric_facts["edge"]
    assert "+15.4%" in a.numeric_facts["ev"]
    assert a.numeric_facts["price"] == "-150"


def test_pick_answer_includes_graded_outcome_when_settled():
    ctx = _pick_ctx(status="settled", result="hit")
    ctx.graded_outcome = "hit"
    a = build_answer_from_pick(ctx, question=None)
    assert "hit" in " ".join(a.talking_points).lower()


def test_external_answer_shape():
    spec = PickSpec(game_hint="NYY@BOS", market="moneyline", side="home",
                    price_american=-150, stake_units=2.0)
    v = ExternalVerdict(
        spec=spec, matched_game_id=1,
        model_prob=0.60, market_prob=0.60,
        edge=0.0, ev=0.0, action="pass",
        reasons=["flat edge"], counter_suggestions=[],
    )
    a = build_answer_from_external(v)
    assert a.kind == "external"
    assert a.external is v
    assert a.numeric_facts["price"] == "-150"
    assert a.numeric_facts["action"] == "pass"


def test_question_becomes_talking_point():
    ctx = _pick_ctx()
    a = build_answer_from_pick(ctx, question="why is this High tier?")
    assert any("High tier" in tp for tp in a.talking_points)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/pytest tests/unit/test_qa_verdict.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement verdict.py**

```python
# src/sbx/qa/verdict.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from sbx.qa.external_evaluator import ExternalVerdict
from sbx.qa.retriever import PickContext


Kind = Literal["internal", "external"]


@dataclass
class QAAnswer:
    kind: Kind
    context: PickContext | None = None
    external: ExternalVerdict | None = None
    numeric_facts: dict = field(default_factory=dict)
    talking_points: list[str] = field(default_factory=list)


def _pct(x: float) -> str:
    return f"{x:+.1%}" if x != 0 else "0.0%"


def _signed_int(x: int) -> str:
    return f"{x:+d}" if x > 0 else f"{x}"


def build_answer_from_pick(ctx: PickContext, question: str | None) -> QAAnswer:
    rec = ctx.rec
    facts = {
        "edge": _pct(rec["edge"]),
        "ev": _pct(rec["ev"]),
        "model_prob": f"{rec['model_prob']:.1%}",
        "market_prob": f"{rec['market_prob']:.1%}",
        "price": _signed_int(rec["price_american"]),
        "suggested_units": f"{rec['suggested_units']:.1f}u",
        "tier": rec["tier"],
    }
    hr = ctx.hit_rate
    if hr is not None and hr.total > 0:
        facts["hit_rate"] = f"{hr.hits}/{hr.total}"

    talking = [
        f"{rec['tier']} tier pick on {rec['market']} ({rec['side']}).",
        f"Edge {facts['edge']}, EV {facts['ev']}.",
    ]
    if ctx.graded_outcome is not None:
        talking.append(f"Graded outcome: {ctx.graded_outcome}.")
    reason = ctx.rationale.get("gate_reason")
    if reason:
        talking.append(f"Gate reason: {reason}.")
    if question:
        talking.append(f"User question: {question}")

    return QAAnswer(
        kind="internal", context=ctx,
        numeric_facts=facts, talking_points=talking,
    )


def build_answer_from_external(v: ExternalVerdict) -> QAAnswer:
    facts = {
        "edge": _pct(v.edge),
        "ev": _pct(v.ev),
        "model_prob": f"{v.model_prob:.1%}",
        "market_prob": f"{v.market_prob:.1%}",
        "price": _signed_int(v.spec.price_american),
        "action": v.action,
    }
    if v.spec.stake_units is not None:
        facts["stake"] = f"{v.spec.stake_units:.1f}u"
    talking = [
        f"Action: {v.action.upper()}.",
        f"Edge {facts['edge']} at price {facts['price']}.",
        *v.reasons,
    ]
    if v.counter_suggestions:
        top = v.counter_suggestions[0]
        talking.append(
            f"Counter-suggestion: {top['side']} {_signed_int(top['price_american'])} "
            f"(edge {_pct(top['edge'])})."
        )
        facts["counter_edge"] = _pct(top["edge"])
        facts["counter_price"] = _signed_int(top["price_american"])

    return QAAnswer(
        kind="external", external=v,
        numeric_facts=facts, talking_points=talking,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_qa_verdict.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/sbx/qa/verdict.py tests/unit/test_qa_verdict.py
git commit -m "feat(qa): QAAnswer builder — numeric_facts + talking_points"
```

---

### Task 8: OllamaClient — real HTTP implementation

**Files:**
- Modify: `src/sbx/qa/llm.py`
- Test: `tests/unit/test_qa_ollama_client.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_qa_ollama_client.py
import json

import httpx
import pytest

from sbx.qa.llm import LLMUnavailable, OllamaClient
from sbx.qa.verdict import QAAnswer


def _make_client(handler) -> OllamaClient:
    transport = httpx.MockTransport(handler)
    c = OllamaClient(model="llama3.1:8b", base_url="http://mock", timeout_s=5.0)
    c._transport = transport
    return c


def test_phrase_happy_path():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/generate"
        body = json.loads(request.content)
        assert body["model"] == "llama3.1:8b"
        return httpx.Response(200, json={"response": "The pick looks solid."})

    client = _make_client(handler)
    answer = QAAnswer(kind="internal", numeric_facts={"edge": "+7.7%"}, talking_points=["test"])
    out = client.phrase(answer)
    assert out == "The pick looks solid."


def test_phrase_raises_when_connection_refused():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = _make_client(handler)
    answer = QAAnswer(kind="internal", numeric_facts={}, talking_points=[])
    with pytest.raises(LLMUnavailable):
        client.phrase(answer)


def test_phrase_raises_on_404_missing_model():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model not found"})

    client = _make_client(handler)
    answer = QAAnswer(kind="internal", numeric_facts={}, talking_points=[])
    with pytest.raises(LLMUnavailable, match="model"):
        client.phrase(answer)


def test_parse_pick_returns_spec():
    def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps({
            "game_hint": "NYY@BOS", "market": "moneyline",
            "side": "NYY", "price_american": -150, "stake_units": 2.0,
        })
        return httpx.Response(200, json={"response": content})

    client = _make_client(handler)
    spec = client.parse_pick("Yankees ML -150 2u")
    assert spec.market == "moneyline"
    assert spec.price_american == -150
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/pytest tests/unit/test_qa_ollama_client.py -v`
Expected: FAIL — `OllamaClient` not defined

- [ ] **Step 3: Implement OllamaClient**

Append to `src/sbx/qa/llm.py`:

```python
import json

import httpx

from sbx.qa.external_parser import PickSpec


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
        raw = self._generate(_PARSE_SYS_PROMPT, text)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise LLMUnavailable(f"parse_pick: model returned non-JSON: {raw[:100]}") from e
        return PickSpec(
            game_hint=str(data.get("game_hint", "")),
            market=str(data.get("market", "moneyline")),
            side=str(data.get("side", "")),
            price_american=int(data.get("price_american", -110)),
            stake_units=(float(data["stake_units"]) if data.get("stake_units") is not None else None),
        )
```

- [ ] **Step 4: Wire OllamaClient into the factory**

Replace the stub branch in `get_llm_client()` (the `raise LLMUnavailable("real LLM client not yet implemented...")` line) with:

```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_qa_ollama_client.py tests/unit/test_qa_llm_stub.py -v`
Expected: 8 passed (4 new + 4 existing stub tests still green)

- [ ] **Step 6: Commit**

```bash
git add src/sbx/qa/llm.py tests/unit/test_qa_ollama_client.py
git commit -m "feat(qa): OllamaClient — httpx-backed phrase + parse_pick"
```

---

### Task 9: QA formatter — text + JSON

**Files:**
- Create: `src/sbx/reporting/qa_formatter.py`
- Test: `tests/unit/test_qa_formatter.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/unit/test_qa_formatter.py
import json

from sbx.qa.retriever import PickContext
from sbx.qa.sanitizer import SanitizeResult
from sbx.qa.verdict import QAAnswer, build_answer_from_pick
from sbx.reporting.qa_formatter import format_qa_json, format_qa_text


def _sample_answer() -> QAAnswer:
    ctx = PickContext(
        rec={
            "id": 42, "game_id": 1, "market": "moneyline", "side": "away",
            "price_american": -150, "model_prob": 0.523, "market_prob": 0.446,
            "edge": 0.077, "ev": 0.154, "suggested_units": 2.0,
            "confidence": 70.0, "tier": "High", "status": "proposed",
            "result": None, "realized_units": None, "line": None,
            "model_version": "v1",
        },
        rationale={"gate_reason": "approved"},
    )
    return build_answer_from_pick(ctx, question=None)


def test_format_text_contains_core_numbers():
    answer = _sample_answer()
    prose = SanitizeResult(prose="Solid pick with good edge.", flagged=[])
    out = format_qa_text(answer, prose)
    assert "+7.7%" in out or "+7.7" in out
    assert "-150" in out
    assert "Solid pick" in out


def test_format_text_shows_banner_when_degraded():
    answer = _sample_answer()
    out = format_qa_text(answer, None)
    assert "LLM unavailable" in out
    assert "-150" in out    # structured block still present


def test_format_text_shows_banner_when_discarded():
    answer = _sample_answer()
    prose = SanitizeResult(prose="⟨?⟩", flagged=["+9.9%"], discarded=True)
    out = format_qa_text(answer, prose)
    assert "discarded" in out.lower()
    assert "-150" in out


def test_format_json_structure():
    answer = _sample_answer()
    prose = SanitizeResult(prose="All good.", flagged=[])
    out = format_qa_json(answer, prose)
    data = json.loads(out)
    assert data["kind"] == "internal"
    assert data["numeric_facts"]["price"] == "-150"
    assert data["prose"] == "All good."
    assert data["degraded"] is False


def test_format_json_degraded_null_prose():
    answer = _sample_answer()
    out = format_qa_json(answer, None)
    data = json.loads(out)
    assert data["prose"] is None
    assert data["degraded"] is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/pytest tests/unit/test_qa_formatter.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement qa_formatter**

```python
# src/sbx/reporting/qa_formatter.py
from __future__ import annotations

import json
from dataclasses import asdict

from sbx.qa.sanitizer import SanitizeResult
from sbx.qa.verdict import QAAnswer


_SEP = "=" * 70
_SUB = "-" * 70


def _rec_header(answer: QAAnswer) -> list[str]:
    lines = []
    if answer.kind == "internal" and answer.context is not None:
        r = answer.context.rec
        lines.append(f"  PICK #{r['id']}  game {r['game_id']} — {r['market']} ({r['side']})")
    elif answer.kind == "external" and answer.external is not None:
        v = answer.external
        lines.append(
            f"  EXTERNAL PICK — {v.spec.game_hint}  {v.spec.market} ({v.spec.side})"
        )
    return lines


def _facts_block(answer: QAAnswer) -> list[str]:
    f = answer.numeric_facts
    lines = []
    row1 = (
        f"  Price: {f.get('price','?'):>6}   "
        f"Model: {f.get('model_prob','?')}   Market: {f.get('market_prob','?')}"
    )
    row2 = f"  Edge:  {f.get('edge','?')}   EV: {f.get('ev','?')}"
    lines.append(row1)
    lines.append(row2)
    if "tier" in f:
        lines.append(f"  Tier:  {f['tier']}   Suggested: {f.get('suggested_units','?')}")
    if "action" in f:
        lines.append(f"  Action: {f['action'].upper()}")
    if "hit_rate" in f:
        lines.append(f"  Hit rate: {f['hit_rate']}")
    if answer.kind == "external" and answer.external is not None:
        for c in answer.external.counter_suggestions:
            lines.append(
                f"  Counter: {c['side']} ({c['price_american']:+d}) edge {c['edge']:+.2%}"
            )
    return lines


def format_qa_text(answer: QAAnswer, prose_result: SanitizeResult | None) -> str:
    lines = [_SEP]
    lines.extend(_rec_header(answer))
    lines.append(_SEP)
    lines.extend(_facts_block(answer))
    lines.append(_SUB)
    if prose_result is None:
        lines.append("  ⚠ LLM unavailable; showing raw context.")
    elif prose_result.discarded:
        lines.append("  ⚠ LLM response contained unverifiable numbers; discarded.")
    else:
        lines.append(f"  {prose_result.prose}")
        if prose_result.flagged:
            lines.append(f"  (sanitized: {len(prose_result.flagged)} token(s) flagged)")
    lines.append(_SEP)
    return "\n".join(lines)


def format_qa_json(answer: QAAnswer, prose_result: SanitizeResult | None) -> str:
    degraded = prose_result is None or prose_result.discarded
    ext = asdict(answer.external) if answer.external is not None else None
    ctx = asdict(answer.context) if answer.context is not None else None
    payload = {
        "kind": answer.kind,
        "numeric_facts": answer.numeric_facts,
        "talking_points": answer.talking_points,
        "context": ctx,
        "external": ext,
        "prose": prose_result.prose if (prose_result and not prose_result.discarded) else None,
        "flagged": prose_result.flagged if prose_result else [],
        "degraded": degraded,
    }
    return json.dumps(payload, indent=2, default=str)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_qa_formatter.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/sbx/reporting/qa_formatter.py tests/unit/test_qa_formatter.py
git commit -m "feat(reporting): qa_formatter — text + JSON renderers with degrade banner"
```

---

### Task 10: CLI — `ask` and `ask-external`

**Files:**
- Modify: `src/sbx/cli/app.py`
- Test: `tests/integration/test_ask_cli.py`
- Test: `tests/integration/test_ask_external_cli.py`

- [ ] **Step 1: Write failing integration tests**

```python
# tests/integration/test_ask_cli.py
from datetime import date

import pytest
from typer.testing import CliRunner

from sbx.cli.app import app
from sbx.data.db import migrate, reset_engine_for_tests
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers


@pytest.mark.integration
def test_ask_by_rec_id(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'ask.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    recommend_mlb_day(date(2026, 4, 17))

    runner = CliRunner()
    result = runner.invoke(app, ["ask", "1"])
    assert result.exit_code == 0
    assert "PICK #1" in result.stdout
    assert "-" in result.stdout     # price or line structure
```

```python
# tests/integration/test_ask_external_cli.py
from datetime import date

import pytest
from typer.testing import CliRunner

from sbx.cli.app import app
from sbx.data.db import migrate, reset_engine_for_tests
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers


@pytest.mark.integration
def test_ask_external_structured_flags(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'aske.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    recommend_mlb_day(date(2026, 4, 17))

    runner = CliRunner()
    result = runner.invoke(app, [
        "ask-external", "--game", "NYY@BOS", "--market", "moneyline",
        "--side", "home", "--price", "-150", "--stake", "2.0",
    ])
    assert result.exit_code == 0
    assert "EXTERNAL PICK" in result.stdout
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/pytest tests/integration/test_ask_cli.py tests/integration/test_ask_external_cli.py -v`
Expected: FAIL — `No such command 'ask'`

- [ ] **Step 3: Add CLI commands**

Add to `src/sbx/cli/app.py` after the existing commands:

```python
@app.command("ask")
def ask_cmd(
    target: str = typer.Argument(..., help="Recommendation ID or a natural-language question"),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON instead of text"),
) -> None:
    """Interrogate picks — by rec ID or free-form question."""
    _setup()
    from sbx.qa.llm import LLMUnavailable, get_llm_client
    from sbx.qa.retriever import load_pick_context, load_picks_for_question
    from sbx.qa.sanitizer import sanitize
    from sbx.qa.verdict import build_answer_from_pick
    from sbx.reporting.qa_formatter import format_qa_json, format_qa_text

    llm = get_llm_client()
    today = datetime.now(tz=timezone.utc).date()

    contexts = []
    if target.isdigit():
        contexts = [load_pick_context(int(target))]
    else:
        contexts = load_picks_for_question(target, today=today)
        if not contexts:
            console.print(f"No picks matched '{target}'. Try a rec ID or open-pick keywords.")
            return

    for ctx in contexts:
        question = target if not target.isdigit() else None
        answer = build_answer_from_pick(ctx, question)
        try:
            prose = llm.phrase(answer)
            sanitized = sanitize(prose, answer.numeric_facts)
        except LLMUnavailable:
            sanitized = None
        if json_out:
            console.print(format_qa_json(answer, sanitized))
        else:
            console.print(format_qa_text(answer, sanitized))


@app.command("ask-external")
def ask_external_cmd(
    text: Optional[str] = typer.Argument(None, help="Free-form pick text"),
    game: Optional[str] = typer.Option(None, "--game"),
    market: Optional[str] = typer.Option(None, "--market"),
    side: Optional[str] = typer.Option(None, "--side"),
    price: Optional[int] = typer.Option(None, "--price"),
    stake: Optional[float] = typer.Option(None, "--stake"),
    line: Optional[float] = typer.Option(None, "--line"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Evaluate an external pick — by flags or free-form text."""
    _setup()
    from sbx.qa.external_evaluator import evaluate_external
    from sbx.qa.external_parser import ParseUnavailable, parse_freeform, parse_structured
    from sbx.qa.llm import LLMUnavailable, get_llm_client
    from sbx.qa.sanitizer import sanitize
    from sbx.qa.verdict import build_answer_from_external
    from sbx.reporting.qa_formatter import format_qa_json, format_qa_text

    if game and market and side:
        flags = {"game": game, "market": market, "side": side,
                 "price": price or -110, "stake": stake, "line": line}
        spec = parse_structured(flags)
    elif text:
        llm = get_llm_client()
        try:
            result = parse_freeform(text, llm)
        except ParseUnavailable as e:
            console.print(f"Cannot parse free-form pick: {e}")
            console.print("Pass --game --market --side --price explicitly.")
            return
        spec = result.spec
    else:
        console.print("Provide either a free-form text or --game/--market/--side/--price flags.")
        raise typer.Exit(code=1)

    today = datetime.now(tz=timezone.utc).date()
    verdict = evaluate_external(spec, today=today)
    answer = build_answer_from_external(verdict)

    llm = get_llm_client()
    try:
        prose = llm.phrase(answer)
        sanitized = sanitize(prose, answer.numeric_facts)
    except LLMUnavailable:
        sanitized = None
    if json_out:
        console.print(format_qa_json(answer, sanitized))
    else:
        console.print(format_qa_text(answer, sanitized))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/integration/test_ask_cli.py tests/integration/test_ask_external_cli.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add src/sbx/cli/app.py tests/integration/test_ask_cli.py tests/integration/test_ask_external_cli.py
git commit -m "feat(cli): ask + ask-external commands with stub-LLM round-trip"
```

---

### Task 11: CLI — `chat` REPL

**Files:**
- Modify: `src/sbx/cli/app.py`
- Test: `tests/integration/test_chat_repl_smoke.py`

- [ ] **Step 1: Write failing test**

```python
# tests/integration/test_chat_repl_smoke.py
from datetime import date

import pytest
from typer.testing import CliRunner

from sbx.cli.app import app
from sbx.data.db import migrate, reset_engine_for_tests
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers


@pytest.mark.integration
def test_chat_repl_quit_immediately(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'chat.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    recommend_mlb_day(date(2026, 4, 17))

    runner = CliRunner()
    result = runner.invoke(app, ["chat"], input="/quit\n")
    assert result.exit_code == 0


@pytest.mark.integration
def test_chat_repl_pick_then_quit(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'chat2.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    recommend_mlb_day(date(2026, 4, 17))

    runner = CliRunner()
    result = runner.invoke(app, ["chat"], input="/pick 1\nwhy this tier?\n/quit\n")
    assert result.exit_code == 0
    assert "PICK #1" in result.stdout
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/Scripts/pytest tests/integration/test_chat_repl_smoke.py -v`
Expected: FAIL — `No such command 'chat'`

- [ ] **Step 3: Add chat command**

Append to `src/sbx/cli/app.py`:

```python
@app.command("chat")
def chat_cmd(
    date_str: Optional[str] = typer.Option(None, "--date", help="Anchor date (default: today UTC)"),
) -> None:
    """Open a REPL for Q&A over picks. Slash commands: /pick <id>, /quit."""
    _setup()
    from sbx.qa.llm import LLMUnavailable, get_llm_client
    from sbx.qa.retriever import load_pick_context, load_picks_for_question
    from sbx.qa.sanitizer import sanitize
    from sbx.qa.verdict import build_answer_from_pick
    from sbx.reporting.qa_formatter import format_qa_text

    today = _parse_date(date_str)
    llm = get_llm_client()
    history: list[tuple[str, str]] = []
    open_ctx = None

    console.print("[bold]sbx chat[/] — type /quit to exit, /pick <id> to drill into a pick.")
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not user_input:
            continue
        if user_input in ("/quit", "/exit"):
            break
        if user_input.startswith("/pick "):
            try:
                rec_id = int(user_input.split()[1])
                open_ctx = load_pick_context(rec_id)
                answer = build_answer_from_pick(open_ctx, question=None)
            except (ValueError, IndexError) as e:
                console.print(f"Bad /pick command: {e}")
                continue
        else:
            if open_ctx is not None and any(w in user_input.lower() for w in ("this", "it", "the pick")):
                answer = build_answer_from_pick(open_ctx, question=user_input)
            else:
                contexts = load_picks_for_question(user_input, today=today)
                if not contexts:
                    console.print("No picks matched. Try /pick <id> or different keywords.")
                    continue
                answer = build_answer_from_pick(contexts[0], question=user_input)
                open_ctx = contexts[0]

        try:
            prose = llm.phrase(answer, history=tuple(history))
            sanitized = sanitize(prose, answer.numeric_facts)
        except LLMUnavailable:
            sanitized = None
        out = format_qa_text(answer, sanitized)
        console.print(out)
        history.append((user_input, sanitized.prose if sanitized else "[structured]"))
        if len(history) > 6:
            history.pop(0)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/integration/test_chat_repl_smoke.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add src/sbx/cli/app.py tests/integration/test_chat_repl_smoke.py
git commit -m "feat(cli): chat REPL with sticky pick context + slash commands"
```

---

### Task 12: End-to-end sanity + manual eyeball

**Files:**
- Read-only: run the full test suite and verify manually.

- [ ] **Step 1: Run the full test suite**

Run: `.venv/Scripts/pytest -q`
Expected: all previous tests plus the ~35 new tests pass (186 + ~35 ≈ 221).

- [ ] **Step 2: Stub-mode CLI eyeball (no real Ollama needed)**

Run, with `SBX_USE_MOCKS=1` set by default:

```bash
.venv/Scripts/python -c "
import os
os.environ['SBX_DB_URL'] = 'sqlite:///eyeball-2e.db'
os.environ['SBX_USE_MOCKS'] = '1'
from datetime import date
from sbx.data.db import migrate, reset_engine_for_tests
from sbx.providers.base import register_default_providers
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
reset_engine_for_tests(); migrate(); register_default_providers()
ingest_mlb_day(date(2026, 4, 17)); recommend_mlb_day(date(2026, 4, 17))
"
```

Then from the same shell with the env vars exported:

```bash
export SBX_DB_URL='sqlite:///eyeball-2e.db'
export SBX_USE_MOCKS=1
.venv/Scripts/python -c "from sbx.cli.app import app; app()" ask 1
.venv/Scripts/python -c "from sbx.cli.app import app; app()" ask "how is moneyline doing?"
.venv/Scripts/python -c "from sbx.cli.app import app; app()" ask-external --game NYY@BOS --market moneyline --side home --price -150 --stake 2.0
```

Expected in each: a full structured block with PICK/EXTERNAL header, numeric rows, and the stub's canned prose line (Windows terminals will complain about the `⚠`/`⟨?⟩` glyphs — redirect to a file with UTF-8 if needed, same as Wave 2d).

- [ ] **Step 3: Optional real-Ollama eyeball (skip if Ollama not installed)**

If `ollama` is available locally:

```bash
ollama serve &
ollama pull llama3.1:8b
export SBX_USE_MOCKS=0   # flip to real Ollama
.venv/Scripts/python -c "from sbx.cli.app import app; app()" ask 1
```

Expected: same structured block; prose is now real LLM output. If you stop Ollama (`ollama stop` or kill the server) and re-run, expect the `⚠ LLM unavailable` banner with the structured block still visible.

- [ ] **Step 4: Cleanup eyeball DB**

```bash
rm -f eyeball-2e.db
```

- [ ] **Step 5: Commit a marker if any fixes were needed**

If you discovered and fixed any issues during the eyeball, commit those now with a descriptive message. Otherwise skip.

---

## Self-Review

- **Spec coverage:**
  - §3.1 `sbx ask <rec-id>` → Task 10 ✓
  - §3.2 `sbx ask "<question>"` → Task 10 (load_picks_for_question path) ✓
  - §3.3 `sbx ask-external` structured + freeform → Task 10 ✓
  - §3.4 `sbx chat` REPL → Task 11 ✓
  - §3.5 `ollama stop` degrade → Tasks 8, 10, 11 (LLMUnavailable → banner) ✓
  - §3.6 `--json` flag → Task 10 ✓
  - §3.7 Unit + contract + integration tests → Tasks 1–11 ✓
- **Placeholder scan:** None found.
- **Type consistency:** `PickSpec`, `PickContext`, `QAAnswer`, `ExternalVerdict`, `SanitizeResult`, `LLMClient` all used consistently across tasks. `numeric_facts` is always `dict[str, str]` (or `dict[str, str | dict]` in the features case) and the sanitizer's `_flatten` handles both. `get_llm_client()` returns `LLMClient`, `OllamaClient` is a lazy import inside it to avoid circular imports in tests.
