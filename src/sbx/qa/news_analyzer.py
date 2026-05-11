"""Ollama-powered news signal analyzer for UFC fighters.

Given a list of recent headlines for a fighter, asks a local LLM to
identify risk flags and produce a qualitative summary usable in
recommend rationale and `sbx ask` responses.

Falls back gracefully when Ollama is unavailable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from sbx.core.logging import get_logger
from sbx.providers.news_rss import NewsItem

log = get_logger(__name__)

_RISK_FLAGS = [
    "injury_concern",
    "weight_cut_issue",
    "training_camp_issue",
    "emotional_distraction",
    "legal_issue",
    "positive_momentum",
    "late_replacement",
    "layoff_concern",
]

_ANALYZE_SYS = """\
You are a UFC fight analyst reviewing pre-fight news headlines.
Your job is to identify risk flags for a fighter based on recent headlines.

Available risk flags (use only from this list):
- injury_concern: mentions of injury, pain, medical issue
- weight_cut_issue: mentions of weight, cutting, missing weight, scale
- training_camp_issue: reports of issues in camp, sparring accidents, coach problems
- emotional_distraction: personal life events, legal issues affecting focus
- legal_issue: arrest, criminal charges, legal trouble
- positive_momentum: career wins, championship momentum, good camp reports
- late_replacement: fighter replaced someone on short notice
- layoff_concern: long time away from competition

Respond with JSON only:
{
  "risk_flags": ["flag1", "flag2"],
  "sentiment": "positive" | "neutral" | "negative",
  "summary": "1-2 sentence qualitative note",
  "confidence": "high" | "medium" | "low"
}

If headlines are unrelated to the fighter or contain no relevant signals, return empty risk_flags and "neutral" sentiment.
"""


@dataclass
class FighterNewsSignal:
    fighter_name: str
    risk_flags: list[str] = field(default_factory=list)
    sentiment: str = "neutral"
    summary: str = ""
    confidence: str = "low"
    headlines_used: int = 0
    available: bool = True

    @property
    def has_risks(self) -> bool:
        negative_flags = {
            "injury_concern", "weight_cut_issue", "training_camp_issue",
            "emotional_distraction", "legal_issue", "late_replacement",
            "layoff_concern",
        }
        return bool(set(self.risk_flags) & negative_flags)

    def to_rationale_dict(self) -> dict:
        return {
            "risk_flags": self.risk_flags,
            "news_sentiment": self.sentiment,
            "news_summary": self.summary,
            "news_confidence": self.confidence,
            "headlines_checked": self.headlines_used,
        }


def _build_prompt(fighter_name: str, items: list[NewsItem]) -> str:
    lines = [f"Fighter: {fighter_name}", "", "Recent headlines:"]
    for i, item in enumerate(items, 1):
        pub = item.published_at.strftime("%Y-%m-%d") if item.published_at else "unknown date"
        lines.append(f"{i}. [{pub}] {item.title} — {item.source}")
        if item.snippet:
            lines.append(f"   Snippet: {item.snippet[:200]}")
    return "\n".join(lines)


def analyze_fighter_news(
    fighter_name: str,
    items: list[NewsItem],
    *,
    llm=None,
) -> FighterNewsSignal:
    """Run Ollama analysis on fetched headlines. Returns a FighterNewsSignal."""
    if not items:
        return FighterNewsSignal(
            fighter_name=fighter_name,
            summary="No recent news found.",
            available=True,
        )

    if llm is None:
        from sbx.qa.llm import get_llm_client
        llm = get_llm_client()

    prompt = _build_prompt(fighter_name, items)

    try:
        from sbx.qa.llm import LLMUnavailable, OllamaClient
        if not isinstance(llm, OllamaClient):
            # Stub/mock — return neutral signal without calling
            return FighterNewsSignal(
                fighter_name=fighter_name,
                headlines_used=len(items),
                summary="LLM unavailable — manual review recommended.",
                available=False,
            )

        raw = llm._generate(_ANALYZE_SYS, prompt)
        # Strip markdown code fences if present
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)

        flags = [f for f in (data.get("risk_flags") or []) if f in _RISK_FLAGS]
        sentiment = data.get("sentiment", "neutral")
        if sentiment not in ("positive", "neutral", "negative"):
            sentiment = "neutral"
        summary = str(data.get("summary", "")).strip()[:400]
        confidence = data.get("confidence", "low")
        if confidence not in ("high", "medium", "low"):
            confidence = "low"

        log.info(
            "ufc_news_analyzed",
            fighter=fighter_name,
            flags=flags,
            sentiment=sentiment,
            headlines=len(items),
        )
        return FighterNewsSignal(
            fighter_name=fighter_name,
            risk_flags=flags,
            sentiment=sentiment,
            summary=summary,
            confidence=confidence,
            headlines_used=len(items),
            available=True,
        )

    except Exception as e:
        log.warning("ufc_news_analyze_failed", fighter=fighter_name, error=str(e))
        return FighterNewsSignal(
            fighter_name=fighter_name,
            headlines_used=len(items),
            summary=f"Analysis failed: {e}",
            available=False,
        )


def fetch_and_analyze(fighter_name: str, *, max_items: int = 8, llm=None) -> FighterNewsSignal:
    """One-shot: fetch Google News headlines then analyze with Ollama."""
    from sbx.providers.news_rss import fetch_fighter_news
    items = fetch_fighter_news(fighter_name, max_items=max_items)
    return analyze_fighter_news(fighter_name, items, llm=llm)
