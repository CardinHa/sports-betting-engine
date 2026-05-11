"""UFCStats.com HTML scraper.

Fetches events, fight results, and fighter profiles from the free UFCStats
website (no API key required).  All pages are cached to disk with a long TTL
for historical data.

Public interface:
    scrape_completed_events()  -> list[EventStub]
    scrape_event(event_url)    -> EventDetail
    scrape_fighter(fighter_url)-> FighterProfile
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx
from bs4 import BeautifulSoup

from sbx.core.logging import get_logger
from sbx.data.cache import DiskCache

log = get_logger(__name__)

_BASE = "http://www.ufcstats.com"
_CACHE_DIR = Path("data/cache/ufcstats")
_TTL_HIST = 30 * 24 * 3600.0   # 30 days for completed events
_TTL_UPCOMING = 3600.0          # 1 hour for upcoming cards
_REQUEST_DELAY = 0.5            # be polite — 500ms between requests


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class EventStub:
    name: str
    url: str
    date: Optional[datetime]
    location: Optional[str]
    status: str  # "completed" | "upcoming"


@dataclass
class FightStub:
    url: str
    fighter_a_name: str
    fighter_b_name: str
    fighter_a_url: str
    fighter_b_url: str
    weight_class: str
    method: Optional[str]
    end_round: Optional[int]
    end_time: Optional[str]
    winner_name: Optional[str]


@dataclass
class FighterProfile:
    url: str
    name: str
    height_in: Optional[float]
    reach_in: Optional[float]
    stance: Optional[str]
    dob: Optional[datetime]
    weight_class: Optional[str]


@dataclass
class BoutStatsRow:
    fighter_url: str
    sig_strikes_landed: Optional[int]
    sig_strikes_attempted: Optional[int]
    total_strikes_landed: Optional[int]
    takedowns_landed: Optional[int]
    takedowns_attempted: Optional[int]
    sub_attempts: Optional[int]
    knockdowns: Optional[int]
    ctrl_seconds: Optional[int]


@dataclass
class EventDetail:
    stub: EventStub
    fights: list[FightStub] = field(default_factory=list)
    stats: dict[str, BoutStatsRow] = field(default_factory=dict)  # fight_url -> list[BoutStatsRow]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_cache = DiskCache(_CACHE_DIR, default_ttl=_TTL_HIST)
_last_request: float = 0.0


def _get_html(url: str, ttl: float = _TTL_HIST) -> BeautifulSoup:
    global _last_request
    cached = _cache.get(url, ttl=ttl)
    if cached is not None:
        return BeautifulSoup(cached.decode("utf-8", errors="replace"), "html.parser")

    elapsed = time.monotonic() - _last_request
    if elapsed < _REQUEST_DELAY:
        time.sleep(_REQUEST_DELAY - elapsed)

    try:
        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            r = client.get(url, headers={"User-Agent": "sbx-research-bot/1.0"})
            r.raise_for_status()
    except httpx.HTTPError as e:
        raise RuntimeError(f"UFCStats fetch failed for {url}: {e}") from e

    _last_request = time.monotonic()
    _cache.set(url, r.content)
    return BeautifulSoup(r.text, "html.parser")


def _safe_int(s: str | None) -> Optional[int]:
    if not s:
        return None
    try:
        return int(s.strip().replace(",", ""))
    except ValueError:
        return None


def _parse_height(s: str) -> Optional[float]:
    """Convert '6' 1"' to inches."""
    m = re.match(r"(\d+)'\s*(\d+)", s.strip())
    if not m:
        return None
    return int(m.group(1)) * 12 + int(m.group(2))


def _parse_reach(s: str) -> Optional[float]:
    """Convert '74"' to float."""
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    return float(m.group(1)) if m else None


def _parse_ctrl(s: str) -> Optional[int]:
    """Convert '2:34' to seconds."""
    m = re.match(r"(\d+):(\d+)", s.strip())
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def _parse_date(s: str) -> Optional[datetime]:
    for fmt in ("%B %d, %Y", "%b. %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(s.strip(), fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _slug_from_url(url: str) -> str:
    """Extract the last path segment as a stable identifier."""
    return url.rstrip("/").split("/")[-1]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scrape_completed_events(from_year: int = 2018) -> list[EventStub]:
    """Return all completed UFC events from `from_year` onwards."""
    soup = _get_html(f"{_BASE}/statistics/events/completed?page=all", ttl=_TTL_UPCOMING)
    rows = soup.select("table.b-statistics__table-events tbody tr.b-statistics__table-row")
    out: list[EventStub] = []
    for row in rows:
        link = row.select_one("td a.b-link")
        if not link:
            continue
        url = link["href"].strip()
        name = link.get_text(strip=True)
        # Date lives in <span class="b-statistics__date"> inside the first td
        date_span = row.select_one("span.b-statistics__date")
        date_str = date_span.get_text(strip=True) if date_span else ""
        dt = _parse_date(date_str)
        if dt and dt.year < from_year:
            continue
        tds = row.select("td")
        loc_td = tds[1] if len(tds) > 1 else None
        location = loc_td.get_text(strip=True) if loc_td else None
        out.append(EventStub(name=name, url=url, date=dt, location=location, status="completed"))
    log.info("ufc_events_scraped", count=len(out), from_year=from_year)
    return out


def scrape_upcoming_events() -> list[EventStub]:
    """Return upcoming UFC events."""
    soup = _get_html(f"{_BASE}/statistics/events/upcoming?page=all", ttl=_TTL_UPCOMING)
    rows = soup.select("table.b-statistics__table-events tbody tr.b-statistics__table-row")
    out: list[EventStub] = []
    for row in rows:
        link = row.select_one("td a.b-link")
        if not link:
            continue
        url = link["href"].strip()
        name = link.get_text(strip=True)
        date_span = row.select_one("span.b-statistics__date")
        date_str = date_span.get_text(strip=True) if date_span else ""
        dt = _parse_date(date_str)
        tds = row.select("td")
        location = tds[1].get_text(strip=True) if len(tds) > 1 else None
        out.append(EventStub(name=name, url=url, date=dt, location=location, status="upcoming"))
    return out


def scrape_event(event_stub: EventStub) -> EventDetail:
    """Scrape all fights from an event page."""
    soup = _get_html(event_stub.url, ttl=_TTL_HIST if event_stub.status == "completed" else _TTL_UPCOMING)
    detail = EventDetail(stub=event_stub)

    rows = soup.select("table.b-fight-details__table tbody tr.b-fight-details__table-row")
    for row in rows:
        cols = row.select("td.b-fight-details__table-col")
        if len(cols) < 8:
            continue

        fight_link = row.get("data-link") or ""
        if not fight_link:
            a = row.select_one("a")
            fight_link = a["href"] if a else ""

        fighter_links = cols[1].select("a")
        if len(fighter_links) < 2:
            continue
        fa_url = fighter_links[0]["href"].strip()
        fb_url = fighter_links[1]["href"].strip()
        fa_name = fighter_links[0].get_text(strip=True)
        fb_name = fighter_links[1].get_text(strip=True)

        # Winner is the first fighter in col[0] if there's a "W" indicator,
        # or check the win column directly.
        win_col = cols[0].get_text(strip=True)
        winner_name: Optional[str] = None
        if win_col == "win":
            winner_name = fa_name
        elif win_col == "":
            # draw or NC — no winner
            pass

        method = cols[7].get_text(strip=True) if len(cols) > 7 else None
        # Normalize method
        if method:
            method = method.split("\n")[0].strip().upper()
            if "KO" in method or "TKO" in method:
                method = "KO/TKO"
            elif "SUB" in method:
                method = "SUB"
            elif "DEC" in method:
                method = "DEC"
            elif "NC" in method or "NO CONTEST" in method:
                method = "NC"
            elif "DQ" in method:
                method = "DQ"

        round_col = cols[8].get_text(strip=True) if len(cols) > 8 else None
        time_col = cols[9].get_text(strip=True) if len(cols) > 9 else None
        weight_class = cols[6].get_text(strip=True) if len(cols) > 6 else ""

        detail.fights.append(FightStub(
            url=fight_link,
            fighter_a_name=fa_name,
            fighter_b_name=fb_name,
            fighter_a_url=fa_url,
            fighter_b_url=fb_url,
            weight_class=weight_class,
            method=method,
            end_round=_safe_int(round_col),
            end_time=time_col,
            winner_name=winner_name,
        ))

    return detail


def scrape_fight_stats(fight_url: str) -> list[BoutStatsRow]:
    """Scrape aggregate fight stats for both fighters from a fight detail page."""
    if not fight_url or "fight-details" not in fight_url:
        return []
    try:
        soup = _get_html(fight_url, ttl=_TTL_HIST)
    except RuntimeError:
        return []

    out: list[BoutStatsRow] = []
    # The totals table is the first stats table on the page
    tables = soup.select("table.b-fight-details__table")
    if not tables:
        return []

    totals_table = tables[0]
    rows = totals_table.select("tbody tr")
    for row in rows:
        cols = row.select("td")
        if len(cols) < 10:
            continue
        fighter_links = cols[0].select("a")
        if not fighter_links:
            continue
        f_url = fighter_links[0]["href"].strip()

        def _col(i: int) -> str:
            return cols[i].get_text(strip=True) if i < len(cols) else ""

        def _landed_attempted(s: str) -> tuple[Optional[int], Optional[int]]:
            parts = s.split(" of ")
            if len(parts) == 2:
                return _safe_int(parts[0]), _safe_int(parts[1])
            return _safe_int(s), None

        kd = _safe_int(_col(1))
        ss_l, ss_a = _landed_attempted(_col(2))
        ts_l, _ = _landed_attempted(_col(4))
        td_l, td_a = _landed_attempted(_col(5))
        sub_a = _safe_int(_col(7))
        ctrl = _parse_ctrl(_col(9))

        out.append(BoutStatsRow(
            fighter_url=f_url,
            sig_strikes_landed=ss_l,
            sig_strikes_attempted=ss_a,
            total_strikes_landed=ts_l,
            takedowns_landed=td_l,
            takedowns_attempted=td_a,
            sub_attempts=sub_a,
            knockdowns=kd,
            ctrl_seconds=ctrl,
        ))

    return out


def scrape_fighter(fighter_url: str) -> Optional[FighterProfile]:
    """Scrape a fighter's profile page."""
    try:
        soup = _get_html(fighter_url, ttl=_TTL_HIST)
    except RuntimeError:
        return None

    name_tag = soup.select_one("span.b-content__title-highlight")
    name = name_tag.get_text(strip=True) if name_tag else _slug_from_url(fighter_url)

    # Each li has: <i class="b-list__box-item-title">Key:</i> Value text
    stats: dict[str, str] = {}
    for li in soup.select("ul.b-list__box-list li.b-list__box-list-item"):
        i_tag = li.select_one("i.b-list__box-item-title")
        if not i_tag:
            continue
        key = i_tag.get_text(strip=True).lower().rstrip(":").strip()
        i_tag.extract()
        val = li.get_text(strip=True)
        if key and val and val != "--":
            stats[key] = val

    height = _parse_height(stats.get("height", "")) if "height" in stats else None
    reach = _parse_reach(stats.get("reach", "")) if "reach" in stats else None
    stance = stats.get("stance") or None
    dob_str = stats.get("dob", "")
    dob = _parse_date(dob_str) if dob_str else None

    # Weight class is on the fighter page title area
    wc_tag = soup.select_one("p.b-content__title-record")
    weight_class: Optional[str] = None
    if wc_tag:
        wc_text = wc_tag.get_text(strip=True)
        # Try to extract something like "Lightweight" from record text
        for wc in ["Heavyweight", "Light Heavyweight", "Middleweight", "Welterweight",
                   "Lightweight", "Featherweight", "Bantamweight", "Flyweight",
                   "Women's Strawweight", "Women's Flyweight", "Women's Bantamweight",
                   "Women's Featherweight"]:
            if wc.lower() in wc_text.lower():
                weight_class = wc
                break

    return FighterProfile(
        url=fighter_url,
        name=name,
        height_in=height,
        reach_in=reach,
        stance=stance,
        dob=dob,
        weight_class=weight_class,
    )
