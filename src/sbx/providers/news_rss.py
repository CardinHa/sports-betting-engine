"""Google News RSS fetcher for fighter/team name queries.

Queries the public Google News RSS endpoint — no API key required.
Results are cached short-term (2 hours) so repeated calls during
a fight week don't hammer Google.
"""
from __future__ import annotations

import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sbx.data.cache import DiskCache
from sbx.providers._http import get_json  # only for HTTP; we'll use httpx directly

_CACHE_DIR = Path("data/cache/news_rss")
_TTL = 2 * 3600.0  # 2 hours

_cache = DiskCache(_CACHE_DIR, default_ttl=_TTL)

_GOOGLE_RSS = "https://news.google.com/rss/search"


@dataclass
class NewsItem:
    title: str
    url: str
    source: str
    published_at: Optional[datetime]
    snippet: str


def _fetch_rss(query: str) -> bytes:
    import time
    import httpx

    params = urllib.parse.urlencode({
        "q": query,
        "hl": "en-US",
        "gl": "US",
        "ceid": "US:en",
    })
    url = f"{_GOOGLE_RSS}?{params}"
    cached = _cache.get(url, ttl=_TTL)
    if cached is not None:
        return cached

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    with httpx.Client(timeout=10.0, follow_redirects=True) as client:
        r = client.get(url, headers=headers)
        r.raise_for_status()

    _cache.set(url, r.content)
    return r.content


def _parse_rss(xml_bytes: bytes) -> list[NewsItem]:
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    ns = {"media": "http://search.yahoo.com/mrss/"}
    items: list[NewsItem] = []
    channel = root.find("channel")
    if channel is None:
        return []

    for item in channel.findall("item"):
        title_el = item.find("title")
        link_el = item.find("link")
        source_el = item.find("source")
        pub_el = item.find("pubDate")
        desc_el = item.find("description")

        title = (title_el.text or "").strip() if title_el is not None else ""
        url = (link_el.text or "").strip() if link_el is not None else ""
        source = (source_el.text or "").strip() if source_el is not None else "Unknown"
        snippet = ""
        if desc_el is not None and desc_el.text:
            # Strip HTML tags from description
            snippet = re.sub(r"<[^>]+>", "", desc_el.text).strip()

        published_at: Optional[datetime] = None
        if pub_el is not None and pub_el.text:
            for fmt in (
                "%a, %d %b %Y %H:%M:%S %Z",
                "%a, %d %b %Y %H:%M:%S %z",
            ):
                try:
                    dt = datetime.strptime(pub_el.text.strip(), fmt)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    published_at = dt
                    break
                except ValueError:
                    continue

        if title and url:
            items.append(NewsItem(
                title=title,
                url=url,
                source=source,
                published_at=published_at,
                snippet=snippet,
            ))

    return items


def fetch_fighter_news(fighter_name: str, max_items: int = 10) -> list[NewsItem]:
    """Fetch recent Google News headlines for a UFC fighter."""
    query = f'"{fighter_name}" UFC'
    try:
        xml_bytes = _fetch_rss(query)
        items = _parse_rss(xml_bytes)
        return items[:max_items]
    except Exception:
        return []


def fetch_event_news(event_name: str, max_items: int = 8) -> list[NewsItem]:
    """Fetch recent Google News headlines for a UFC event."""
    try:
        xml_bytes = _fetch_rss(event_name)
        items = _parse_rss(xml_bytes)
        return items[:max_items]
    except Exception:
        return []
