from __future__ import annotations

import json
from pathlib import Path

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from sbx.core.config import get_settings
from sbx.core.errors import ProviderError
from sbx.data.cache import DiskCache


@retry(
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, max=4.0),
    reraise=True,
)
def _fetch(url: str, params: dict | None, timeout: float) -> bytes:
    with httpx.Client(timeout=timeout) as client:
        r = client.get(url, params=params)
        r.raise_for_status()
        return r.content


def get_json(url: str, *, params: dict | None = None, cache_dir: Path | None = None, ttl: float = 900.0) -> dict:
    s = get_settings()
    key = f"{url}?{json.dumps(params or {}, sort_keys=True)}"
    cache = DiskCache(cache_dir or s.cache_dir, default_ttl=ttl)
    cached = cache.get(key, ttl=ttl)
    if cached is not None:
        return json.loads(cached.decode("utf-8"))
    try:
        raw = _fetch(url, params, s.http_timeout)
    except httpx.HTTPError as e:
        raise ProviderError(f"HTTP fetch failed for {url}: {e}") from e
    cache.set(key, raw)
    return json.loads(raw.decode("utf-8"))
