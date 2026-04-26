from __future__ import annotations

from datetime import date

from sbx.core.logging import get_logger
from sbx.schemas import PlayerStatDTO

log = get_logger(__name__)


class PybaseballPlayerStats:
    def fetch_recent(self, team_code: str, as_of: date) -> list[PlayerStatDTO]:
        try:
            import pybaseball  # noqa: F401
        except Exception as e:
            log.warning("pybaseball_unavailable", error=str(e))
            return []
        log.info("pybaseball_stub_returns_empty", team_code=team_code, as_of=as_of.isoformat())
        return []
