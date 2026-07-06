from __future__ import annotations

from datetime import date

from sbx.core.logging import get_logger
from sbx.schemas import PlayerStatDTO

log = get_logger(__name__)

_PYBASEBALL_AVAILABLE: bool | None = None  # cached after first import attempt


def _try_import_pybaseball() -> bool:
    global _PYBASEBALL_AVAILABLE
    if _PYBASEBALL_AVAILABLE is not None:
        return _PYBASEBALL_AVAILABLE
    try:
        import sys  # noqa: E401
        import types
        # Matplotlib is only needed for pybaseball's plotting module, not its data API.
        # Pre-populate sys.modules with stubs so the import doesn't trigger kiwisolver,
        # which is blocked by Windows AppControl on some machines.
        for _mod in (
            "matplotlib", "matplotlib.axes", "matplotlib.figure",
            "matplotlib.pyplot", "matplotlib.patches", "matplotlib.colors",
        ):
            if _mod not in sys.modules:
                sys.modules[_mod] = types.ModuleType(_mod)
        import pybaseball  # noqa: F401
        _PYBASEBALL_AVAILABLE = True
    except Exception as e:
        log.warning("pybaseball_unavailable", error=str(e))
        _PYBASEBALL_AVAILABLE = False
    return _PYBASEBALL_AVAILABLE


class PybaseballPlayerStats:
    def fetch_recent(self, team_code: str, as_of: date) -> list[PlayerStatDTO]:
        if not _try_import_pybaseball():
            return []
        log.info("pybaseball_stub_returns_empty", team_code=team_code, as_of=as_of.isoformat())
        return []
