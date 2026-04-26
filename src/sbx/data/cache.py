from __future__ import annotations

import hashlib
import time
from pathlib import Path


class DiskCache:
    def __init__(self, root: Path, default_ttl: float = 3600.0) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.default_ttl = default_ttl

    def _path(self, key: str) -> Path:
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.root / f"{h[:2]}" / f"{h}.bin"

    def get(self, key: str, ttl: float | None = None) -> bytes | None:
        p = self._path(key)
        if not p.exists():
            return None
        age = time.time() - p.stat().st_mtime
        if age > (ttl if ttl is not None else self.default_ttl):
            try:
                p.unlink()
            except OSError:
                pass
            return None
        return p.read_bytes()

    def set(self, key: str, data: bytes) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
