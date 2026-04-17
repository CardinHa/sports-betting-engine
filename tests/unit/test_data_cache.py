from pathlib import Path

from sbx.data.cache import DiskCache


def test_disk_cache_roundtrip(tmp_path: Path):
    c = DiskCache(tmp_path)
    assert c.get("k1") is None
    c.set("k1", b"hello")
    assert c.get("k1") == b"hello"


def test_disk_cache_ttl_expires(tmp_path: Path, monkeypatch):
    import time
    c = DiskCache(tmp_path, default_ttl=0.01)
    c.set("k1", b"x")
    time.sleep(0.02)
    assert c.get("k1") is None
