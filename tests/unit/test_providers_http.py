import httpx
import respx

from sbx.providers._http import get_json


@respx.mock
def test_get_json_success(tmp_path):
    respx.get("https://example.test/x").mock(
        return_value=httpx.Response(200, json={"ok": 1})
    )
    data = get_json("https://example.test/x", cache_dir=tmp_path, ttl=60)
    assert data == {"ok": 1}


@respx.mock
def test_get_json_uses_cache_on_second_call(tmp_path):
    route = respx.get("https://example.test/y").mock(
        return_value=httpx.Response(200, json={"ok": 2})
    )
    a = get_json("https://example.test/y", cache_dir=tmp_path, ttl=60)
    b = get_json("https://example.test/y", cache_dir=tmp_path, ttl=60)
    assert a == b == {"ok": 2}
    assert route.call_count == 1
