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


def test_parse_pick_normalizes_market_alias():
    def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps({
            "game_hint": "NYY@BOS", "market": "ml",
            "side": "NYY", "price_american": -150,
        })
        return httpx.Response(200, json={"response": content})

    client = _make_client(handler)
    spec = client.parse_pick("Yankees ML -150")
    assert spec.market == "moneyline"


def test_parse_pick_unavailable_on_unknown_market():
    def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps({
            "game_hint": "NYY@BOS", "market": "first-five-innings",
            "side": "NYY", "price_american": -150,
        })
        return httpx.Response(200, json={"response": content})

    client = _make_client(handler)
    with pytest.raises(LLMUnavailable, match="market"):
        client.parse_pick("Yankees F5 -150")


def test_parse_pick_unavailable_on_bad_price():
    def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps({
            "game_hint": "NYY@BOS", "market": "moneyline",
            "side": "NYY", "price_american": "not-an-int",
        })
        return httpx.Response(200, json={"response": content})

    client = _make_client(handler)
    with pytest.raises(LLMUnavailable):
        client.parse_pick("Yankees ML")


def test_parse_pick_unavailable_on_infinity_stake():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": '{"game_hint":"NYY@BOS","market":"moneyline","side":"NYY","price_american":-150,"stake_units":Infinity}'})

    client = _make_client(handler)
    with pytest.raises(LLMUnavailable, match="finite"):
        client.parse_pick("Yankees ML")
