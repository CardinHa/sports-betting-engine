import pytest

from sbx.qa.external_parser import PickSpec
from sbx.qa.llm import LLMUnavailable, StubLLMClient, get_llm_client


def test_stub_phrase_returns_canned_prose():
    client = StubLLMClient()
    result = client.phrase(answer=None)  # type: ignore[arg-type]
    assert isinstance(result, str)
    assert len(result) > 0


def test_stub_parse_pick_returns_deterministic_spec():
    client = StubLLMClient()
    spec = client.parse_pick("Yankees ML -150 2u")
    assert isinstance(spec, PickSpec)
    assert spec.market == "moneyline"


def test_stub_configurable_to_raise_unavailable():
    client = StubLLMClient(raise_on_phrase=True)
    with pytest.raises(LLMUnavailable):
        client.phrase(answer=None)  # type: ignore[arg-type]


def test_get_llm_client_returns_stub_when_mocks_enabled(monkeypatch):
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    from sbx.core.config import get_settings
    get_settings.cache_clear()
    client = get_llm_client()
    assert isinstance(client, StubLLMClient)
