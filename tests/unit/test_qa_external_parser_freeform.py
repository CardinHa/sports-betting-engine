import pytest

from sbx.qa.external_parser import ParseResult, ParseUnavailable, parse_freeform
from sbx.qa.llm import StubLLMClient


def test_parse_freeform_with_stub_client():
    client = StubLLMClient()
    result = parse_freeform("Yankees ML -150 2u", client)
    assert isinstance(result, ParseResult)
    assert result.spec.market == "moneyline"
    assert result.spec.price_american == -150


def test_parse_freeform_raises_when_client_none():
    with pytest.raises(ParseUnavailable):
        parse_freeform("Yankees ML -150 2u", None)


def test_parse_freeform_raises_when_stub_configured_to_fail():
    client = StubLLMClient(raise_on_parse=True)
    with pytest.raises(ParseUnavailable):
        parse_freeform("Yankees ML -150 2u", client)


def test_parse_freeform_converts_value_error_to_parse_unavailable():
    class _BadClient:
        def parse_pick(self, text):
            raise ValueError("malformed JSON field")
        def phrase(self, answer, **kw):
            return ""
    with pytest.raises(ParseUnavailable, match="malformed"):
        parse_freeform("Yankees ML", _BadClient())
