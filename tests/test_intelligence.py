import httpx
import pytest
from openai import RateLimitError

from ems.intelligence import EventInterpretation, analyze_market, news_value, structured
from ems.sources import SourceError
from ems.timebase import DAY, HOUR, utc


def test_missing_api_key_does_not_call_openai(monkeypatch, db, cfg):
    def never_called(*args, **kwargs):
        pytest.fail("OpenAI client must not start without a key")
    monkeypatch.setattr("ems.intelligence.OpenAI", never_called)
    assert analyze_market(db, cfg)["state"] == "disabled"


def test_openai_error_redacts_source_details():
    class Responses:
        def parse(self, **kwargs):
            request = httpx.Request("POST", "https://api.openai.com/v1/responses")
            raise RateLimitError("sensitive values from upstream", response=httpx.Response(429, request=request), body=None)

    client = type("MockClient", (), {"responses": Responses()})()
    with pytest.raises(SourceError, match="OpenAI RateLimitError, HTTP 429") as error:
        structured(client, "model", EventInterpretation, "test", {})
    assert "sensitive" not in str(error.value)


def test_news_signal_uses_only_original_release_and_available_interpretation():
    origin = utc("2026-11-15T14:00Z")
    item = {"id": 17, "url": "https://example.test/article", "published_at": origin - DAY,
            "created_at": origin - HOUR, "retrieved_at": origin - HOUR * 2,
            "result": {"relevant": True, "direction": "up", "impact": "material", "duration_hours": 72}}
    revised = {**item, "id": 18, "retrieved_at": origin + HOUR, "created_at": origin + 2 * HOUR,
               "result": {**item["result"], "direction": "down"}}
    assert news_value([item, revised], origin, origin + HOUR) == (1, [17])
    assert news_value([item, revised], origin + 3 * HOUR, origin + 4 * HOUR) == (-1, [18])
    assert news_value([item], origin, origin + 3 * DAY) == (None, [])
