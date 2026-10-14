import httpx
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src import llm
from src.store import store

REQUEST = httpx.Request("POST", "https://exemple.test/v1/chat/completions")
URL = "https://exemple.test/v1"


def _response(status: int) -> httpx.Response:
    body = {"choices": [{"message": {"content": "ok"}}]} if status == 200 else {"error": "x"}
    return httpx.Response(status, json=body, request=REQUEST)


@pytest.fixture
def sleeps(monkeypatch):
    waited = []
    monkeypatch.setattr(llm.time, "sleep", waited.append)
    return waited


def _script(monkeypatch, outcomes):
    models = []

    def fake_post(url, headers, json, timeout):
        models.append(json["model"])
        outcome = outcomes[len(models) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(httpx, "post", fake_post)
    return models


def test_retries_then_succeeds(monkeypatch, sleeps):
    models = _script(monkeypatch, [_response(503), _response(503), _response(200)])
    client = llm.OpenAICompatibleLLM("k", URL, "m")
    assert client.complete("s", "u") == "ok"
    assert models == ["m", "m", "m"]
    assert len(sleeps) == 2


def test_gives_up_after_retries(monkeypatch, sleeps):
    models = _script(monkeypatch, [_response(503)] * 3)
    client = llm.OpenAICompatibleLLM("k", URL, "m")
    with pytest.raises(httpx.HTTPStatusError):
        client.complete("s", "u")
    assert len(models) == 3


def test_client_error_is_not_retried(monkeypatch, sleeps):
    models = _script(monkeypatch, [_response(400)])
    client = llm.OpenAICompatibleLLM("k", URL, "m")
    with pytest.raises(httpx.HTTPStatusError):
        client.complete("s", "u")
    assert models == ["m"]
    assert sleeps == []


def test_network_error_is_retried(monkeypatch, sleeps):
    models = _script(monkeypatch, [httpx.ConnectTimeout("lent"), _response(200)])
    client = llm.OpenAICompatibleLLM("k", URL, "m")
    assert client.complete("s", "u") == "ok"
    assert len(models) == 2


def test_fallback_model_is_tried_after_primary_fails(monkeypatch, sleeps):
    models = _script(monkeypatch, [_response(503), _response(503), _response(200)])
    client = llm.OpenAICompatibleLLM("k", URL, "m", retries=1, fallback_model="m2")
    assert client.complete("s", "u") == "ok"
    assert models == ["m", "m", "m2"]


def test_build_reads_retry_and_fallback_settings(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "test-not-real")
    monkeypatch.setenv("LLM_RETRIES", "4")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "m2")
    llm._build_llm.cache_clear()
    try:
        client = llm.get_llm()
        assert client._retries == 4
        assert client._fallback_model == "m2"
    finally:
        llm._build_llm.cache_clear()


def test_proxy_returns_502_when_llm_unavailable_and_cleans_session():
    class Unavailable:
        def complete(self, system_prompt, user_prompt):
            raise httpx.HTTPStatusError("boom", request=REQUEST, response=_response(503))

    app.dependency_overrides[llm.get_llm] = lambda: Unavailable()
    try:
        response = TestClient(app).post("/proxy", json={"prompt": "Contactez Jean Dupont."})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 502
    assert "Jean" not in response.text and "Dupont" not in response.text
    assert len(store) == 0
