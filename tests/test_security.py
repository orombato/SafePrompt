import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.main import app
from src import security
from src.llm import FakeLLM, get_llm

client = TestClient(app)
PAYLOAD = {"prompt": "La commande est prête."}


@pytest.fixture(autouse=True)
def fake_llm_and_clean_limiter():
    app.dependency_overrides[get_llm] = lambda: FakeLLM()
    security.limiter._hits.clear()
    yield
    app.dependency_overrides.clear()
    security.limiter._hits.clear()


def test_no_key_configured_allows_requests():
    assert client.post("/proxy", json=PAYLOAD).status_code == 200


def test_missing_key_is_rejected(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_API_KEY", "cle-de-test")
    assert client.post("/proxy", json=PAYLOAD).status_code == 401


def test_wrong_key_is_rejected(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_API_KEY", "cle-de-test")
    response = client.post("/proxy", json=PAYLOAD, headers={"X-API-Key": "mauvaise"})
    assert response.status_code == 401


def test_correct_key_is_accepted(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_API_KEY", "cle-de-test")
    response = client.post("/proxy", json=PAYLOAD, headers={"X-API-Key": "cle-de-test"})
    assert response.status_code == 200


def test_health_stays_public(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_API_KEY", "cle-de-test")
    assert client.get("/health").status_code == 200


def test_rate_limit_returns_429(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_RATE_LIMIT", "2")
    codes = [client.post("/proxy", json=PAYLOAD).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_rate_limit_window_expires(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_RATE_LIMIT", "1")
    now = [1000.0]
    limiter = security.RateLimiter(clock=lambda: now[0])
    limiter.check()
    with pytest.raises(HTTPException):
        limiter.check()
    now[0] += 61
    limiter.check()  # la fenêtre d'une minute est écoulée
