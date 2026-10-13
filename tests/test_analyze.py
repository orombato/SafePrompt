import pytest
from fastapi.testclient import TestClient

from api.main import app
from src import analysis
from src.analysis import get_model_if_enabled

client = TestClient(app)
PROMPT_PERSON = "Contactez Jean Dupont demain."
PROMPT_NONE = "La commande est prête."


class FakeModel:
    classes_ = ("NON_PERSON", "PERSON")

    def __init__(self, verdict="PERSON", proba=0.8):
        self.verdict = verdict
        self.proba = proba

    def predict(self, texts):
        return [self.verdict for _ in texts]

    def predict_proba(self, texts):
        return [[round(1 - self.proba, 4), self.proba] for _ in texts]


@pytest.fixture
def fake_model():
    holder = {"model": FakeModel()}
    app.dependency_overrides[get_model_if_enabled] = lambda: holder["model"]
    yield holder
    app.dependency_overrides.clear()


def test_disabled_by_default_and_model_not_loaded(monkeypatch):
    monkeypatch.delenv("SAFEPROMPT_ENABLE_ANALYZE", raising=False)

    def boom():
        raise AssertionError("le modèle ne doit pas être chargé")

    monkeypatch.setattr(analysis, "get_model", boom)
    assert client.post("/analyze", json={"prompt": PROMPT_PERSON}).status_code == 503


def test_enabled_flag_values(monkeypatch):
    for value in ("1", "true", "YES"):
        monkeypatch.setenv("SAFEPROMPT_ENABLE_ANALYZE", value)
        assert analysis.analyze_enabled()
    for value in ("", "0", "non"):
        monkeypatch.setenv("SAFEPROMPT_ENABLE_ANALYZE", value)
        assert not analysis.analyze_enabled()


def test_response_has_only_counters_never_values(fake_model):
    response = client.post("/analyze", json={"prompt": PROMPT_PERSON})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"verdict", "confidence", "detected", "n_detections", "review"}
    assert body["verdict"] == "PERSON"
    assert body["confidence"] == 0.8
    assert body["detected"]["PERSON"] >= 1
    assert body["review"] is False
    assert "Jean" not in response.text and "Dupont" not in response.text


def test_review_when_model_sees_a_person_but_detector_does_not(fake_model):
    body = client.post("/analyze", json={"prompt": PROMPT_NONE}).json()
    assert body["n_detections"] == 0
    assert body["review"] is True


def test_no_review_when_model_says_non_person(fake_model):
    fake_model["model"] = FakeModel("NON_PERSON", 0.9)
    body = client.post("/analyze", json={"prompt": PROMPT_NONE}).json()
    assert body["verdict"] == "NON_PERSON"
    assert body["review"] is False


def test_requires_key_when_configured(monkeypatch, fake_model):
    monkeypatch.setenv("SAFEPROMPT_API_KEY", "cle-de-test")
    assert client.post("/analyze", json={"prompt": PROMPT_NONE}).status_code == 401
    ok = client.post("/analyze", json={"prompt": PROMPT_NONE}, headers={"X-API-Key": "cle-de-test"})
    assert ok.status_code == 200


def test_real_model_end_to_end(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_ENABLE_ANALYZE", "1")
    analysis._load_model.cache_clear()
    body = client.post("/analyze", json={"prompt": PROMPT_PERSON}).json()
    assert body["verdict"] == "PERSON"
    assert body["review"] is False
