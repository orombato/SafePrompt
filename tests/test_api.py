from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_proxy_rejects_empty_prompt():
    response = client.post("/proxy", json={"prompt": "   "})
    assert response.status_code == 422
    body = response.json()
    assert "message" in body
    assert body["detail"]


def test_proxy_rejects_missing_prompt():
    assert client.post("/proxy", json={}).status_code == 422


def test_demo_inject_disabled_by_default():
    response = client.post("/demo/inject-drift", json={"n": 2, "intensity": 3})
    assert response.status_code == 503


def test_demo_inject_when_enabled(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_ENABLE_DEMO", "1")
    response = client.post("/demo/inject-drift", json={"n": 3, "intensity": 5})
    assert response.status_code == 200
    assert response.json()["added"] == 3
    csv = client.get("/monitoring/export").text
    assert csv.count("\n") >= 4


def test_demo_glossary_uses_regression_lineaire_multiple():
    body = client.get("/demo/glossary").json()
    assert body["regression_lineaire_multiple"] == "Régression linéaire multiple"
    assert "multiplex" not in body["regression_lineaire_multiple"]


def test_demo_status_and_model_info():
    body = client.get("/demo/status").json()
    assert body["status"] == "ok"
    assert body["demo_enabled"] is False
    assert body["regression_lineaire_multiple"] == "Régression linéaire multiple"
    assert body["model"]["loaded"] is True
    assert len(body["model"]["sha256"]) == 12


def test_demo_reload_model_disabled_by_default():
    assert client.post("/demo/reload-model").status_code == 503


def test_demo_reload_model_when_enabled(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_ENABLE_DEMO", "1")
    response = client.post("/demo/reload-model")
    assert response.status_code == 200
    assert response.json()["loaded"] is True


def test_demo_inject_rejects_invalid_payload(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_ENABLE_DEMO", "1")
    response = client.post("/demo/inject-drift", json={"n": 0})
    assert response.status_code == 422
    assert "message" in response.json()


def test_api_key_required_on_demo_routes(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_API_KEY", "secret")
    for method, path in [("get", "/demo/status"), ("post", "/demo/reload-model")]:
        assert getattr(client, method)(path).status_code == 401
