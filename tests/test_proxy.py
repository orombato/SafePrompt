from fastapi.testclient import TestClient

from api.main import app
from src.llm import SYSTEM_PROMPT, get_llm
from src.store import store

client = TestClient(app)

PROMPT = "Bonjour Jean Dupont, mon email est jean.dupont@example.com et ma carte 4111 1111 1111 1111."
SECRETS = ["Jean Dupont", "jean.dupont@example.com", "4111 1111 1111 1111"]


class SpyLLM:
    """Enregistre tout ce que le LLM reçoit."""

    def __init__(self, answer=None):
        self.calls = []
        self.answer = answer

    def complete(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return self.answer if self.answer is not None else f"Reçu : {user_prompt}"


def call_proxy(spy, prompt=PROMPT):
    app.dependency_overrides[get_llm] = lambda: spy
    try:
        return client.post("/proxy", json={"prompt": prompt})
    finally:
        app.dependency_overrides.clear()


def test_llm_never_receives_sensitive_data():
    spy = SpyLLM()
    response = call_proxy(spy)
    assert response.status_code == 200
    assert len(spy.calls) == 1
    system_prompt, user_prompt = spy.calls[0]
    for secret in SECRETS:
        assert secret not in user_prompt
        assert secret not in system_prompt
    assert "[PERSON_1]" in user_prompt
    assert "[EMAIL_1]" in user_prompt


def test_response_is_unmasked():
    spy = SpyLLM(answer="Bonjour [PERSON_1], dossier lié à [EMAIL_1].")
    response = call_proxy(spy)
    assert response.json()["response"] == (
        "Bonjour Jean Dupont, dossier lié à jean.dupont@example.com."
    )


def test_system_prompt_asks_to_keep_tokens():
    spy = SpyLLM()
    call_proxy(spy)
    assert spy.calls[0][0] == SYSTEM_PROMPT
    assert "EXACTEMENT" in SYSTEM_PROMPT


def test_response_does_not_expose_mapping():
    response = call_proxy(SpyLLM())
    assert set(response.json().keys()) == {"response", "masked_count"}


def test_session_deleted_after_request():
    call_proxy(SpyLLM())
    assert len(store) == 0


def test_session_deleted_even_if_llm_fails():
    class BrokenLLM:
        def complete(self, system_prompt, user_prompt):
            raise RuntimeError("LLM indisponible")

    app.dependency_overrides[get_llm] = lambda: BrokenLLM()
    try:
        failing_client = TestClient(app, raise_server_exceptions=False)
        response = failing_client.post("/proxy", json={"prompt": PROMPT})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 500
    assert len(store) == 0


def test_prompt_without_sensitive_data():
    spy = SpyLLM()
    response = call_proxy(spy, "La commande est prête.")
    assert response.status_code == 200
    assert response.json()["masked_count"] == 0
    assert spy.calls[0][1] == "La commande est prête."
