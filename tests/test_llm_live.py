"""Test avec le VRAI LLM. Ignoré sans clé LLM (donc ignoré en CI)."""
import os
import re

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src import llm

pytestmark = pytest.mark.skipif(
    not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("LLM_API_KEY")),
    reason="aucune clé LLM (ANTHROPIC_API_KEY ou LLM_API_KEY)",
)

PROMPT = (
    "Rédige une courte réponse polie en français à Jean Dupont, "
    "en rappelant que nous le contacterons à jean.dupont@example.com "
    "ou au +261 34 12 345 67 à propos de sa carte 4111 1111 1111 1111."
)
SECRETS = ["Jean Dupont", "jean.dupont@example.com", "+261 34 12 345 67", "4111 1111 1111 1111"]


class RecordingLLM:
    """Enveloppe le vrai client et enregistre ce qui part vers Claude."""

    def __init__(self, real):
        self.real = real
        self.sent = []
        self.received = []

    def complete(self, system_prompt, user_prompt):
        self.sent.append((system_prompt, user_prompt))
        answer = self.real.complete(system_prompt, user_prompt)
        self.received.append(answer)
        return answer


def test_real_llm_security_and_token_preservation():
    llm._build_llm.cache_clear()
    recorder = RecordingLLM(llm.get_llm())
    assert not isinstance(recorder.real, llm.FakeLLM)

    app.dependency_overrides[llm.get_llm] = lambda: recorder
    try:
        response = TestClient(app).post("/proxy", json={"prompt": PROMPT})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    system_prompt, user_prompt = recorder.sent[0]

    # 1. SÉCURITÉ : rien de sensible n'est parti vers Claude
    for secret in SECRETS:
        assert secret not in system_prompt
        assert secret not in user_prompt

    # 2. PRÉSERVATION : tous les tokens envoyés sont revenus intacts
    sent_tokens = set(re.findall(r"\[[A-Z_]+_\d+\]", user_prompt))
    raw_answer = recorder.received[0]
    assert sent_tokens, "aucun token envoyé"
    for token in sent_tokens:
        assert token in raw_answer, f"token perdu ou modifié par le LLM : {token}"

    # 3. UNMASKING : la réponse finale est restaurée localement
    final = response.json()["response"]
    assert not re.search(r"\[[A-Z_]+_\d+\]", final), "token non restauré"
    assert "Jean Dupont" in final
