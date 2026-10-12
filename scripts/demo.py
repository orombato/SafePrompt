"""Démonstration locale de SafePrompt : données FICTIVES, aucun réseau, aucune clé.

Usage : PYTHONPATH=. python scripts/demo.py
Un LLM "espion" affiche exactement ce qu'il reçoit : c'est la preuve qu'aucune valeur
sensible ne quitte la machine.
"""
import os

from fastapi.testclient import TestClient

from api.main import app
from src.llm import get_llm

os.environ.pop("SAFEPROMPT_API_KEY", None)

DEMOS = [
    (
        (
            "Rédige un message poli pour Marie Rakoto (marie.rakoto@example.org, 034 12 345 67) "
            "au sujet de sa carte 4111 1111 1111 1111."
        ),
        ["Marie Rakoto", "marie.rakoto@example.org", "034 12 345 67", "4111 1111 1111 1111"],
    ),
    (
        "Traduis en anglais : Paul Rakoto a donné l'IBAN FR7630006000011234567890189.",
        ["Paul Rakoto", "FR7630006000011234567890189"],
    ),
    ("La commande est prête.", []),
]


class SpyLLM:
    """Se comporte comme un LLM qui répète le message reçu, en gardant les tokens."""

    def __init__(self):
        self.received = ""

    def complete(self, system_prompt, user_prompt):
        self.received = user_prompt
        return f"Bien reçu, voici ma réponse sur : {user_prompt}"


def main() -> None:
    spy = SpyLLM()
    app.dependency_overrides[get_llm] = lambda: spy
    client = TestClient(app)
    total, leaks = 0, 0

    for number, (prompt, secrets) in enumerate(DEMOS, start=1):
        response = client.post("/proxy", json={"prompt": prompt})
        body = response.json()
        leaked = [s for s in secrets if s in spy.received]
        total += len(secrets)
        leaks += len(leaked)
        print(f"\n===== Exemple {number} =====")
        print("1. Prompt original      :", prompt)
        print("2. Reçu par le LLM      :", spy.received)
        print("3. Réponse finale       :", body["response"])
        print(f"   Valeurs masquées : {body['masked_count']} | fuites vers le LLM : {leaked or 'aucune'}")

    app.dependency_overrides.clear()
    print(f"\nBilan : {total} valeurs sensibles, {leaks} fuite(s) vers le LLM")


if __name__ == "__main__":
    main()
