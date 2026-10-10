"""Test de fumée : appelle un vrai serveur SafePrompt par HTTP.

Usage : python scripts/smoke_test.py [URL]   (défaut : http://127.0.0.1:8000)
Données fictives uniquement. N'affiche jamais de clé.
"""
import os
import re
import sys
import time

import httpx

BASE_URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
PROMPT = "Bonjour Jean Dupont, mon email est jean.dupont@example.com."
TOKEN = re.compile(r"\[[A-Z_]+_\d+\]")


def wait_for_server(timeout: float = 90.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"{BASE_URL}/health", timeout=3).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    sys.exit(f"ECHEC : le serveur ne répond pas sur {BASE_URL} après {timeout:.0f} s")


def main() -> None:
    wait_for_server()

    health = httpx.get(f"{BASE_URL}/health", timeout=10)
    assert health.json() == {"status": "ok"}, f"/health inattendu : {health.text}"
    print("OK  /health")

    api_key = os.getenv("SAFEPROMPT_API_KEY")
    headers = {"X-API-Key": api_key} if api_key else {}
    if api_key:
        denied = httpx.post(f"{BASE_URL}/proxy", json={"prompt": PROMPT}, timeout=30)
        assert denied.status_code == 401, f"sans clé : statut {denied.status_code} (attendu 401)"
        print("OK  /proxy refuse les requêtes sans clé (401)")

    r = httpx.post(
        f"{BASE_URL}/proxy", json={"prompt": PROMPT}, headers=headers, timeout=120
    )
    assert r.status_code == 200, f"/proxy statut {r.status_code}"
    body = r.json()
    assert set(body) == {"response", "masked_count"}, f"clés inattendues : {set(body)}"
    assert body["masked_count"] == 2, f"masked_count = {body['masked_count']} (attendu 2)"
    assert not TOKEN.search(body["response"]), "un token n'a pas été restauré"
    print("OK  /proxy (2 données masquées, réponse restaurée, aucun token résiduel)")


if __name__ == "__main__":
    main()
