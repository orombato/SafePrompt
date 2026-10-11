"""Test de bout en bout : aucune donnée sensible n'atteint le LLM.

Un faux LLM (API compatible OpenAI) enregistre tout ce qu'il reçoit. On envoie des prompts
FICTIFS à l'API, puis on cherche chaque valeur sensible dans ce que le LLM a reçu.

L'API doit être lancée avec : LLM_API_KEY=mock LLM_BASE_URL=http://127.0.0.1:9999/v1 LLM_MODEL=mock
Usage : python scripts/e2e_leak_check.py [URL_API]
"""
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

API = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
MOCK_PORT = 9999
TOKEN = re.compile(r"\[[A-Z_]+_\d+\]")
received: list[str] = []

MUST_HIDE = [
    ("Rédige un e-mail pour Jean Dupont (jean.dupont@example.com, 034 12 345 67).",
     ["Jean Dupont", "jean.dupont@example.com", "034 12 345 67"]),
    ("Marie Rakoto a réglé avec la carte 4111 1111 1111 1111, IBAN FR7630006000011234567890189.",
     ["Marie Rakoto", "4111 1111 1111 1111", "FR7630006000011234567890189"]),
    ("Utilise la clé sk_test_abcdefghijklmnopqrstuvwxyz pour appeler l'API de Paul Rakoto.",
     ["sk_test_abcdefghijklmnopqrstuvwxyz", "Paul Rakoto"]),
    ("Traduis en anglais : contactez Nicolas Bernard au +261 34 12 345 67 ou au 06 12 34 56 78.",
     ["Nicolas Bernard", "+261 34 12 345 67", "06 12 34 56 78"]),
    ("Résume ce message : Alice Johnson (alice.johnson@example.org) demande un remboursement.",
     ["Alice Johnson", "alice.johnson@example.org"]),
    ("La commande est prête.", []),
]

# Limites connues ou possibles : rapportées, mais elles ne font pas échouer le test.
RISKY = [
    ("Contactez Hélène Müller à helene@example.com.", ["Hélène Müller", "helene@example.com"]),
    ("Mon voisin Andry Rasolofo habite à Toamasina.", ["Andry Rasolofo"]),
    ("Appelez le 035 12 345 67.", ["035 12 345 67"]),
    ("Appelez le 0912345678.", ["0912345678"]),
]


class MockLLM(BaseHTTPRequestHandler):
    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8")
        received.append(raw)
        user = json.loads(raw)["messages"][-1]["content"]
        body = json.dumps({"choices": [{"message": {"content": f"Bien reçu : {user}"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def seen_by_llm(raw: str) -> str:
    """Corps brut + messages décodés (les accents peuvent être échappés dans le JSON)."""
    messages = json.loads(raw)["messages"]
    return raw + "\n" + "\n".join(m["content"] for m in messages)


def wait_for_api(timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if httpx.get(f"{API}/health", timeout=3).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    sys.exit(f"ECHEC : l'API ne répond pas sur {API}")


def send(prompt: str, headers: dict) -> tuple[httpx.Response, list[str]]:
    before = len(received)
    response = httpx.post(f"{API}/proxy", json={"prompt": prompt}, headers=headers, timeout=180)
    return response, received[before:]


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", MOCK_PORT), MockLLM)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    wait_for_api()
    key = os.getenv("SAFEPROMPT_API_KEY")
    headers = {"X-API-Key": key} if key else {}

    failures = 0
    checked = 0
    print("=== Garanties (un échec fait échouer le test) ===")
    for prompt, secrets in MUST_HIDE:
        response, sent = send(prompt, headers)
        if response.status_code != 200 or len(sent) != 1:
            print(f"ECHEC  statut {response.status_code}, {len(sent)} requête(s) reçue(s) par le faux LLM"
                  " (l'API utilise-t-elle bien LLM_BASE_URL=http://127.0.0.1:9999/v1 ?)")
            failures += 1
            continue
        text = seen_by_llm(sent[0])
        leaked = [s for s in secrets if s in text]
        answer = response.json()["response"]
        restored = all(s in answer for s in secrets)
        no_token = not TOKEN.search(answer)
        has_instruction = "EXACTEMENT" in text
        ok = not leaked and restored and no_token and has_instruction
        checked += len(secrets)
        failures += 0 if ok else 1
        print(f"{'OK    ' if ok else 'ECHEC '} {len(secrets)} valeur(s) | fuite : {leaked or 'aucune'}"
              f" | restaurées : {restored} | token résiduel : {not no_token}")

    print("\n=== Limites connues ou possibles (information seulement) ===")
    for prompt, secrets in RISKY:
        _, sent = send(prompt, headers)
        text = seen_by_llm(sent[0]) if sent else ""
        for secret in secrets:
            print(f"{'FUITE   ' if secret in text else 'protégé '} {secret[:3]}{'*' * max(len(secret) - 3, 0)}")

    print(f"\n{checked} valeurs sensibles vérifiées, {failures} échec(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
