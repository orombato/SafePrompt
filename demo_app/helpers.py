"""Fonctions pures de la démo Streamlit (aucun import streamlit, facilement testables).

Toutes les données utilisées ici sont FICTIVES : aucun texte ni aucune valeur réelle
n'est envoyé à l'API pour simuler le drift ou le feedback (uniquement des nombres et
des FORMES de données).
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_API_URL = os.getenv("SAFEPROMPT_API_URL", "http://127.0.0.1:8000").rstrip("/")
DEFAULT_API_KEY = os.getenv("SAFEPROMPT_API_KEY", "")
DRIFT_THRESHOLD = 0.2
MIN_ROWS = 30
TIMEOUT = 120.0

FAKE_FIRST_NAMES = ["Alice", "Camille", "Nadia", "Luc", "Sami", "Inès"]
FAKE_LAST_NAMES = ["Exemple", "Démonstration", "Fictif", "Test"]
# Formes FICTIVES de noms manqués : servent à démontrer la boucle sans dégrader
# le modèle (aucune valeur réelle, uniquement la forme L = lettre).
FICTIONAL_FEEDBACK = [
    {"error_type": "missed", "entity_type": "PERSON", "shape": "LLLL LLLLLLL"},
    {"error_type": "missed", "entity_type": "PERSON", "shape": "LLL LLLL"},
]


def headers(api_key: str | None = None) -> dict[str, str]:
    key = api_key if api_key is not None else DEFAULT_API_KEY
    return {"X-API-Key": key} if key else {}


def api_request(
    method: str,
    path: str,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    **kwargs,
) -> httpx.Response:
    """Appelle l'API FastAPI avec une erreur lisible en cas d'échec."""
    url = (base_url or DEFAULT_API_URL).rstrip("/") + path
    try:
        response = httpx.request(
            method,
            url,
            headers={**headers(api_key), **kwargs.pop("headers", {})},
            timeout=TIMEOUT,
            **kwargs,
        )
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Impossible de joindre l'API ({url}) : {exc}") from exc
    if response.status_code >= 400:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"HTTP {response.status_code} sur {path} : {detail}")
    return response


def build_prompt(
    n_words: int = 18,
    digit_ratio: float = 0.0,
    include_person: bool = True,
    include_email: bool = False,
    include_phone: bool = False,
    seed: int = 5,
) -> str:
    """Construit un prompt fictif reproductible à partir des curseurs de la démo."""
    rng = random.Random(seed)
    filler = [
        "bonjour", "merci", "dossier", "rapport", "réunion", "demain",
        "service", "client", "document", "confirmation", "project", "équipe",
    ]
    words = [rng.choice(filler) for _ in range(max(4, n_words))]
    if digit_ratio > 0:
        n_digits = int(len(words) * digit_ratio)
        for index in range(n_digits):
            words[index] = f"REF{rng.randint(100, 999)}"
    if include_person:
        person = f"{rng.choice(FAKE_FIRST_NAMES)} {rng.choice(FAKE_LAST_NAMES)}"
        words.insert(0, person)
    if include_email:
        words.append("alice.exemple@example.org")
    if include_phone:
        words.append("032 00 00 00")
    text = " ".join(words) + "."
    return text[0].upper() + text[1:]


def fetch_status(base_url: str | None = None, api_key: str | None = None) -> dict:
    return api_request("GET", "/demo/status", base_url=base_url, api_key=api_key).json()


def fetch_glossary(base_url: str | None = None, api_key: str | None = None) -> dict:
    return api_request("GET", "/demo/glossary", base_url=base_url, api_key=api_key).json()


def predict(prompt: str, base_url: str | None = None, api_key: str | None = None) -> dict:
    """Appelle /proxy et, si disponible, /analyze (second avis du modèle)."""
    proxy = api_request(
        "POST", "/proxy", base_url=base_url, api_key=api_key, json={"prompt": prompt}
    ).json()
    out: dict = {"proxy": proxy, "analyze": None, "analyze_error": None}
    try:
        out["analyze"] = api_request(
            "POST", "/analyze", base_url=base_url, api_key=api_key, json={"prompt": prompt}
        ).json()
    except RuntimeError as exc:
        out["analyze_error"] = str(exc)
    return out


def inject_drift(
    n: int = 40,
    intensity: float = 4.0,
    base_url: str | None = None,
    api_key: str | None = None,
) -> dict:
    """Envoie un lot de statistiques artificiellement décalées (aucun texte)."""
    return api_request(
        "POST",
        "/demo/inject-drift",
        base_url=base_url,
        api_key=api_key,
        json={"n": n, "intensity": intensity},
    ).json()


def evaluate_drift(
    base_url: str | None = None,
    api_key: str | None = None,
    *,
    threshold: float = DRIFT_THRESHOLD,
    min_rows: int = MIN_ROWS,
) -> dict:
    """Récupère /monitoring/export et calcule la dérive Evidently + infra."""
    import pandas as pd

    from monitoring import check_drift

    csv_text = api_request(
        "GET", "/monitoring/export", base_url=base_url, api_key=api_key
    ).text
    current = check_drift.load_export(csv_text)
    out: dict = {
        "n_rows": len(current),
        "drift": None,
        "infra": None,
        "alert": False,
        "message": f"Pas assez de données : {len(current)} ligne(s), {min_rows} requises",
    }
    if len(current) < min_rows:
        return out

    reference = pd.read_csv(check_drift.REFERENCE)
    drift = check_drift.check_drift(reference, current)
    infra = check_drift.infra_summary(current)
    alert = drift["share"] >= threshold
    out.update(
        {
            "drift": drift,
            "infra": infra,
            "alert": alert,
            "message": (
                f"Dérive Evidently : {drift['share']:.0%} ({drift['count']} colonnes) "
                f"| seuil {threshold:.0%} → {'ALERTE' if alert else 'OK'}"
            ),
        }
    )
    return out


def seed_feedback(base_url: str | None = None, api_key: str | None = None) -> int:
    """Ajoute quelques formes FICTIVES si le journal de feedback est vide."""
    summary = api_request(
        "GET", "/feedback/summary", base_url=base_url, api_key=api_key
    ).json()
    if summary.get("total", 0) > 0:
        return 0
    added = 0
    for item in FICTIONAL_FEEDBACK:
        api_request("POST", "/feedback", base_url=base_url, api_key=api_key, json=item)
        added += 1
    return added


def reload_model(base_url: str | None = None, api_key: str | None = None) -> dict:
    return api_request(
        "POST", "/demo/reload-model", base_url=base_url, api_key=api_key
    ).json()


def run_retrain_loop(
    base_url: str | None = None,
    api_key: str | None = None,
    *,
    threshold: float = DRIFT_THRESHOLD,
    min_rows: int = MIN_ROWS,
    n_inject: int = 40,
    intensity: float = 4.0,
) -> dict:
    """Déclenche le cycle complet de l'étape 6.2 et retourne les statuts + métriques."""
    import retrain_pipeline

    url = (base_url or DEFAULT_API_URL).rstrip("/")
    key = api_key if api_key is not None else DEFAULT_API_KEY
    status_before = fetch_status(url, key)
    steps: list[str] = ["1. Statut initial récupéré"]

    before = evaluate_drift(url, key, threshold=threshold, min_rows=min_rows)
    injected = False
    if before["n_rows"] < min_rows or (before["drift"] and before["drift"]["share"] < threshold):
        batch = inject_drift(n_inject, intensity, url, key)
        before = evaluate_drift(url, key, threshold=threshold, min_rows=min_rows)
        injected = True
        steps.append(
            f"2. Lot décalé injecté ({batch['added']} lignes) pour déclencher la dérive"
        )
    else:
        steps.append("2. Dérive déjà présente dans le journal de production")

    feedback_added = seed_feedback(url, key)
    steps.append(
        f"3. Feedback fictif : {feedback_added} forme(s) ajoutée(s) pour le réentraînement"
    )

    payload = retrain_pipeline.run(
        url,
        retrain=True,
        dry_run=False,
        threshold=threshold,
        min_rows=min_rows,
        api_key=key,
    )
    steps.append(f"4. Boucle 6.2 : {payload['action']} — {payload['message']}")

    status_after = status_before
    if payload.get("promoted"):
        try:
            status_after = reload_model(url, key)
            steps.append("5. Modèle rechargé par l'API (models/model.pkl mis à jour)")
        except RuntimeError as exc:
            steps.append(f"5. Modèle promu mais rechargement API impossible : {exc}")

    return {
        "steps": steps,
        "auto_injected": injected,
        "drift_before": before,
        "feedback_added": feedback_added,
        "pipeline": payload,
        "status_before": status_before,
        "status_after": status_after,
        "promoted": bool(payload.get("promoted")),
        "message": payload["message"],
    }
