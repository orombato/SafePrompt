"""Parcours de vérification complet pour le correcteur, sans clic.

Rejoue par HTTP les 3 étapes de la démonstration : prédiction/masquage,
détection de dérive Evidently et boucle 6.2 (DVC -> scikit-learn -> MLflow ->
models/model.pkl avec garde anti-régression). Données fictives uniquement.

Usage :
  SAFEPROMPT_API_KEY=<clé> python scripts/verify_demo.py [URL]
  (défaut : http://127.0.0.1:8000 ; fonctionne aussi sur l'URL Render publique)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from demo_app import helpers


def main() -> int:
    url = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.getenv("SAFEPROMPT_API_URL", "http://127.0.0.1:8000")
    ).rstrip("/")
    key = os.getenv("SAFEPROMPT_API_KEY", "")
    checks = 0

    print(f"Cible : {url}\n")

    # 1. État de l'API et du modèle
    status = helpers.fetch_status(url, key)
    checks += 1
    print(
        f"[1/5] API {status.get('status')} | demo={status.get('demo_enabled')} "
        f"| /analyze={status.get('analyze_enabled')}"
    )
    print(f"      modèle sha256 : {status.get('model', {}).get('sha256', '?')}")

    # 2. Prédiction : masquage local, appel LLM fictif, restitution
    prompt = helpers.build_prompt(
        n_words=18, include_person=True, include_email=True, seed=5
    )
    prediction = helpers.predict(prompt, url, key)
    proxy = prediction["proxy"]
    masked = proxy["masked_count"]
    assert masked > 0, "Aucune entité masquée : /proxy ne détecte rien"
    checks += 1
    print(f"[2/5] /proxy : {masked} entité(s) masquée(s) puis restituée(s)")
    if prediction["analyze"]:
        verdict = prediction["analyze"]
        print(f"      /analyze : {verdict['verdict']} (confiance {verdict['confidence']})")
    elif prediction["analyze_error"]:
        print(f"      /analyze indisponible : {prediction['analyze_error']}")

    # 3. Injection de statistiques anonymes décalées
    if status.get("demo_enabled"):
        batch = helpers.inject_drift(40, 4.0, url, key)
        print(f"[3/5] /demo/inject-drift : {batch['added']} ligne(s) de stats anonymes")
    else:
        print("[3/5] /demo/inject-drift désactivé : utilisation du journal existant")
    checks += 1

    # 4. Calcul Evidently face à la référence
    drift = helpers.evaluate_drift(url, key)
    assert drift.get("drift"), f"Dérive non calculée : {drift.get('message')}"
    d = drift["drift"]
    infra = drift["infra"] or {}
    checks += 1
    print(
        f"[4/5] Evidently : {d['share']:.0%} ({d['count']} colonnes) "
        f"| seuil 20 % | alerte={drift['alert']}"
    )
    print(
        f"      p95={infra.get('p95_latency_ms')} ms "
        f"| taux d'erreur={infra.get('error_rate')}"
    )

    # 5. Boucle complète 6.2 : DVC -> sklearn -> MLflow -> modèle promu
    loop = helpers.run_retrain_loop(url, key)
    checks += 1
    print("[5/5] Boucle 6.2 :")
    for step in loop["steps"]:
        print(f"      {step}")
    metrics = loop["pipeline"].get("metrics", {})
    if "f1_before" in metrics and "f1_after" in metrics:
        print(f"      F1 macro : {metrics['f1_before']:.4f} -> {metrics['f1_after']:.4f}")
    print(f"      promu : {loop['promoted']}")

    print(f"\nVérification terminée : {checks}/{checks} contrôles OK (données fictives).")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, AssertionError) as exc:
        print(f"ECHEC : {exc}", file=sys.stderr)
        raise SystemExit(1) from None
