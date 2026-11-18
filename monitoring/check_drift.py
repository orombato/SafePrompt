"""Vérifie la dérive des requêtes réelles par rapport à la référence, via Evidently.

Lit /monitoring/export (statistiques anonymes, aucun texte) sur une instance SafePrompt
et le compare à monitoring/data/reference_stats.csv. Calcule aussi latence et taux d'erreur.
Avec --retrain, relance le réentraînement (avec garde anti-régression) si la dérive dépasse
le seuil.

Usage : .venv-monitoring/bin/python monitoring/check_drift.py --url URL [--retrain] [--dry-run]
Variable d'environnement requise : SAFEPROMPT_API_KEY
"""
import argparse
import io
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import httpx
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidently_report import read_drift

REFERENCE = Path("monitoring/data/reference_stats.csv")
MIN_ROWS = 30
DRIFT_SHARE_THRESHOLD = 0.5  # part de colonnes en dérive au-delà de laquelle on agit
PYTHON_PROJECT = Path(".venv/bin/python")
RETRAIN_MODULE = "src.training.retrain_from_feedback"


def fetch_csv(url: str, path: str, api_key: str) -> str:
    response = httpx.get(
        url.rstrip("/") + path, headers={"X-API-Key": api_key}, timeout=60
    )
    response.raise_for_status()
    return response.text


def load_export(csv_text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(csv_text))


def check_drift(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    stat_columns = [c for c in reference.columns if c not in ("ts", "status", "duration_ms")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = Report([DataDriftPreset()]).run(
            current_data=current[stat_columns], reference_data=reference[stat_columns]
        )
    summary, pvalues = read_drift(result)
    drifted = sorted(c for c, p in pvalues.items() if p < 0.05)
    return {"share": summary.get("share", 0.0) or 0.0, "count": summary.get("count", 0), "drifted": drifted}


def infra_summary(current: pd.DataFrame) -> dict:
    return {
        "n_requests": len(current),
        "avg_latency_ms": round(current["duration_ms"].mean(), 1),
        "p95_latency_ms": round(current["duration_ms"].quantile(0.95), 1),
        "error_rate": round((current["status"] >= 400).mean(), 4),
    }


def trigger_retrain(url: str, api_key: str, dry_run: bool) -> int:
    feedback_csv = fetch_csv(url, "/feedback/export", api_key)
    import json

    records = json.loads(feedback_csv)["records"] if feedback_csv.strip().startswith("{") else []
    if not records:
        print("Pas de feedback disponible : réentraînement sauté")
        return 0

    with tempfile.NamedTemporaryFile(
        "w", suffix=".jsonl", delete=False, encoding="utf-8"
    ) as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
        feedback_path = file.name

    cmd = [str(PYTHON_PROJECT), "-m", RETRAIN_MODULE, "--feedback", feedback_path]
    if dry_run:
        cmd.append("--dry-run")
    print("Lancement du réentraînement :", " ".join(cmd))
    result = subprocess.run(cmd, check=False)
    Path(feedback_path).unlink(missing_ok=True)
    return result.returncode


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="URL de l'instance SafePrompt")
    parser.add_argument("--retrain", action="store_true", help="réentraîner si dérive détectée")
    parser.add_argument("--dry-run", action="store_true", help="réentraînement en mode essai")
    args = parser.parse_args(argv)

    api_key = os.environ.get("SAFEPROMPT_API_KEY", "")
    if not api_key:
        print("ECHEC : la variable SAFEPROMPT_API_KEY doit être définie", file=sys.stderr)
        return 2

    csv_text = fetch_csv(args.url, "/monitoring/export", api_key)
    current = load_export(csv_text)
    if len(current) < MIN_ROWS:
        print(f"Pas assez de données : {len(current)} requête(s) journalisée(s), {MIN_ROWS} requises")
        return 0

    reference = pd.read_csv(REFERENCE)
    drift = check_drift(reference, current)
    infra = infra_summary(current)

    print(f"Requêtes analysées : {infra['n_requests']}")
    print(f"Latence moyenne : {infra['avg_latency_ms']} ms | p95 : {infra['p95_latency_ms']} ms")
    print(f"Taux d'erreur HTTP (>=400) : {infra['error_rate'] * 100:.1f} %")
    print(f"Dérive Evidently : {drift['count']} colonne(s) sur part {drift['share']:.2f}")
    print("Colonnes en dérive :", ", ".join(drift["drifted"]) or "aucune")

    if drift["share"] >= DRIFT_SHARE_THRESHOLD:
        print(f"SEUIL DEPASSE ({drift['share']:.2f} >= {DRIFT_SHARE_THRESHOLD})")
        if args.retrain:
            return trigger_retrain(args.url, api_key, args.dry_run)
        print("Réentraînement non demandé (ajoutez --retrain pour le déclencher)")
    else:
        print("Pas de dérive significative : rien à faire")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
