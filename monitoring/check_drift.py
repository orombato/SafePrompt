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
import json
import os
import re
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

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "monitoring" / "data" / "reference_stats.csv"
MIN_ROWS = 30
DRIFT_SHARE_THRESHOLD = 0.2  # part de colonnes en dérive (plan MLOps : 20 %)
PYTHON_PROJECT = ROOT / ".venv" / "bin" / "python"
RETRAIN_MODULE = "src.training.retrain_from_feedback"
F1_PATTERN = re.compile(r"ancien\s+([\d.]+)\s*\|\s*nouveau\s+([\d.]+)")

# Résultat du dernier réentraînement (utilisé par retrain_pipeline.py et la démo).
LAST_RETRAIN_OUTPUT = ""
LAST_METRICS: dict = {}


def parse_retrain_metrics(output: str) -> dict:
    """Extrait les métriques avant/après du journal de retrain_from_feedback.py."""
    match = F1_PATTERN.search(output)
    metrics: dict = {"promoted": "PROMU :" in output}
    if match:
        metrics["f1_before"] = float(match.group(1))
        metrics["f1_after"] = float(match.group(2))
        metrics["f1_delta"] = round(metrics["f1_after"] - metrics["f1_before"], 4)
    if "NON PROMU" in output:
        metrics["promoted"] = False
    return metrics


def fetch_csv(url: str, path: str, api_key: str) -> str:
    headers = {"X-API-Key": api_key} if api_key else {}
    response = httpx.get(
        url.rstrip("/") + path, headers=headers, timeout=60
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
    return {
        "share": float(summary.get("share", 0.0) or 0.0),
        "count": int(summary.get("count", 0) or 0),
        "drifted": drifted,
    }


def infra_summary(current: pd.DataFrame) -> dict:
    return {
        "n_requests": len(current),
        "avg_latency_ms": round(float(current["duration_ms"].mean()), 1),
        "p95_latency_ms": round(float(current["duration_ms"].quantile(0.95)), 1),
        "error_rate": round(float((current["status"] >= 400).mean()), 4),
    }


def trigger_retrain(url: str, api_key: str, dry_run: bool) -> int:
    global LAST_RETRAIN_OUTPUT, LAST_METRICS
    LAST_RETRAIN_OUTPUT = ""
    LAST_METRICS = {}

    feedback_csv = fetch_csv(url, "/feedback/export", api_key)
    records = json.loads(feedback_csv).get("records", []) if feedback_csv.strip().startswith("{") else []
    if not records:
        message = "Pas de feedback disponible : réentraînement sauté"
        LAST_RETRAIN_OUTPUT = message
        LAST_METRICS = {"reason": "no_feedback", "promoted": False}
        print(message)
        return 0

    with tempfile.NamedTemporaryFile(
        "w", suffix=".jsonl", delete=False, encoding="utf-8"
    ) as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        feedback_path = file.name

    python = str(PYTHON_PROJECT) if PYTHON_PROJECT.exists() else sys.executable
    cmd = [python, "-m", RETRAIN_MODULE, "--feedback", feedback_path]
    if dry_run:
        cmd.append("--dry-run")
    print("Lancement du réentraînement :", " ".join(cmd))
    try:
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    finally:
        Path(feedback_path).unlink(missing_ok=True)

    LAST_RETRAIN_OUTPUT = (result.stdout or "") + (result.stderr or "")
    print(LAST_RETRAIN_OUTPUT.strip())
    LAST_METRICS = parse_retrain_metrics(LAST_RETRAIN_OUTPUT)
    if dry_run:
        LAST_METRICS["promoted"] = False
        LAST_METRICS["dry_run"] = True
    return result.returncode


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="URL de l'instance SafePrompt")
    parser.add_argument("--retrain", action="store_true", help="réentraîner si dérive détectée")
    parser.add_argument("--dry-run", action="store_true", help="réentraînement en mode essai")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DRIFT_SHARE_THRESHOLD,
        help="part de colonnes en dérive qui déclenche l'alerte (défaut : 0.2)",
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=MIN_ROWS,
        help="nombre minimal de requêtes journalisées",
    )
    args = parser.parse_args(argv)

    api_key = os.environ.get("SAFEPROMPT_API_KEY", "")
    csv_text = fetch_csv(args.url, "/monitoring/export", api_key)
    current = load_export(csv_text)
    if len(current) < args.min_rows:
        print(
            f"Pas assez de données : {len(current)} requête(s) journalisée(s), "
            f"{args.min_rows} requises"
        )
        return 0

    reference = pd.read_csv(REFERENCE)
    drift = check_drift(reference, current)
    infra = infra_summary(current)

    print(f"Requêtes analysées : {infra['n_requests']}")
    print(f"Latence moyenne : {infra['avg_latency_ms']} ms | p95 : {infra['p95_latency_ms']} ms")
    print(f"Taux d'erreur HTTP (>=400) : {infra['error_rate'] * 100:.1f} %")
    print(f"Dérive Evidently : {drift['count']} colonne(s) sur part {drift['share']:.2f}")
    print("Colonnes en dérive :", ", ".join(drift["drifted"]) or "aucune")

    if drift["share"] >= args.threshold:
        print(f"SEUIL DEPASSE ({drift['share']:.2f} >= {args.threshold})")
        if args.retrain:
            return trigger_retrain(args.url, api_key, args.dry_run)
        print("Réentraînement non demandé (ajoutez --retrain pour le déclencher)")
    else:
        print("Pas de dérive significative : rien à faire")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
