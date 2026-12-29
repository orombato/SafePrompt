"""Étape 6.2 — boucle de rétroaction (Feedback Loop).

1. Récupère les statistiques anonymes journalisées par l'API (/monitoring/export).
2. Mesure le data drift avec Evidently AI face à monitoring/data/reference_stats.csv.
3. Si plus de 20 % des colonnes dérivent : crée une nouvelle version du dataset avec
   DVC, réentraîne (scikit-learn via dvc repro), enregistre dans MLflow et met à
   jour models/model.pkl (avec garde anti-régression sur le F1 macro).

Usage :
  PYTHONPATH=. .venv-monitoring/bin/python retrain_pipeline.py --url http://127.0.0.1:8000
  PYTHONPATH=. .venv-monitoring/bin/python retrain_pipeline.py --url http://127.0.0.1:8000 --retrain
  PYTHONPATH=. .venv-monitoring/bin/python retrain_pipeline.py --url http://127.0.0.1:8000 --retrain --json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DRIFT_SHARE_THRESHOLD = 0.2
MIN_ROWS = 30
REFERENCE = ROOT / "monitoring" / "data" / "reference_stats.csv"
PRODUCTION_DATASET = ROOT / "data" / "feedback" / "production_stats.csv"


def _drift_mod():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "monitoring"))
    from monitoring import check_drift as mod

    return mod


def dvc_snapshot_message(share: float) -> str:
    return (
        f"Nouvelle version dataset (DVC) déclenchée : dérive {share:.0%} "
        f"des colonnes (seuil {DRIFT_SHARE_THRESHOLD:.0%})"
    )


def snapshot_dataset_dvc(current, path: Path | None = None) -> dict:
    """Enregistre le lot de production comme nouvelle version du dataset suivie par DVC."""
    target = path or PRODUCTION_DATASET
    target.parent.mkdir(parents=True, exist_ok=True)
    current.to_csv(target, index=False)
    relative = target.relative_to(ROOT) if target.is_relative_to(ROOT) else target
    result = subprocess.run(
        [sys.executable, "-m", "dvc", "add", str(relative)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "path": str(relative),
        "rows": len(current),
        "versioned": result.returncode == 0,
        "detail": (result.stdout + result.stderr).strip()[-400:],
    }


def run(
    url: str,
    retrain: bool,
    dry_run: bool,
    threshold: float,
    min_rows: int,
    api_key: str | None = None,
) -> dict:
    """Exécute la boucle 6.2 et retourne un dict sérialisable (JSON pour la démo)."""
    import pandas as pd

    drift_mod = _drift_mod()
    api_key = api_key if api_key is not None else os.environ.get("SAFEPROMPT_API_KEY", "")
    current = drift_mod.load_export(drift_mod.fetch_csv(url, "/monitoring/export", api_key))
    result: dict = {
        "n_rows": len(current),
        "drift": None,
        "infra": None,
        "dvc_snapshot": None,
        "metrics": {},
        "action": "insufficient_data",
        "promoted": False,
    }
    if len(current) < min_rows:
        result["message"] = (
            f"Pas assez de données : {len(current)} ligne(s), {min_rows} requises"
        )
        return result

    reference = pd.read_csv(REFERENCE)
    drift = drift_mod.check_drift(reference, current)
    infra = drift_mod.infra_summary(current)
    result["drift"] = drift
    result["infra"] = infra
    result["message"] = (
        f"Dérive {drift['share']:.0%} ({drift['count']} colonnes) | "
        f"p95 {infra['p95_latency_ms']} ms | erreurs {infra['error_rate']:.1%}"
    )

    if drift["share"] < threshold:
        result["action"] = "ok"
        return result

    result["action"] = "drift_alert"
    result["message"] = dvc_snapshot_message(drift["share"])
    if not retrain:
        result["message"] += " — passez --retrain pour lancer DVC + sklearn + MLflow"
        return result

    # Étape 1 : nouvelle version du dataset de production (DVC)
    result["dvc_snapshot"] = snapshot_dataset_dvc(current)

    # Étape 2 : dvc repro (sklearn + MLflow) + garde anti-régression + models/model.pkl
    code = drift_mod.trigger_retrain(url, api_key, dry_run)
    metrics = getattr(drift_mod, "LAST_METRICS", {}) or {}
    result["metrics"] = metrics
    result["retrain_exit"] = code

    if code != 0:
        result["action"] = "retrain_failed"
        result["message"] = "Le réentraînement a échoué (consultez les logs du pipeline)"
    elif metrics.get("reason") == "no_feedback":
        result["action"] = "retrain_skipped"
        result["message"] += " — aucun feedback : réentraînement sauté"
    elif dry_run:
        result["action"] = "retrain_skipped"
        result["message"] += " — mode essai : modèle restauré"
    elif metrics.get("promoted") is False:
        result["action"] = "retrain_skipped"
        result["message"] += " — régression détectée : modèle restauré"
    else:
        result["action"] = "retrained"
        result["promoted"] = True
        f1_before = metrics.get("f1_before")
        f1_after = metrics.get("f1_after")
        score = (
            f" | F1 {f1_before:.4f} → {f1_after:.4f}"
            if f1_before is not None and f1_after is not None
            else ""
        )
        result["message"] += f" — modèle promu{score}"
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--threshold", type=float, default=DRIFT_SHARE_THRESHOLD)
    parser.add_argument("--min-rows", type=int, default=MIN_ROWS)
    parser.add_argument("--json", action="store_true", help="sortie JSON (démo Streamlit)")
    args = parser.parse_args(argv)

    payload = run(args.url, args.retrain, args.dry_run, args.threshold, args.min_rows)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, default=str))
    else:
        print(payload["message"])
        print("action :", payload["action"])
    if payload["action"] in {"retrained", "ok", "drift_alert", "insufficient_data", "retrain_skipped"}:
        return 0
    return int(payload.get("retrain_exit") or 1)


if __name__ == "__main__":
    raise SystemExit(main())
