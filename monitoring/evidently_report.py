"""Rapport Evidently sur des statistiques ANONYMES (aucun texte, aucun prompt).

Usage : .venv-monitoring/bin/python monitoring/evidently_report.py
Compare la référence à (1) un jeu de contrôle et (2) une dérive simulée.
"""
import re
import warnings
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from scipy.stats import ks_2samp

DATA = Path("monitoring/data")
REPORTS = Path("monitoring/reports")
ALPHA = 0.05
COLUMN = re.compile(r"column=([^,)]+)")


def read_drift(result) -> tuple[dict, dict[str, float]]:
    """Lit le résultat d'Evidently : résumé global et p-value de chaque colonne."""
    summary: dict = {}
    pvalues: dict[str, float] = {}
    for metric in result.dict()["metrics"]:
        name = metric["metric_name"]
        if name.startswith("DriftedColumnsCount"):
            summary = metric["value"]
        elif name.startswith("ValueDrift"):
            pvalues[COLUMN.search(name).group(1)] = float(metric["value"])
    return summary, pvalues


def run(name: str, reference: pd.DataFrame, current: pd.DataFrame) -> None:
    print(f"\n=== {name} ===")
    # Une colonne constante (compteur toujours à 0) provoque des divisions par zéro
    # dans les tests : on masque l'avertissement mais on liste ces colonnes plus bas.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
    REPORTS.mkdir(parents=True, exist_ok=True)
    result.save_html(str(REPORTS / f"{name}.html"))
    result.save_json(str(REPORTS / f"{name}.json"))

    summary, pvalues = read_drift(result)
    drifted = sorted(c for c, p in pvalues.items() if p < ALPHA)
    n_cols = len(reference.columns)
    print(f"  Evidently : {summary.get('count')} colonnes en dérive sur {n_cols}"
          f" (part : {summary.get('share')})")
    print("  colonnes   :", ", ".join(drifted) or "aucune")

    ks_drifted = sorted(
        c for c in reference.columns if ks_2samp(reference[c], current[c]).pvalue < ALPHA
    )
    print(f"  Contrôle scipy (KS, p < {ALPHA}) : {len(ks_drifted)}/{n_cols}")
    print("  désaccords avec Evidently :", ", ".join(sorted(set(ks_drifted) ^ set(drifted))) or "aucun")

    constant = [
        c for c in reference.columns if reference[c].nunique() <= 1 or current[c].nunique() <= 1
    ]
    if constant:
        print("  colonnes constantes dans un des jeux (test peu informatif) :", ", ".join(constant))
    print(f"  rapport HTML : {REPORTS / (name + '.html')}")


def main() -> None:
    reference = pd.read_csv(DATA / "reference_stats.csv")
    run("reference_vs_control", reference, pd.read_csv(DATA / "control_stats.csv"))
    run("reference_vs_drift", reference, pd.read_csv(DATA / "drift_stats.csv"))


if __name__ == "__main__":
    main()
