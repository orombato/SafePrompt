"""Boucle de rétroaction : feedback -> exemples fictifs -> dvc repro -> promotion conditionnelle.

Le nouveau modèle n'est gardé que si son F1 macro sur le jeu de test ne baisse pas.
Sinon, tous les fichiers suivis sont restaurés. --dry-run restaure toujours.

Usage : PYTHONPATH=. python -m src.training.retrain_from_feedback [--feedback FICHIER] [--dry-run]
"""
import argparse
import csv
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from src.feedback import FeedbackStore, get_store
from src.training.feedback_examples import build_examples, write_csv

MODEL = Path("src/detection/model.pkl")
PUBLISHED = Path("models/model.pkl")
TEST = Path("data/processed/test.csv")
FEEDBACK_CSV = Path("data/feedback/feedback_examples.csv")
TRACKED = [
    MODEL,
    PUBLISHED,
    Path("data/processed/train.csv"),
    TEST,
    FEEDBACK_CSV,
    Path("dvc.lock"),
]
RAW_DATA = Path("data/raw/sensitive_data.csv")
RAW_FIXTURE = Path("data/raw/sensitive_data_fixture.csv")


def to_binary(label: str) -> str:
    return "PERSON" if label == "PERSON" else "NON_PERSON"


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    """F1 macro binaire sans importer numpy/pandas (empreinte mémoire réduite)."""
    scores = []
    for label in ("PERSON", "NON_PERSON"):
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
        denom = 2 * tp + fp + fn
        scores.append(2 * tp / denom if denom else 0.0)
    return sum(scores) / len(scores)


def evaluate(model_path: Path, test_path: Path | None = None) -> float:
    """F1 macro d'un modèle sur le jeu de test (fichier produit par notre pipeline)."""
    with Path(model_path).open("rb") as file:
        model = pickle.load(file)
    with Path(test_path or TEST).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    predictions = model.predict([row["text"] for row in rows])
    return macro_f1([to_binary(row["label"]) for row in rows], list(predictions))


def should_promote(old_f1: float, new_f1: float, tolerance: float = 0.0) -> bool:
    return new_f1 >= old_f1 - tolerance


def run_repro() -> None:
    # dvc.yaml utilise `python ...` : on met l'interpréteur courant en tête du PATH
    # pour que `dvc repro` fonctionne aussi sans venv activé (hôte ou container).
    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"

    # Sur les petits conteneurs (plan gratuit Render, 512 Mo), on exécute les
    # étapes du pipeline puis `dvc commit` : DVC n'est pas résident en mémoire
    # pendant l'entraînement scikit-learn / MLflow.
    if os.getenv("SAFEPROMPT_LITE_PIPELINE") == "1":
        for cmd in (
            [sys.executable, "src/training/prepare_data.py"],
            [sys.executable, "src/training/train_mlflow.py"],
            [sys.executable, "-m", "dvc", "commit", "--force", "dvc.yaml"],
        ):
            result = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
            if result.returncode != 0:
                print(result.stdout[-800:])
                print(result.stderr[-800:])
                raise SystemExit("pipeline léger a échoué : fichiers restaurés par l'appelant")
        return

    result = subprocess.run(
        [sys.executable, "-m", "dvc", "repro"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if result.returncode != 0:
        print(result.stdout[-800:])
        print(result.stderr[-800:])
        raise SystemExit("dvc repro a échoué : fichiers restaurés par l'appelant")


def _backup_dest(backup: Path, path: Path) -> Path:
    dest = backup / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def restore(backup: Path) -> None:
    for path in TRACKED:
        saved = backup / path
        if saved.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(saved, path)


def ensure_baseline_artifacts() -> None:
    """Matérialise les artefacts DVC absents d'un déploiement neuf (image Docker sans cache DVC).

    La copie git-versionnée du dataset brut a le même md5 que l'output DVC :
    `dvc repro` régénère alors les splits et le modèle sans accéder au remote local.
    """
    if not RAW_DATA.exists() and RAW_FIXTURE.exists():
        RAW_DATA.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RAW_FIXTURE, RAW_DATA)
    if not MODEL.exists() or not TEST.exists():
        print("Artefacts DVC absents : matérialisation initiale (dvc repro)")
        run_repro()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feedback", help="journal de feedback (défaut : celui de l'API)")
    parser.add_argument("--dry-run", action="store_true", help="tout faire puis tout restaurer")
    args = parser.parse_args(argv)

    store = FeedbackStore(args.feedback) if args.feedback else get_store()
    records = store.records()
    if not records:
        print("Aucun feedback : rien à faire")
        return 0

    ensure_baseline_artifacts()
    backup = Path(tempfile.mkdtemp())
    for path in TRACKED:
        if path.exists():
            shutil.copy2(path, _backup_dest(backup, path))

    try:
        # Les deux modèles sont évalués sur le MÊME jeu de test (avant dvc repro),
        # sinon un changement de split fausserait la garde anti-régression.
        baseline_test = backup / TEST
        baseline_model = backup / MODEL if (backup / MODEL).exists() else PUBLISHED
        old_f1 = evaluate(baseline_model, baseline_test)
        rows, skipped = build_examples(records)
        write_csv(rows, FEEDBACK_CSV)
        print(f"{len(records)} feedback -> {len(rows)} exemples fictifs ({skipped} sans forme)")
        run_repro()
        new_f1 = evaluate(MODEL, baseline_test)
    except BaseException:
        restore(backup)
        raise

    promote = should_promote(old_f1, new_f1) and not args.dry_run
    print(f"F1 macro sur le jeu de test : ancien {old_f1:.4f} | nouveau {new_f1:.4f}")
    if promote:
        PUBLISHED.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(MODEL, PUBLISHED)
        print("PROMU : le nouveau modèle est gardé (pensez à commiter dvc.lock et data/feedback/)")
        print(f"Copie publiée : {PUBLISHED}")
    else:
        restore(backup)
        raison = "mode essai" if args.dry_run else "le F1 baisse"
        print(f"NON PROMU ({raison}) : fichiers d'origine restaurés")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
