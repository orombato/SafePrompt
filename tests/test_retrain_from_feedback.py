import pickle
from pathlib import Path

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.feedback import FeedbackStore
from src.training import retrain_from_feedback as rf

TEXTS = [
    "Contactez Jean Dupont", "Marie Rakoto est cliente", "Paul Martin travaille ici",
    "La commande est prête", "Votre compte est actif", "Le document est disponible",
]
LABELS = ["PERSON", "PERSON", "PERSON", "NON_PERSON", "NON_PERSON", "NON_PERSON"]

GOOD = Pipeline(
    [("tfidf", TfidfVectorizer()), ("classifier", LogisticRegression(C=100, max_iter=1000, random_state=42))]
).fit(TEXTS, LABELS)
BAD = Pipeline(
    [("tfidf", TfidfVectorizer()), ("classifier", DummyClassifier(strategy="constant", constant="NON_PERSON"))]
).fit(TEXTS, LABELS)


def _dump(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(model))


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Mini-projet isolé : les chemins relatifs du script pointent vers tmp_path."""
    monkeypatch.chdir(tmp_path)
    _dump(GOOD, Path("src/detection/model.pkl"))
    Path("data/processed").mkdir(parents=True)
    frame = pd.DataFrame({"text": TEXTS, "label": LABELS})
    frame.to_csv("data/processed/test.csv", index=False)
    frame.to_csv("data/processed/train.csv", index=False)
    Path("data/feedback").mkdir(parents=True)
    Path("data/feedback/feedback_examples.csv").write_text("text,label,source\n")
    Path("dvc.lock").write_text("ancien\n")
    FeedbackStore(tmp_path / "fb.jsonl").add("missed", "PHONE", "DDD DD DDD DD")
    return str(tmp_path / "fb.jsonl")


def test_should_promote_rules():
    assert rf.should_promote(0.9, 0.9)
    assert rf.should_promote(0.9, 0.95)
    assert not rf.should_promote(0.9, 0.85)
    assert rf.should_promote(0.9, 0.85, tolerance=0.1)


def test_evaluate_ranks_models(project):
    _dump(BAD, Path("bad.pkl"))
    assert rf.evaluate(Path("src/detection/model.pkl")) > rf.evaluate(Path("bad.pkl"))


def test_no_feedback_does_nothing(project, monkeypatch, tmp_path):
    def boom():
        raise AssertionError("dvc repro ne doit pas être lancé")

    monkeypatch.setattr(rf, "run_repro", boom)
    assert rf.main(["--feedback", str(tmp_path / "absent.jsonl")]) == 0
    assert Path("dvc.lock").read_text() == "ancien\n"


def test_regression_is_rejected_and_files_restored(project, monkeypatch):
    original = Path("src/detection/model.pkl").read_bytes()

    def fake_repro():
        _dump(BAD, Path("src/detection/model.pkl"))
        Path("dvc.lock").write_text("nouveau\n")

    monkeypatch.setattr(rf, "run_repro", fake_repro)
    assert rf.main(["--feedback", project]) == 0
    assert Path("src/detection/model.pkl").read_bytes() == original
    assert Path("dvc.lock").read_text() == "ancien\n"
    assert Path("data/feedback/feedback_examples.csv").read_text().strip() == "text,label,source"


def test_non_regression_is_promoted(project, monkeypatch):
    def fake_repro():
        _dump(GOOD, Path("src/detection/model.pkl"))
        Path("dvc.lock").write_text("nouveau\n")

    monkeypatch.setattr(rf, "run_repro", fake_repro)
    assert rf.main(["--feedback", project]) == 0
    assert Path("dvc.lock").read_text() == "nouveau\n"
    assert len(Path("data/feedback/feedback_examples.csv").read_text().splitlines()) > 1


def test_dry_run_always_restores(project, monkeypatch):
    def fake_repro():
        _dump(GOOD, Path("src/detection/model.pkl"))
        Path("dvc.lock").write_text("nouveau\n")

    monkeypatch.setattr(rf, "run_repro", fake_repro)
    assert rf.main(["--feedback", project, "--dry-run"]) == 0
    assert Path("dvc.lock").read_text() == "ancien\n"


def test_old_and_new_models_use_same_test_set(project, monkeypatch):
    """dvc repro peut régénérer test.csv : les deux F1 doivent être comparés sur le même jeu."""
    seen = []
    real_evaluate = rf.evaluate

    def spy_evaluate(model_path, test_path=None):
        seen.append(test_path)
        return real_evaluate(model_path, test_path)

    def fake_repro():
        _dump(GOOD, Path("src/detection/model.pkl"))
        pd.DataFrame({"text": ["Autre chose"], "label": ["NON_PERSON"]}).to_csv(
            Path("data/processed/test.csv"), index=False
        )
        Path("dvc.lock").write_text("nouveau\n")

    monkeypatch.setattr(rf, "evaluate", spy_evaluate)
    monkeypatch.setattr(rf, "run_repro", fake_repro)
    assert rf.main(["--feedback", project]) == 0
    assert len(seen) == 2
    assert seen[0] == seen[1] is not None


def test_failed_repro_restores_files(project, monkeypatch):
    def failing_repro():
        Path("dvc.lock").write_text("corrompu\n")
        raise SystemExit("dvc repro a échoué")

    monkeypatch.setattr(rf, "run_repro", failing_repro)
    with pytest.raises(SystemExit):
        rf.main(["--feedback", project])
    assert Path("dvc.lock").read_text() == "ancien\n"


def test_fresh_container_materializes_dvc_artifacts(project, monkeypatch):
    """Déploiement neuf : artefacts DVC absents, seul le modèle publié et la fixture git existent."""
    Path("src/detection/model.pkl").unlink()
    Path("data/processed/test.csv").unlink()
    Path("data/raw").mkdir(parents=True)
    Path("data/raw/sensitive_data_fixture.csv").write_text("text,label\n")
    Path("models").mkdir(parents=True)
    _dump(GOOD, Path("models/model.pkl"))

    calls = []

    def fake_repro():
        calls.append(1)
        Path("data/processed").mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"text": TEXTS, "label": LABELS}).to_csv(
            Path("data/processed/test.csv"), index=False
        )
        if len(calls) == 2:
            _dump(GOOD, Path("src/detection/model.pkl"))

    monkeypatch.setattr(rf, "run_repro", fake_repro)
    assert rf.main(["--feedback", project]) == 0
    assert len(calls) == 2
    assert Path("data/raw/sensitive_data.csv").exists()
    assert Path("models/model.pkl").read_bytes() == pickle.dumps(GOOD)


def test_lite_pipeline_runs_stages_and_commits_dvc_yaml(monkeypatch):
    """Mode conteneur léger : étapes séquentielles puis dvc commit ciblé sur dvc.yaml."""
    calls = []

    class Result:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return Result()

    monkeypatch.setenv("SAFEPROMPT_LITE_PIPELINE", "1")
    monkeypatch.setattr(rf.subprocess, "run", fake_run)
    rf.run_repro()
    assert len(calls) == 3
    assert calls[0][1].endswith("prepare_data.py")
    assert calls[1][1].endswith("train_mlflow.py")
    assert calls[2][-2:] == ["--force", "dvc.yaml"]

