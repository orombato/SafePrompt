import hashlib
import pickle
from pathlib import Path

import yaml

from src.analysis import DEFAULT_MODEL_PATH

LOCK = Path("dvc.lock")


def _locked_md5() -> str:
    lock = yaml.safe_load(LOCK.read_text(encoding="utf-8"))
    for out in lock["stages"]["train"]["outs"]:
        if out["path"] == "src/detection/model.pkl":
            return out["md5"]
    raise AssertionError("src/detection/model.pkl est absent de dvc.lock")


def test_published_model_exists():
    assert DEFAULT_MODEL_PATH.exists()


def test_published_copy_matches_dvc_lock():
    actual = hashlib.md5(DEFAULT_MODEL_PATH.read_bytes(), usedforsecurity=False).hexdigest()
    assert actual == _locked_md5(), (
        "models/model.pkl diffère de dvc.lock : recopiez src/detection/model.pkl vers "
        "models/model.pkl après un réentraînement"
    )


def test_published_model_predicts_as_expected():
    model = pickle.loads(DEFAULT_MODEL_PATH.read_bytes())
    assert model.predict(["Contactez Jean Dupont demain."])[0] == "PERSON"
    assert model.predict(["La commande est prête."])[0] == "NON_PERSON"
