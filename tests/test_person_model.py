import pickle
from pathlib import Path

import pytest

MODEL_PATH = Path("src/detection/model.pkl")


@pytest.fixture(scope="module")
def model():
    if not MODEL_PATH.exists():
        pytest.skip(f"Modèle introuvable (suivi par DVC) : {MODEL_PATH}")

    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@pytest.mark.parametrize(
    "text",
    [
        "Jean Dupont travaille dans cette entreprise",
        "Marie Rakoto est notre cliente",
        "Contactez Paul Martin pour ce dossier",
        "Le responsable s'appelle Nicolas Bernard",
    ],
)
def test_person_detection(model, text):
    prediction = model.predict([text])[0]

    assert prediction == "PERSON", (
        f"Le modèle devrait détecter PERSON pour : {text} "
        f"mais a prédit {prediction}"
    )


@pytest.mark.parametrize(
    "text",
    [
        "Bonjour, comment allez-vous ?",
        "Nous avons reçu votre demande.",
        "La commande est prête.",
        "Merci pour votre message.",
    ],
)
def test_non_person_detection(model, text):
    prediction = model.predict([text])[0]

    assert prediction == "NON_PERSON", (
        f"Le modèle devrait détecter NON_PERSON pour : {text} "
        f"mais a prédit {prediction}"
    )
