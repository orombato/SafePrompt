"""Entraînement local sans MLflow (équivalent simplifié de train_mlflow.py).

Cible = classe PERSON / NON_PERSON → régression logistique.
La régression linéaire multiple (plusieurs X, cible continue) ne s'applique pas.
"""
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

TRAIN_DATA = Path("data/processed/train.csv")
TEST_DATA = Path("data/processed/test.csv")
MODEL_PATH = Path("src/detection/model.pkl")


def main() -> None:
    if not TRAIN_DATA.exists():
        raise FileNotFoundError(f"Fichier train introuvable : {TRAIN_DATA}")

    if not TEST_DATA.exists():
        raise FileNotFoundError(f"Fichier test introuvable : {TEST_DATA}")

    train_df = pd.read_csv(TRAIN_DATA)
    test_df = pd.read_csv(TEST_DATA)

    X_train = train_df["text"]
    y_train = train_df["label"]

    X_test = test_df["text"]
    y_test = test_df["label"]

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"Accuracy : {accuracy:.4f}")
    print("\nClassification report :")
    print(classification_report(y_test, predictions, zero_division=0))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)

    print(f"\nModèle sauvegardé : {MODEL_PATH}")


if __name__ == "__main__":
    main()
