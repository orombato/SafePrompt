from pathlib import Path
import pickle

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
)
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
    X_test = test_df["text"]

    # Le modèle ML se concentre uniquement sur la détection PERSON.
    # Toutes les autres catégories sont regroupées dans NON_PERSON.
    y_train = train_df["label"].apply(
        lambda label: "PERSON" if label == "PERSON" else "NON_PERSON"
    )
    y_test = test_df["label"].apply(
        lambda label: "PERSON" if label == "PERSON" else "NON_PERSON"
    )

    ngram_range = (1, 2)
    max_iter = 1000

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=ngram_range,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=max_iter,
                    random_state=42,
                ),
            ),
        ]
    )

    mlflow.set_experiment("SafePrompt-Detection")

    with mlflow.start_run():
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        f1_macro = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        mlflow.log_param("model", "TF-IDF + Logistic Regression")
        mlflow.log_param("task", "PERSON vs NON_PERSON")
        mlflow.log_param("ngram_range", "1-2")
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_param("train_size", len(train_df))
        mlflow.log_param("test_size", len(test_df))

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_macro", f1_macro)

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

        with MODEL_PATH.open("wb") as file:
            pickle.dump(model, file)

        mlflow.sklearn.log_model(
            model,
            name="safeprompt_detector",
        )

        print(f"Accuracy : {accuracy:.4f}")
        print(f"F1 macro : {f1_macro:.4f}")

        print("\nClassification report :")
        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0,
            )
        )

        print(f"\nModèle sauvegardé : {MODEL_PATH}")
        print("\nRun MLflow terminé.")


if __name__ == "__main__":
    main()
