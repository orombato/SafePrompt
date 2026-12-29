import math
import os
import pickle
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

# Cible DISCRÈTE (PERSON / NON_PERSON) : régression logistique, pas
# régression linéaire multiple (terme du cours pour une cible CONTINUE
# à plusieurs variables explicatives — orthographe exacte : « multiple »).

TRAIN_DATA = Path("data/processed/train.csv")
VAL_DATA = Path("data/processed/val.csv")
TEST_DATA = Path("data/processed/test.csv")
MODEL_PATH = Path("src/detection/model.pkl")
PUBLISHED_MODEL = Path("models/model.pkl")
REGISTERED_NAME = "safeprompt_detector"


def to_binary(labels: pd.Series) -> pd.Series:
    return labels.apply(lambda label: "PERSON" if label == "PERSON" else "NON_PERSON")


def person_roc_auc(model, texts, labels) -> float:
    classes = list(model.classes_)
    if "PERSON" not in classes or not hasattr(model, "predict_proba"):
        return float("nan")
    proba = model.predict_proba(texts)[:, classes.index("PERSON")]
    y = (labels == "PERSON").astype(int)
    if y.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y, proba))


def log_split_metrics(prefix: str, model, texts, labels) -> dict[str, float]:
    predictions = model.predict(texts)
    metrics = {
        f"{prefix}_accuracy": float(accuracy_score(labels, predictions)),
        f"{prefix}_f1_macro": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        f"{prefix}_roc_auc": person_roc_auc(model, texts, labels),
    }
    for name, value in metrics.items():
        if not math.isnan(value):
            mlflow.log_metric(name, value)
    return metrics


def main() -> None:
    if not TRAIN_DATA.exists():
        raise FileNotFoundError(f"Fichier train introuvable : {TRAIN_DATA}")

    if not TEST_DATA.exists():
        raise FileNotFoundError(f"Fichier test introuvable : {TEST_DATA}")

    train_df = pd.read_csv(TRAIN_DATA)
    test_df = pd.read_csv(TEST_DATA)
    val_df = pd.read_csv(VAL_DATA) if VAL_DATA.exists() else None

    X_train = train_df["text"]
    y_train = to_binary(train_df["label"])
    X_test = test_df["text"]
    y_test = to_binary(test_df["label"])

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
        roc_auc = person_roc_auc(model, X_test, y_test)

        mlflow.log_param("model", "TF-IDF + Logistic Regression")
        mlflow.log_param("task", "classification binaire PERSON vs NON_PERSON")
        mlflow.log_param(
            "not_used",
            "regression_lineaire_multiple (cible continue, plusieurs X)",
        )
        mlflow.log_param("ngram_range", "1-2")
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_param("train_size", len(train_df))
        mlflow.log_param("test_size", len(test_df))
        if val_df is not None:
            mlflow.log_param("val_size", len(val_df))

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_macro", f1_macro)
        if not math.isnan(roc_auc):
            mlflow.log_metric("roc_auc", roc_auc)
        log_split_metrics("test", model, X_test, y_test)
        if val_df is not None:
            log_split_metrics(
                "val",
                model,
                val_df["text"],
                to_binary(val_df["label"]),
            )

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with MODEL_PATH.open("wb") as file:
            pickle.dump(model, file)
        PUBLISHED_MODEL.parent.mkdir(parents=True, exist_ok=True)
        with PUBLISHED_MODEL.open("wb") as file:
            pickle.dump(model, file)

        if os.getenv("SAFEPROMPT_MLFLOW_LITE") == "1":
            # Sur plan gratuit (512 Mo), mlflow.sklearn.log_model (inférence de
            # signature + registre) dépasse la RAM : on journalise l'artefact pickle.
            mlflow.log_param("model_artifact", "model/model.pkl")
            mlflow.log_artifact(str(MODEL_PATH), artifact_path="model")
        else:
            from mlflow import sklearn as mlflow_sklearn

            mlflow_sklearn.log_model(
                model,
                name="safeprompt_detector",
                registered_model_name=REGISTERED_NAME,
            )

        print(f"Accuracy : {accuracy:.4f}")
        print(f"F1 macro : {f1_macro:.4f}")
        print(f"ROC-AUC  : {roc_auc:.4f}" if not math.isnan(roc_auc) else "ROC-AUC  : n/d")
        print("\nClassification report :")
        print(classification_report(y_test, predictions, zero_division=0))
        print(f"\nModèle sauvegardé : {MODEL_PATH}")
        print(f"Copie publiée      : {PUBLISHED_MODEL}")
        print("\nRun MLflow terminé (registre : safeprompt_detector).")


if __name__ == "__main__":
    main()
