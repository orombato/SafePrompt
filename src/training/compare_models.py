"""Comparaison d'algorithmes sklearn pour la classification PERSON / NON_PERSON.

Terminologie du cours :
- Régression linéaire multiple : cible CONTINUE, plusieurs variables explicatives.
  Orthographe exacte : « multiple ».
- Ici la cible est une classe : on compare des classifieurs (dont la
  régression logistique), pas une régression linéaire.
"""
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

TRAIN_DATA = Path("data/processed/train.csv")
VAL_DATA = Path("data/processed/val.csv")
TEST_DATA = Path("data/processed/test.csv")


def to_binary(labels: pd.Series) -> pd.Series:
    return labels.apply(lambda x: "PERSON" if x == "PERSON" else "NON_PERSON")


def roc_auc_if_possible(model, texts, labels) -> float | None:
    if not hasattr(model, "predict_proba"):
        return None
    classes = list(model.classes_)
    if "PERSON" not in classes:
        return None
    y = (labels == "PERSON").astype(int)
    if y.nunique() < 2:
        return None
    proba = model.predict_proba(texts)[:, classes.index("PERSON")]
    return float(roc_auc_score(y, proba))


def _tfidf():
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2))


def candidates():
    return [
        (
            "logistic_regression",
            Pipeline(
                [
                    ("tfidf", _tfidf()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
        ),
        ("naive_bayes", Pipeline([("tfidf", _tfidf()), ("clf", MultinomialNB())])),
        (
            "linear_svc",
            Pipeline(
                [("tfidf", _tfidf()), ("clf", LinearSVC(random_state=42, max_iter=2000))]
            ),
        ),
        (
            "random_forest",
            Pipeline(
                [
                    ("tfidf", _tfidf()),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=40,
                            max_depth=12,
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
    ]


def main() -> None:
    train_df = pd.read_csv(TRAIN_DATA)
    test_df = pd.read_csv(TEST_DATA)
    X_train, y_train = train_df["text"], to_binary(train_df["label"])
    X_test, y_test = test_df["text"], to_binary(test_df["label"])
    val_df = pd.read_csv(VAL_DATA) if VAL_DATA.exists() else None

    mlflow.set_experiment("SafePrompt-Comparison")
    results = []

    for name, model in candidates():
        with mlflow.start_run(run_name=name):
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            accuracy = accuracy_score(y_test, preds)
            f1_macro = f1_score(y_test, preds, average="macro", zero_division=0)
            roc_auc = roc_auc_if_possible(model, X_test, y_test)

            mlflow.log_param("algorithm", name)
            mlflow.log_param("task", "classification PERSON vs NON_PERSON")
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_macro", f1_macro)
            if roc_auc is not None:
                mlflow.log_metric("roc_auc", roc_auc)
            if val_df is not None:
                val_preds = model.predict(val_df["text"])
                y_val = to_binary(val_df["label"])
                mlflow.log_metric("val_accuracy", accuracy_score(y_val, val_preds))
                mlflow.log_metric(
                    "val_f1_macro",
                    f1_score(y_val, val_preds, average="macro", zero_division=0),
                )

            results.append((name, accuracy, f1_macro, roc_auc))

    print(f"{'algorithme':<22}{'accuracy':>10}{'f1_macro':>10}{'roc_auc':>10}")
    for name, acc, f1, roc in results:
        roc_s = f"{roc:.4f}" if roc is not None else "n/d"
        print(f"{name:<22}{acc:>10.4f}{f1:>10.4f}{roc_s:>10}")
    print(
        "\nRappel : la régression linéaire multiple n'est pas comparée ici "
        "(cible continue). Le modèle retenu en production reste la régression logistique."
    )


if __name__ == "__main__":
    main()
