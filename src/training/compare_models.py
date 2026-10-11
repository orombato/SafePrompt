from pathlib import Path

import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

TRAIN_DATA = Path("data/processed/train.csv")
TEST_DATA = Path("data/processed/test.csv")
RAW_DATA = Path("data/raw/sensitive_data.csv")

NGRAM_RANGES = [(1, 1), (1, 2)]
C_VALUES = [0.1, 1.0, 10.0]


def to_binary(labels: pd.Series) -> pd.Series:
    return labels.apply(lambda x: "PERSON" if x == "PERSON" else "NON_PERSON")


def build_model(ngram_range, c):
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=ngram_range)),
            ("classifier", LogisticRegression(C=c, max_iter=1000, random_state=42)),
        ]
    )


def main() -> None:
    train_df = pd.read_csv(TRAIN_DATA)
    test_df = pd.read_csv(TEST_DATA)
    raw_df = pd.read_csv(RAW_DATA)

    X_train, y_train = train_df["text"], to_binary(train_df["label"])
    X_test, y_test = test_df["text"], to_binary(test_df["label"])
    X_raw, y_raw = raw_df["text"], to_binary(raw_df["label"])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    mlflow.set_experiment("SafePrompt-Comparison")

    results = []
    for ngram_range in NGRAM_RANGES:
        for c in C_VALUES:
            name = f"ngram{ngram_range[0]}-{ngram_range[1]}_C{c}"
            with mlflow.start_run(run_name=name):
                model = build_model(ngram_range, c)
                model.fit(X_train, y_train)
                preds = model.predict(X_test)

                accuracy = accuracy_score(y_test, preds)
                f1_macro = f1_score(y_test, preds, average="macro", zero_division=0)
                cv_scores = cross_val_score(
                    build_model(ngram_range, c), X_raw, y_raw, cv=cv, scoring="f1_macro"
                )

                mlflow.log_param("task", "PERSON vs NON_PERSON")
                mlflow.log_param("ngram_range", f"{ngram_range[0]}-{ngram_range[1]}")
                mlflow.log_param("C", c)
                mlflow.log_param("train_size", len(train_df))
                mlflow.log_param("test_size", len(test_df))
                mlflow.log_metric("accuracy", accuracy)
                mlflow.log_metric("f1_macro", f1_macro)
                mlflow.log_metric("cv_f1_macro", cv_scores.mean())
                mlflow.log_metric("cv_f1_macro_std", cv_scores.std())

                results.append((name, accuracy, f1_macro, cv_scores.mean(), cv_scores.std()))

    print(f"{'variante':<22}{'accuracy':>10}{'f1_macro':>10}{'cv_f1':>8}{'cv_std':>8}")
    for name, acc, f1, cvm, cvs in results:
        print(f"{name:<22}{acc:>10.4f}{f1:>10.4f}{cvm:>8.3f}{cvs:>8.3f}")


if __name__ == "__main__":
    main()
