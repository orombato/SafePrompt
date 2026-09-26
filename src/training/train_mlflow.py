from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline


TRAIN_DATA = Path("data/processed/train.csv")
TEST_DATA = Path("data/processed/test.csv")
MODEL_PATH = Path("src/detection/model.pkl")


def main() -> None:
    train_df = pd.read_csv(TRAIN_DATA)
    test_df = pd.read_csv(TEST_DATA)

    X_train = train_df["text"]
    y_train = train_df["label"]

    X_test = test_df["text"]
    y_test = test_df["label"]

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
        mlflow.log_param("ngram_range", "1-2")
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_param("train_size", len(train_df))
        mlflow.log_param("test_size", len(test_df))

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_macro", f1_macro)

        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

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
        print("\nRun MLflow terminé.")


if __name__ == "__main__":
    main()
