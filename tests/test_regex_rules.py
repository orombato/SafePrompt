from pathlib import Path

import pandas as pd
import pytest

from src.detection.regex_rules import REGEX_RULES

RAW_DATA = Path("data/raw/sensitive_data.csv")
pytestmark = pytest.mark.skipif(
    not RAW_DATA.exists(), reason="dataset brut absent (suivi par DVC)"
)


def test_structured_sensitive_data_detection():
    df = pd.read_csv("data/raw/sensitive_data.csv")

    structured_labels = {
        "EMAIL",
        "PHONE",
        "CREDIT_CARD",
        "IBAN",
        "API_KEY",
    }

    structured_df = df[df["label"].isin(structured_labels)]

    for _, row in structured_df.iterrows():
        detected = [
            label
            for label, pattern in REGEX_RULES.items()
            if pattern.search(row["text"])
        ]

        assert row["label"] in detected, (
            f"Le type {row['label']} n'a pas été détecté "
            f"dans : {row['text']}"
        )


def test_person_data_is_not_detected_by_structured_regex():
    df = pd.read_csv("data/raw/sensitive_data.csv")

    person_df = df[df["label"] == "PERSON"]

    for _, row in person_df.iterrows():
        detected = [
            label
            for label, pattern in REGEX_RULES.items()
            if pattern.search(row["text"])
        ]

        assert detected == [], (
            f"Une donnée PERSON a été détectée par une regex structurée : "
            f"{row['text']} -> {detected}"
        )
