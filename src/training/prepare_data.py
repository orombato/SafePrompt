from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


RAW_DATA = Path("data/raw/sensitive_data.csv")
PROCESSED_DIR = Path("data/processed")

TRAIN_DATA = PROCESSED_DIR / "train.csv"
TEST_DATA = PROCESSED_DIR / "test.csv"


def main() -> None:
    if not RAW_DATA.exists():
        raise FileNotFoundError(f"Dataset introuvable : {RAW_DATA}")

    df = pd.read_csv(RAW_DATA)

    required_columns = {"text", "label"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes dans le dataset : {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("Le dataset est vide.")

    train_df, test_df = train_test_split(
        df,
        test_size=0.25,
        random_state=42,
        stratify=df["label"],
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(TRAIN_DATA, index=False)
    test_df.to_csv(TEST_DATA, index=False)

    print(f"Dataset total : {len(df)} lignes")
    print(f"Train : {len(train_df)} lignes")
    print(f"Test : {len(test_df)} lignes")
    print(f"Fichier train : {TRAIN_DATA}")
    print(f"Fichier test : {TEST_DATA}")


if __name__ == "__main__":
    main()
