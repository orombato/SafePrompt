from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DATA = Path("data/raw/sensitive_data.csv")
EXTERNAL_DATA = Path("data/external/wikiner_fr_augmentation.csv")
FEEDBACK_DATA = Path("data/feedback/feedback_examples.csv")

PROCESSED_DIR = Path("data/processed")

TRAIN_DATA = PROCESSED_DIR / "train.csv"
VAL_DATA = PROCESSED_DIR / "val.csv"
TEST_DATA = PROCESSED_DIR / "test.csv"


def validate_columns(df: pd.DataFrame, required_columns: set[str], name: str) -> None:
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes dans {name} : {sorted(missing_columns)}"
        )


def load_feedback() -> pd.DataFrame:
    """Exemples FICTIFS issus du feedback (train uniquement). Absent ou vide : aucun ajout."""
    if not FEEDBACK_DATA.exists():
        return pd.DataFrame(columns=["text", "label"])
    df = pd.read_csv(FEEDBACK_DATA)
    validate_columns(df, {"text", "label"}, str(FEEDBACK_DATA))
    return df[["text", "label"]]


def main() -> None:
    if not RAW_DATA.exists():
        raise FileNotFoundError(f"Dataset principal introuvable : {RAW_DATA}")

    if not EXTERNAL_DATA.exists():
        raise FileNotFoundError(
            f"Dataset externe introuvable : {EXTERNAL_DATA}"
        )

    # ------------------------------------------------------------------
    # 1. Dataset SafePrompt
    # ------------------------------------------------------------------

    safe_df = pd.read_csv(RAW_DATA)

    validate_columns(
        safe_df,
        {"text", "label"},
        "data/raw/sensitive_data.csv",
    )

    if safe_df.empty:
        raise ValueError("Le dataset SafePrompt est vide.")

    # Splits SafePrompt uniquement (le test et la validation ne voient pas WikiNER).
    # 60 % train / 15 % val / 25 % test, stratifiés, reproductibles.
    safe_trainval, safe_test = train_test_split(
        safe_df,
        test_size=0.25,
        random_state=42,
        stratify=safe_df["label"],
    )
    safe_train, safe_val = train_test_split(
        safe_trainval,
        test_size=0.2,
        random_state=42,
        stratify=safe_trainval["label"],
    )

    # ------------------------------------------------------------------
    # 2. Dataset WikiNER
    # ------------------------------------------------------------------

    external_df = pd.read_csv(EXTERNAL_DATA)

    validate_columns(
        external_df,
        {"text", "label"},
        "data/external/wikiner_fr_augmentation.csv",
    )

    if external_df.empty:
        raise ValueError("Le dataset WikiNER est vide.")

    # WikiNER sert uniquement à augmenter le train.
    feedback_df = load_feedback()
    parts = [safe_train, external_df[["text", "label"]]]
    if not feedback_df.empty:
        parts.append(feedback_df)
    train_df = pd.concat(parts, ignore_index=True)

    # Suppression des doublons éventuels après fusion.
    train_df = train_df.drop_duplicates(
        subset=["text", "label"]
    ).reset_index(drop=True)

    # Mélange reproductible.
    train_df = train_df.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    test_df = safe_test.reset_index(drop=True)
    val_df = safe_val.reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(TRAIN_DATA, index=False)
    val_df.to_csv(VAL_DATA, index=False)
    test_df.to_csv(TEST_DATA, index=False)

    print(f"Dataset SafePrompt total : {len(safe_df)} lignes")
    print(f"SafePrompt train        : {len(safe_train)} lignes")
    print(f"SafePrompt validation   : {len(safe_val)} lignes")
    print(f"SafePrompt test         : {len(safe_test)} lignes")
    print(f"WikiNER augmentation    : {len(external_df)} lignes")
    print(f"Feedback (fictifs)      : {len(feedback_df)} lignes")
    print(f"Train final             : {len(train_df)} lignes")
    print(f"Test final              : {len(test_df)} lignes")

    print("\nDistribution du train final :")
    print(train_df["label"].value_counts())

    print("\nDistribution de la validation SafePrompt :")
    print(val_df["label"].value_counts())
    print("\nDistribution du test SafePrompt :")
    print(test_df["label"].value_counts())

    print(f"\nFichier train : {TRAIN_DATA}")
    print(f"Fichier val   : {VAL_DATA}")
    print(f"Fichier test  : {TEST_DATA}")


if __name__ == "__main__":
    main()
