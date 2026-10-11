"""Construit les statistiques ANONYMES de référence, de contrôle et de dérive simulée.

Ne produit que des nombres (CSV). Données fictives uniquement.
Usage : PYTHONPATH=. python monitoring/build_stats.py
"""
import random
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.anon_stats import anonymous_stats

OUT = Path("monitoring/data")
RAW = Path("data/raw/sensitive_data.csv")
random.seed(42)

NAMES = ["Alice Johnson", "Bob Smith", "Carol White", "David Brown", "Emma Davis", "Frank Miller"]
EMAILS = ["alice.j@example.com", "bob@example.org", "carol.white@example.net", "d.brown@example.com"]
PHONES = ["+1 202 555 0143", "+44 20 7946 0958", "+261 34 12 345 67"]
CARDS = ["4111 1111 1111 1111", "5555 5555 5555 4444", "3782 822463 10005"]
IBANS = ["FR7630006000011234567890189", "GB29NWBK60161331926819", "DE89370400440532013000"]


def english_prompt() -> str:
    return (
        f"Please draft a polite reply to {random.choice(NAMES)} about the unpaid invoice. "
        f"Contact: {random.choice(EMAILS)}, phone {random.choice(PHONES)}."
    )


def numeric_prompt() -> str:
    refs = " ".join(str(random.randint(100000, 999999)) for _ in range(6))
    return (
        f"Transfer {random.randint(1000, 99999)} EUR for {random.choice(NAMES)} "
        f"and {random.choice(NAMES)}. Cards: {random.choice(CARDS)}, {random.choice(CARDS)}. "
        f"IBAN {random.choice(IBANS)}. References {refs}. Phone {random.choice(PHONES)}."
    )


def build(prompts: list[str]) -> pd.DataFrame:
    return pd.DataFrame([anonymous_stats(p) for p in prompts])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW)
    # Découpage STRATIFIÉ : chaque moitié a la même proportion de chaque classe
    ref_df, ctl_df = train_test_split(
        raw, test_size=0.5, stratify=raw["label"], random_state=42
    )
    ref_texts, ctl_texts = ref_df["text"].tolist(), ctl_df["text"].tolist()

    sets = {
        "reference_stats": build(ref_texts),
        "control_stats": build(ctl_texts),
        "drift_stats": build([english_prompt() for _ in range(30)] + [numeric_prompt() for _ in range(30)]),
    }
    for name, df in sets.items():
        df.to_csv(OUT / f"{name}.csv", index=False)

    cols = ["n_chars", "digit_ratio", "non_ascii_ratio", "n_detections", "masked_ratio"]
    summary = pd.DataFrame({name: df[cols].mean().round(3) for name, df in sets.items()})
    print("lignes :", {name: len(df) for name, df in sets.items()})
    print("\nmoyennes (nombres uniquement) :")
    print(summary.to_string())


if __name__ == "__main__":
    main()
