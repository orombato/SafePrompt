from pathlib import Path

import pandas as pd
from datasets import load_dataset


DATASET_ID = "Jean-Baptiste/wikiner_fr"

OUTPUT_DIR = Path("data/external")
OUTPUT_FILE = OUTPUT_DIR / "wikiner_fr_augmentation.csv"

PERSON_COUNT = 3000
NON_PERSON_COUNT = 3000
RANDOM_STATE = 42


def row_to_example(row, split):
    tokens = row["tokens"]
    ner_tags = row["ner_tags"]

    labels = [
        split.features["ner_tags"].feature.int2str(tag)
        for tag in ner_tags
    ]

    text = " ".join(tokens).strip()

    if not text:
        return None

    label = "PERSON" if "PER" in labels else "NON_PERSON"

    return {
        "text": text,
        "label": label,
        "source": "wikiner_fr",
    }


def main() -> None:
    print("Chargement de WikiNER...")
    dataset = load_dataset(DATASET_ID)

    split = dataset["train"]

    print(f"WikiNER train : {len(split)} lignes")

    examples = []

    for row in split:
        example = row_to_example(row, split)

        if example is not None:
            examples.append(example)

    df = pd.DataFrame(examples)

    print("\nDistribution initiale :")
    print(df["label"].value_counts())

    # Suppression des doublons exacts.
    df = df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

    print("\nAprès déduplication :")
    print(df["label"].value_counts())

    person_df = df[df["label"] == "PERSON"]
    non_person_df = df[df["label"] == "NON_PERSON"]

    if len(person_df) < PERSON_COUNT:
        raise ValueError(
            f"Pas assez d'exemples PERSON : "
            f"{len(person_df)} disponibles, {PERSON_COUNT} demandés."
        )

    if len(non_person_df) < NON_PERSON_COUNT:
        raise ValueError(
            f"Pas assez d'exemples NON_PERSON : "
            f"{len(non_person_df)} disponibles, {NON_PERSON_COUNT} demandés."
        )

    person_sample = person_df.sample(
        n=PERSON_COUNT,
        random_state=RANDOM_STATE,
    )

    non_person_sample = non_person_df.sample(
        n=NON_PERSON_COUNT,
        random_state=RANDOM_STATE,
    )

    augmentation = pd.concat(
        [person_sample, non_person_sample],
        ignore_index=True,
    )

    augmentation = augmentation.sample(
        frac=1,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    augmentation.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nDataset d'augmentation créé.")
    print(f"Fichier : {OUTPUT_FILE}")
    print(f"Nombre total : {len(augmentation)}")

    print("\nDistribution finale :")
    print(augmentation["label"].value_counts())

    print("\nExemples PERSON :")
    print(
        augmentation[augmentation["label"] == "PERSON"]
        .head(5)
        .to_string(index=False)
    )

    print("\nExemples NON_PERSON :")
    print(
        augmentation[augmentation["label"] == "NON_PERSON"]
        .head(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
