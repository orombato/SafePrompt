"""Transforme le journal de feedback en exemples d'entraînement FICTIFS.

Le journal ne contient que : type d'erreur, type d'entité et FORME (D = chiffre, L = lettre).
Aucune valeur réelle n'existe donc ici : on fabrique des valeurs fictives de même forme.

Usage : PYTHONPATH=. python -m src.training.feedback_examples [--feedback FICHIER]
"""
import argparse
import csv
import random
import re
from pathlib import Path

from src.feedback import FeedbackStore, get_store

VOWELS = "aeiou"
CONSONANTS = "bcdfghjklmnprstvz"
FIELDS = ["text", "label", "source"]

# Prénoms / noms FICTIFS, de même longueur que la forme reçue : on ne stocke
# aucune valeur réelle, mais des noms plausibles pour ne pas polluer le vocabulaire
# TF-IDF avec des syllables sans sens (ce qui ferait baisser le F1).
FICTIONAL_FIRST = [
    "Alix", "Camille", "Nadia", "Luc", "Sami", "Ines", "Lucie", "Marc", "Hugo",
    "Amina", "Tiana", "Rado", "Lea", "Malo", "Nora", "Jules", "Kenza", "Rayan",
    "Tania", "Emile", "Farah", "Soline", "Cedric", "Berenice",
]
FICTIONAL_LAST = [
    "Valmont", "Lorimer", "Beaumont", "Delacroix", "Ravel", "Montfort", "Solin",
    "Vasseur", "Marchetti", "Andriam", "Fictif", "Exemple", "Demo", "Verlaine",
]

PERSON_TEMPLATES = [
    "Contactez {} pour ce dossier.",
    "{} est notre cliente.",
    "Le responsable est {}.",
    "Envoyez le document à {}.",
]
PLACE_TEMPLATES = [
    "La ville de {} est très grande.",
    "L'entreprise {} a ouvert un bureau.",
]
OTHER_TEMPLATES = [
    "Mon contact est {}.",
    "Voici la donnée : {}.",
    "Merci de vérifier {} avant l'envoi.",
    "La référence indiquée est {}.",
]


def _fictional_person(shape: str, rng: random.Random) -> str:
    """Noms fictifs plausibles respectant exactement la forme (un mot = un prénom/nom)."""
    words = []
    for index, token in enumerate(shape.split(" ")):
        pool = FICTIONAL_FIRST if index == 0 else FICTIONAL_LAST
        candidates = [name for name in pool if len(name) == len(token)]
        words.append(
            rng.choice(candidates)
            if candidates
            else "".join(rng.choice(CONSONANTS + VOWELS) for _ in token).capitalize()
        )
    return " ".join(words)


def fake_from_shape(shape: str, rng: random.Random, capitalize: bool = False) -> str:
    """Valeur fictive de même forme : D -> chiffre, L -> lettre (consonnes/voyelles alternées)."""
    if capitalize and re.fullmatch(r"[L ]+", shape):
        return _fictional_person(shape, rng)
    out = []
    letter_index = 0
    new_word = True
    for char in shape:
        if char == "D":
            out.append(str(rng.randint(0, 9)))
        elif char == "L":
            letter = rng.choice(VOWELS if letter_index % 2 else CONSONANTS)
            out.append(letter.upper() if capitalize and new_word else letter)
            letter_index += 1
        else:
            out.append(char)
        new_word = char == " "
    return "".join(out)


def build_examples(records: list[dict], per_record: int = 3, seed: int = 42):
    """Retourne (exemples, nombre d'enregistrements ignorés). N'utilise que 3 champs."""
    rng = random.Random(seed)
    rows: list[dict] = []
    skipped = 0
    for record in records:
        shape = record.get("shape")
        if not shape:
            skipped += 1
            continue
        entity, error = record["entity_type"], record["error_type"]
        for _ in range(per_record):
            if entity == "PERSON" and error == "missed":
                value, label, templates = fake_from_shape(shape, rng, True), "PERSON", PERSON_TEMPLATES
            elif entity == "PERSON":
                value, label, templates = fake_from_shape(shape, rng, True), "NON_PERSON", PLACE_TEMPLATES
            else:
                value, label, templates = fake_from_shape(shape, rng), "NON_PERSON", OTHER_TEMPLATES
            text = rng.choice(templates).format(value)
            rows.append({"text": text, "label": label, "source": "feedback"})
    unique = {(row["text"], row["label"]): row for row in rows}
    return list(unique.values()), skipped


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feedback", help="journal de feedback (défaut : celui de l'API)")
    parser.add_argument("--out", default="data/feedback/feedback_examples.csv")
    parser.add_argument("--per-record", type=int, default=3)
    args = parser.parse_args(argv)

    store = FeedbackStore(args.feedback) if args.feedback else get_store()
    rows, skipped = build_examples(store.records(), args.per_record)
    write_csv(rows, Path(args.out))
    print(f"{len(rows)} exemples fictifs écrits dans {args.out} ({skipped} enregistrement(s) sans forme ignoré(s))")


if __name__ == "__main__":
    main()
