from pathlib import Path
import re

import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression


# ============================================================
# Configuration
# ============================================================

DATASET_ID = "Jean-Baptiste/wikiner_fr"
MAX_TRAIN_SENTENCES = 10_000

RAW_DATA = Path("data/raw/sensitive_data.csv")
AUGMENTATION_DATA = Path("data/external/wikiner_fr_augmentation.csv")

OUTPUT = Path("src/detection/person_ner.pkl")


# ============================================================
# Tokenisation
# ============================================================

TOKEN_PATTERN = re.compile(r"\S+")


def tokenize_with_spans(text):
    return list(TOKEN_PATTERN.finditer(text))


# ============================================================
# Construction des exemples WikiNER
# ============================================================

def build_wikiner_examples():
    print("Chargement de WikiNER...")

    dataset = load_dataset(DATASET_ID, split="train")

    if MAX_TRAIN_SENTENCES:
        dataset = dataset.select(
            range(min(MAX_TRAIN_SENTENCES, len(dataset)))
        )

    token_rows = []
    label_rows = []

    # WikiNER:
    # 0 = O
    # 1 = LOC
    # 2 = PER
    # 3 = MISC
    # 4 = ORG

    for example in dataset:
        tokens = example["tokens"]
        ner_tags = example["ner_tags"]

        for i, (token, tag) in enumerate(zip(tokens, ner_tags)):
            previous = tokens[i - 1] if i > 0 else "<START>"
            following = (
                tokens[i + 1]
                if i + 1 < len(tokens)
                else "<END>"
            )

            # Contexte local du token.
            row = f"{previous} {token} {following}"
            token_rows.append(row)

            if tag == 2:
                # Déterminer B-PER / I-PER.
                previous_is_per = (
                    i > 0 and ner_tags[i - 1] == 2
                )

                label_rows.append(
                    "I-PER" if previous_is_per else "B-PER"
                )
            else:
                label_rows.append("O")

    return token_rows, label_rows


# ============================================================
# Exemples SafePrompt
# ============================================================

def build_safeprompt_examples():
    rows = []
    labels = []

    # --------------------------------------------------------
    # Noms PERSON explicites issus du projet.
    # --------------------------------------------------------

    person_names = [
        "Jean Martin",
        "Claire Dupont",
        "Paul Rakoto",
        "Nicolas Bernard",
        "Marie Dupont",
        "Thomas Martin",
        "Julie Randria",
        "Pierre Rakoto",
        "Sophie Martin",
        "Andry Dupont",
        "Laurent Bernard",
        "Camille Martin",
        "Élodie Dupont",
        "Marc Rakoto",
        "Anaïs Bernard",
        "Jean Rakoto",
        "Paul Dupont",
        "Marie Bernard",
        "David Martin",
        "Sophie Rakoto",
    ]

    positive_templates = [
        "Contactez {} pour ce dossier.",
        "{} est notre cliente.",
        "Le responsable est {}.",
        "Le dossier de {} est prêt.",
        "Veuillez contacter {}.",
        "{} travaille dans cette entreprise.",
        "La personne concernée est {}.",
        "Le client s'appelle {}.",
        "Envoyez le document à {}.",
        "{} a demandé des informations.",
    ]

    for name in person_names:
        name_tokens = name.split()

        for template in positive_templates:
            sentence = template.format(name)
            tokens = sentence.split()

            for i, token in enumerate(tokens):
                previous = tokens[i - 1] if i > 0 else "<START>"
                following = (
                    tokens[i + 1]
                    if i + 1 < len(tokens)
                    else "<END>"
                )

                rows.append(
                    f"{previous} {token} {following}"
                )

                # Identifier les tokens du nom.
                if token in name_tokens:
                    name_position = name_tokens.index(token)

                    # Éviter les doublons de noms identiques.
                    before_name = tokens[:i]
                    occurrence = sum(
                        1
                        for x in before_name
                        if x in name_tokens
                    )

                    if occurrence == name_position:
                        labels.append(
                            "B-PER"
                            if name_position == 0
                            else "I-PER"
                        )
                    else:
                        labels.append("O")
                else:
                    labels.append("O")

    # --------------------------------------------------------
    # Hard negatives :
    # phrases françaises qui ne contiennent aucune personne.
    # --------------------------------------------------------

    hard_negative_sentences = [
        "Bonjour, comment allez-vous ?",
        "Bonjour, bienvenue dans notre service.",
        "Contactez notre équipe pour ce dossier.",
        "Contactez le service client.",
        "Veuillez contacter le support.",
        "Le responsable est disponible.",
        "Le responsable s'appelle le chef du service.",
        "La commande est prête.",
        "La commande sera livrée demain.",
        "Merci pour votre message.",
        "Merci de votre réponse.",
        "Veuillez patienter quelques instants.",
        "Nous avons reçu votre demande.",
        "Votre demande est en cours de traitement.",
        "Le dossier est actuellement traité.",
        "Cette entreprise utilise notre service.",
        "Le client demande des informations.",
        "Le document est disponible.",
        "Envoyez le document au service concerné.",
        "Le problème vient du système.",
        "Le système fonctionne correctement.",
        "Cette information est confidentielle.",
        "Nous allons vérifier votre demande.",
        "La réunion commence demain.",
        "Le projet avance correctement.",
        "Une nouvelle commande a été créée.",
        "Le paiement a été reçu.",
        "Votre compte est actif.",
        "Cette adresse est incorrecte.",
        "Nous avons besoin de plus d'informations.",
    ]

    for sentence in hard_negative_sentences:
        tokens = sentence.split()

        for i, token in enumerate(tokens):
            previous = tokens[i - 1] if i > 0 else "<START>"
            following = (
                tokens[i + 1]
                if i + 1 < len(tokens)
                else "<END>"
            )

            rows.append(
                f"{previous} {token} {following}"
            )
            labels.append("O")

    return rows, labels


# ============================================================
# Entraînement
# ============================================================

def main():
    wiki_rows, wiki_labels = build_wikiner_examples()
    safe_rows, safe_labels = build_safeprompt_examples()

    rows = wiki_rows + safe_rows
    labels = wiki_labels + safe_labels

    print()
    print("Données d'entraînement")
    print("----------------------")
    print(f"WikiNER tokens : {len(wiki_rows)}")
    print(f"SafePrompt     : {len(safe_rows)}")
    print(f"Total          : {len(rows)}")

    print()
    print("Distribution BIO :")

    for label in ["B-PER", "I-PER", "O"]:
        print(
            f"  {label:6s}: {labels.count(label)}"
        )

    # --------------------------------------------------------
    # Vectorisation mots + caractères
    # --------------------------------------------------------

    print()
    print("Vectorisation mots + caractères...")

    vectorizer = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    max_features=300_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    max_features=300_000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    X = vectorizer.fit_transform(rows)

    print(f"Matrice : {X.shape}")

    # --------------------------------------------------------
    # Classifieur BIO
    # --------------------------------------------------------

    print()
    print("Entraînement du modèle BIO...")

    classifier = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
        solver="saga",
        
    )

    classifier.fit(X, labels)

    print("Modèle entraîné.")

    # --------------------------------------------------------
    # Sauvegarde
    # --------------------------------------------------------

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    model = {
        "vectorizer": vectorizer,
        "classifier": classifier,
        "version": 3,
        "format": "BIO",
        "dataset": DATASET_ID,
        "max_train_sentences": MAX_TRAIN_SENTENCES,
        "safeprompt_examples": True,
    }

    joblib.dump(model, OUTPUT)

    print()
    print(f"Modèle sauvegardé : {OUTPUT}")


if __name__ == "__main__":
    main()
