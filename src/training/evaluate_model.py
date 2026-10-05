import pickle
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix


MODEL_PATH = Path("src/detection/model.pkl")


EVALUATION_DATA = [
    # PERSON
    ("Jean Dupont travaille avec notre équipe.", "PERSON"),
    ("Marie Rakoto est responsable du projet.", "PERSON"),
    ("Le client s'appelle Antoine Bernard.", "PERSON"),
    ("Nous avons parlé avec Sophie Martin hier.", "PERSON"),
    ("Contactez Pierre Randria pour ce dossier.", "PERSON"),
    ("Claire Dupont a envoyé les documents.", "PERSON"),
    ("Le responsable technique est Nicolas Rakoto.", "PERSON"),
    ("Cette demande concerne Paul Martin.", "PERSON"),
    ("Élodie Bernard est notre interlocutrice.", "PERSON"),
    ("Andry Dupont travaille dans cette entreprise.", "PERSON"),
    ("Le dossier a été transmis à Camille Rakoto.", "PERSON"),
    ("Thomas Bernard est chargé du suivi.", "PERSON"),

    # NON_PERSON
    ("Bonjour, comment allez-vous ?", "NON_PERSON"),
    ("Nous avons reçu votre demande.", "NON_PERSON"),
    ("La commande est prête.", "NON_PERSON"),
    ("Merci pour votre message.", "NON_PERSON"),
    ("Le dossier est en cours de traitement.", "NON_PERSON"),
    ("Votre réservation a été confirmée.", "NON_PERSON"),
    ("Le document est disponible.", "NON_PERSON"),
    ("Nous allons traiter votre requête.", "NON_PERSON"),
    ("Le paiement a été reçu.", "NON_PERSON"),
    ("Votre compte est maintenant actif.", "NON_PERSON"),
    ("Merci de vérifier les informations.", "NON_PERSON"),
    ("Une confirmation vous sera envoyée.", "NON_PERSON"),
    ("Le système fonctionne correctement.", "NON_PERSON"),
    ("Le traitement de votre demande est terminé.", "NON_PERSON"),
]


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}"
        )

    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)

    texts = [text for text, _ in EVALUATION_DATA]
    expected = [label for _, label in EVALUATION_DATA]

    predictions = model.predict(texts)

    print("=" * 80)
    print("ÉVALUATION COMPLÉMENTAIRE DU MODÈLE")
    print("=" * 80)

    print("\nRésultats individuels :\n")

    for text, expected_label, predicted_label in zip(
        texts,
        expected,
        predictions,
    ):
        status = "OK" if expected_label == predicted_label else "ERREUR"

        print(
            f"[{status}] "
            f"attendu={expected_label:<10} "
            f"prédit={predicted_label:<10} "
            f"| {text}"
        )

    print("\n" + "=" * 80)
    print("CLASSIFICATION REPORT")
    print("=" * 80)

    print(
        classification_report(
            expected,
            predictions,
            zero_division=0,
        )
    )

    print("=" * 80)
    print("MATRICE DE CONFUSION")
    print("=" * 80)

    print(
        confusion_matrix(
            expected,
            predictions,
            labels=["NON_PERSON", "PERSON"],
        )
    )


if __name__ == "__main__":
    main()
