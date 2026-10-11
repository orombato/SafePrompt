from src.detection.person_ner import detect_persons
from src.detection.regex_rules import REGEX_RULES

# True  : un prénom/nom isolé déjà vu dans un nom complet est gardé comme alias
#         (il recevra le même token au masking, donc pas de fuite en clair)
# False : il est simplement supprimé de la liste des détections
KEEP_ALIASES = True


def _is_inside(inner: dict, outer: dict) -> bool:
    """True si 'inner' est strictement contenu dans 'outer' (positions)."""
    return (
        inner is not outer
        and inner["start"] >= outer["start"]
        and inner["end"] <= outer["end"]
        and (inner["end"] - inner["start"]) < (outer["end"] - outer["start"])
    )


def _postprocess_persons(persons: list[dict]) -> list[dict]:
    """
    Nettoie les détections PERSON :
    1. supprime les doublons exacts
    2. supprime celles contenues dans une PERSON plus longue (chevauchement)
    3. marque comme alias un nom d'un seul mot qui fait partie
       d'un nom complet déjà détecté ailleurs dans le texte
    """
    # 1. doublons exacts
    unique = {(p["start"], p["end"]): p for p in persons}
    persons = list(unique.values())

    # 2. chevauchements : on garde la plus longue
    persons = [
        p for p in persons if not any(_is_inside(p, other) for other in persons)
    ]

    # 3. alias
    full_names = [p for p in persons if len(p["value"].split()) > 1]
    result = []
    for p in persons:
        if len(p["value"].split()) == 1:
            for full in full_names:
                parts = [w.lower() for w in full["value"].split()]
                if p["value"].lower() in parts:
                    if not KEEP_ALIASES:
                        p = None
                    else:
                        p = {**p, "alias_of": full["value"]}
                    break
        if p is not None:
            result.append(p)

    return result


def detect_sensitive_data(text: str) -> list[dict]:
    """
    Détecte toutes les données sensibles dans un texte.

    Sources :
    - regex pour EMAIL, PHONE, CREDIT_CARD, IBAN, API_KEY
    - NER pour PERSON (avec post-traitement)

    Retourne une liste de détections :
    {
        "type": "...",
        "start": int,
        "end": int,
        "value": "...",
        "alias_of": "..."   # optionnel, uniquement pour un PERSON alias
    }
    """

    detections = []

    # 1. Données structurées par regex
    for entity_type, pattern in REGEX_RULES.items():
        for match in pattern.finditer(text):
            detections.append(
                {
                    "type": entity_type,
                    "start": match.start(),
                    "end": match.end(),
                    "value": match.group(),
                }
            )

    # 2. Personnes par NER + post-traitement
    detections.extend(_postprocess_persons(detect_persons(text)))

    # 3. Tri par position
    detections.sort(key=lambda item: (item["start"], item["end"]))

    return detections
