import re

from src.detection.detector import detect_sensitive_data

# Format d'un token : [TYPE_N], par exemple [PERSON_1] ou [CREDIT_CARD_2]
TOKEN_PATTERN = re.compile(r"\[[A-Z_]+_\d+\]")


def _remove_overlaps(detections: list[dict], text: str) -> list[dict]:
    """
    Fusionne les détections qui se chevauchent en une seule zone qui couvre
    l'ensemble, pour qu'aucun caractère sensible ne reste en clair.
    Le type est celui de la détection la plus longue du groupe.
    """
    merged: list[dict] = []
    for d in sorted(detections, key=lambda d: (d["start"], -d["end"])):
        if merged and d["start"] < merged[-1]["end"]:
            last = merged[-1]
            if (d["end"] - d["start"]) > (last["end"] - last["start"]):
                last["type"] = d["type"]
            last["end"] = max(last["end"], d["end"])
            last["value"] = text[last["start"] : last["end"]]
        else:
            merged.append(dict(d))
    return merged


def mask_text(text: str, detections: list[dict] | None = None) -> tuple[str, dict]:
    """
    Remplace chaque donnée sensible par un token.

    Retourne (texte_masqué, mapping) avec mapping = {"[PERSON_1]": "Jean Dupont"}.
    Une même valeur (même type, même texte) reçoit toujours le même token.
    Le mapping doit rester LOCAL : ne jamais l'envoyer au LLM ni le loguer.
    """
    if detections is None:
        detections = detect_sensitive_data(text)

    detections = _remove_overlaps(detections, text)

    value_to_token: dict[tuple[str, str], str] = {}
    counters: dict[str, int] = {}
    mapping: dict[str, str] = {}

    # 1. Attribution des tokens, dans l'ordre d'apparition
    for d in detections:
        key = (d["type"], d["value"])
        if key not in value_to_token:
            counters[d["type"]] = counters.get(d["type"], 0) + 1
            token = f"[{d['type']}_{counters[d['type']]}]"
            value_to_token[key] = token
            mapping[token] = d["value"]

    # 2. Remplacement de la fin vers le début (les positions restent valides)
    masked = text
    for d in reversed(detections):
        token = value_to_token[(d["type"], d["value"])]
        masked = masked[: d["start"]] + token + masked[d["end"] :]

    return masked, mapping


def unmask_text(text: str, mapping: dict) -> str:
    """Restaure les valeurs d'origine. Un token inconnu reste inchangé."""
    return TOKEN_PATTERN.sub(lambda m: mapping.get(m.group(), m.group()), text)
