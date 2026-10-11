"""Statistiques ANONYMES d'un prompt, pour le monitoring.

Ne retourne que des nombres : jamais le texte, ni un fragment du texte.
"""

ENTITY_TYPES = ["PERSON", "EMAIL", "PHONE", "CREDIT_CARD", "IBAN", "API_KEY"]


def anonymous_stats(text: str, detections: list[dict] | None = None) -> dict:
    if detections is None:
        from src.detection.detector import detect_sensitive_data

        detections = detect_sensitive_data(text)

    n_chars = len(text)
    size = max(n_chars, 1)
    covered = {i for d in detections for i in range(d["start"], d["end"])}

    stats = {
        "n_chars": n_chars,
        "n_words": len(text.split()),
        "digit_ratio": round(sum(c.isdigit() for c in text) / size, 4),
        "upper_ratio": round(sum(c.isupper() for c in text) / size, 4),
        "non_ascii_ratio": round(sum(ord(c) > 127 for c in text) / size, 4),
        "n_detections": len(detections),
        "masked_ratio": round(len(covered) / size, 4),
    }
    for entity_type in ENTITY_TYPES:
        stats[f"n_{entity_type}"] = sum(d["type"] == entity_type for d in detections)
    return stats
