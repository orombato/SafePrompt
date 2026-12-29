"""Opérations réservées à la démo MLOps (injection de dérive, jamais de texte réel)."""
from __future__ import annotations

import os
import random

from src.anon_stats import ENTITY_TYPES
from src.request_log import STAT_COLUMNS, get_request_log

TRUTHY = {"1", "true", "yes"}


def demo_enabled() -> bool:
    return os.getenv("SAFEPROMPT_ENABLE_DEMO", "").strip().lower() in TRUTHY


def inject_shifted_stats(n: int = 40, intensity: float = 4.0) -> int:
    """Ajoute n lignes de stats artificiellement décalées (aucun prompt)."""
    log = get_request_log()
    rng = random.Random(0)
    added = 0
    for _ in range(n):
        stats = {
            "n_chars": int(80 * intensity + rng.randint(0, 40)),
            "n_words": int(20 * intensity + rng.randint(0, 10)),
            "digit_ratio": min(0.99, 0.15 * intensity),
            "upper_ratio": min(0.99, 0.08 * intensity),
            "non_ascii_ratio": min(0.99, 0.12 * intensity),
            "n_detections": int(3 * intensity),
            "masked_ratio": min(0.99, 0.2 * intensity),
        }
        for entity in ENTITY_TYPES:
            stats[f"n_{entity}"] = int(intensity) if entity == "PHONE" else 0
        missing = [c for c in STAT_COLUMNS if c not in stats]
        if missing:
            raise RuntimeError(f"colonnes manquantes : {missing}")
        if log.add(stats, duration_ms=800 * intensity, status=200):
            added += 1
    return added
