"""Journal de feedback SANS CONTENU : jamais de texte, jamais de valeur réelle.

On enregistre seulement : date, type d'erreur, type d'entité et la FORME de la donnée
(D = chiffre, L = lettre, séparateurs conservés), calculée localement.
"""
import json
import os
import re
import tempfile
import threading
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ERROR_TYPES = ("missed", "false_positive")
ENTITY_TYPES = ("PERSON", "EMAIL", "PHONE", "CREDIT_CARD", "IBAN", "API_KEY")
SHAPE_REGEX = r"^[DL +.@_/()-]{1,60}$"
SHAPE_PATTERN = re.compile(SHAPE_REGEX)
SEPARATORS = set(" +.@_/()-")
DEFAULT_MAX_RECORDS = 1000

_LOCK = threading.Lock()


def shape_of(value: str) -> str:
    """Forme d'une valeur : chiffres -> D, lettres -> L. À calculer en LOCAL."""
    out = []
    for char in value[:60]:
        if char.isdigit():
            out.append("D")
        elif char.isalpha():
            out.append("L")
        elif char in SEPARATORS:
            out.append(char)
        else:
            out.append(" ")
    return "".join(out)


class FeedbackStore:
    def __init__(self, path, max_records: int = DEFAULT_MAX_RECORDS):
        self._path = Path(path)
        self._max = max_records

    def add(self, error_type: str, entity_type: str, shape: str | None = None) -> bool:
        """Ajoute un enregistrement. Retourne False si le journal est plein."""
        if error_type not in ERROR_TYPES:
            raise ValueError("error_type invalide")
        if entity_type not in ENTITY_TYPES:
            raise ValueError("entity_type invalide")
        if shape is not None and not SHAPE_PATTERN.match(shape):
            raise ValueError("forme invalide : seuls D, L et des séparateurs sont permis")
        record = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "error_type": error_type,
            "entity_type": entity_type,
            "shape": shape,
        }
        with _LOCK:
            if self._count() >= self._max:
                return False
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return True

    def _count(self) -> int:
        if not self._path.exists():
            return 0
        with self._path.open(encoding="utf-8") as file:
            return sum(1 for _ in file)

    def records(self) -> list[dict]:
        if not self._path.exists():
            return []
        with self._path.open(encoding="utf-8") as file:
            return [json.loads(line) for line in file if line.strip()]

    def summary(self) -> dict:
        records = self.records()
        return {
            "total": len(records),
            "by_error_type": dict(Counter(r["error_type"] for r in records)),
            "by_entity_type": dict(Counter(r["entity_type"] for r in records)),
        }


def get_store() -> FeedbackStore:
    path = os.getenv("SAFEPROMPT_FEEDBACK_FILE") or (
        Path(tempfile.gettempdir()) / "safeprompt_feedback.jsonl"
    )
    max_records = int(os.getenv("SAFEPROMPT_FEEDBACK_MAX", str(DEFAULT_MAX_RECORDS)))
    return FeedbackStore(path, max_records)
