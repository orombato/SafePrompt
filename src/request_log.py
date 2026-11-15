"""Journal des requêtes SANS CONTENU, pour la surveillance.

On n'enregistre que des NOMBRES : date, statut HTTP, durée et statistiques anonymes
(longueur, ratios, nombre de détections par type). Jamais le texte du prompt.
"""
import csv
import io
import json
import os
import tempfile
import threading
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path

from src.anon_stats import ENTITY_TYPES, anonymous_stats

STAT_COLUMNS = [
    "n_chars",
    "n_words",
    "digit_ratio",
    "upper_ratio",
    "non_ascii_ratio",
    "n_detections",
    "masked_ratio",
    *[f"n_{entity}" for entity in ENTITY_TYPES],
]
COLUMNS = ["ts", "status", "duration_ms", *STAT_COLUMNS]
DEFAULT_MAX_RECORDS = 5000

_LOCK = threading.Lock()


class RequestLog:
    def __init__(self, path, max_records: int = DEFAULT_MAX_RECORDS):
        self._path = Path(path)
        self._max = max_records

    def add(self, stats: dict, duration_ms: float, status: int) -> bool:
        """Ajoute une ligne (nombres seulement). Retourne False si le journal est plein."""
        record = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": int(status),
            "duration_ms": round(float(duration_ms), 1),
            **{column: stats[column] for column in STAT_COLUMNS},
        }
        with _LOCK:
            if self._count() >= self._max:
                return False
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")
        return True

    def _count(self) -> int:
        if not self._path.exists():
            return 0
        with self._path.open(encoding="utf-8") as file:
            return sum(1 for _ in file)

    def records(self, limit: int | None = None) -> list[dict]:
        if not self._path.exists():
            return []
        with self._path.open(encoding="utf-8") as file:
            rows = [json.loads(line) for line in file if line.strip()]
        return rows[-limit:] if limit else rows

    def to_csv(self, limit: int | None = None) -> str:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(self.records(limit))
        return buffer.getvalue()


def get_request_log() -> RequestLog:
    path = os.getenv("SAFEPROMPT_REQUEST_LOG_FILE") or (
        Path(tempfile.gettempdir()) / "safeprompt_requests.jsonl"
    )
    max_records = int(os.getenv("SAFEPROMPT_REQUEST_LOG_MAX", str(DEFAULT_MAX_RECORDS)))
    return RequestLog(path, max_records)


def record_request(prompt: str, detections: list[dict], started: float, status: int) -> None:
    """Enregistre les statistiques anonymes. Ne doit JAMAIS faire échouer une requête."""
    with suppress(OSError, ValueError):
        stats = anonymous_stats(prompt, detections)
        get_request_log().add(stats, (time.perf_counter() - started) * 1000, status)
