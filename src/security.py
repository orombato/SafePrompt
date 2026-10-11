import hmac
import os
import threading
import time
from collections import deque
from typing import Annotated

from fastapi import Header, HTTPException


def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Exige l'en-tête X-API-Key si SAFEPROMPT_API_KEY est définie (sinon : mode local)."""
    expected = os.getenv("SAFEPROMPT_API_KEY")
    if not expected:
        return
    if x_api_key is None or not hmac.compare_digest(
        x_api_key.encode(), expected.encode()
    ):
        raise HTTPException(status_code=401, detail="Clé d'accès invalide ou absente")


class RateLimiter:
    """Limite globale de requêtes par minute (protège le quota du LLM)."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()

    def check(self) -> None:
        limit = int(os.getenv("SAFEPROMPT_RATE_LIMIT", "30"))
        if limit <= 0:
            return
        now = self._clock()
        with self._lock:
            while self._hits and now - self._hits[0] >= 60:
                self._hits.popleft()
            if len(self._hits) >= limit:
                raise HTTPException(
                    status_code=429, detail="Trop de requêtes, réessayez dans une minute"
                )
            self._hits.append(now)


limiter = RateLimiter()


def rate_limit() -> None:
    limiter.check()
