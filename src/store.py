import secrets
import threading
import time
from collections.abc import Callable

DEFAULT_TTL_SECONDS = 300  # 5 minutes


class MappingStore:
    """
    Stockage LOCAL et temporaire des mappings token -> valeur sensible.

    - en mémoire uniquement (rien n'est écrit sur disque)
    - chaque session expire après `ttl_seconds`
    - ne loggue ni n'affiche jamais les valeurs
    """

    def __init__(
        self,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._ttl = ttl_seconds
        self._clock = clock
        self._sessions: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    def create_session(self, mapping: dict) -> str:
        """Enregistre une copie du mapping et retourne un identifiant de session."""
        session_id = secrets.token_urlsafe(24)
        expires_at = self._clock() + self._ttl
        with self._lock:
            self._sessions[session_id] = (expires_at, dict(mapping))
        return session_id

    def get_mapping(self, session_id: str) -> dict | None:
        """Retourne une copie du mapping, ou None s'il est inconnu ou expiré."""
        with self._lock:
            entry = self._sessions.get(session_id)
            if entry is None:
                return None
            expires_at, mapping = entry
            if self._clock() >= expires_at:
                del self._sessions[session_id]
                return None
            return dict(mapping)

    def delete_session(self, session_id: str) -> None:
        """Supprime une session (à appeler juste après le unmasking)."""
        with self._lock:
            self._sessions.pop(session_id, None)

    def purge_expired(self) -> int:
        """Supprime toutes les sessions expirées et retourne leur nombre."""
        now = self._clock()
        with self._lock:
            expired = [sid for sid, (exp, _) in self._sessions.items() if now >= exp]
            for sid in expired:
                del self._sessions[sid]
            return len(expired)

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def __repr__(self) -> str:
        # Volontairement : jamais de contenu, seulement le nombre de sessions
        return f"<MappingStore sessions={len(self)} ttl={self._ttl}s>"


# Instance partagée par l'application
store = MappingStore()
