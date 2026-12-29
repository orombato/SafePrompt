"""Second avis du modèle model.pkl (TF-IDF + régression logistique).

Le modèle classe un texte en PERSON / NON_PERSON mais ne dit pas OÙ se trouve le nom :
il ne décide donc JAMAIS du masquage. /analyze ne renvoie que des compteurs, jamais de valeur.
"""
import hashlib
import os
import pickle
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException

from src.anon_stats import ENTITY_TYPES
from src.detection.detector import detect_sensitive_data

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model.pkl"
TRUTHY = {"1", "true", "yes"}


def analyze_enabled() -> bool:
    return os.getenv("SAFEPROMPT_ENABLE_ANALYZE", "").strip().lower() in TRUTHY


@lru_cache(maxsize=1)
def _load_model(path: str):
    # Fichier versionné dans le dépôt (donc de confiance) : jamais un fichier fourni par un utilisateur.
    return pickle.loads(Path(path).read_bytes())


def get_model():
    return _load_model(os.getenv("SAFEPROMPT_MODEL_PATH") or str(DEFAULT_MODEL_PATH))


def get_model_if_enabled():
    """Dépendance FastAPI : le modèle n'est chargé (donc scikit-learn importé) que si activé."""
    if not analyze_enabled():
        raise HTTPException(
            status_code=503,
            detail="/analyze est désactivé (définir SAFEPROMPT_ENABLE_ANALYZE=1 pour l'activer)",
        )
    return get_model()


def model_info(path: str | Path | None = None) -> dict:
    """Métadonnées du modèle publié (sans charger scikit-learn)."""
    target = Path(path or os.getenv("SAFEPROMPT_MODEL_PATH") or str(DEFAULT_MODEL_PATH))
    if not target.exists():
        return {"loaded": False, "path": str(target)}
    raw = target.read_bytes()
    return {
        "loaded": True,
        "path": str(target),
        "sha256": hashlib.sha256(raw).hexdigest()[:12],
        "size_bytes": len(raw),
        "mtime": datetime.fromtimestamp(target.stat().st_mtime, UTC).isoformat(timespec="seconds"),
    }


def reload_model() -> dict:
    """Invalide le cache du modèle après une mise à jour de models/model.pkl."""
    _load_model.cache_clear()
    return model_info()


def analyze_prompt(text: str, model, detections: list[dict] | None = None) -> dict:
    if detections is None:
        detections = detect_sensitive_data(text)
    counts = Counter(d["type"] for d in detections)
    detected = {entity: counts.get(entity, 0) for entity in ENTITY_TYPES}

    verdict = str(model.predict([text])[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = round(float(max(model.predict_proba([text])[0])), 4)

    return {
        "verdict": verdict,
        "confidence": confidence,
        "detected": detected,
        "n_detections": len(detections),
        # Le modèle voit une personne, le détecteur non : à vérifier (rien n'est masqué en plus)
        "review": verdict == "PERSON" and detected["PERSON"] == 0,
    }
