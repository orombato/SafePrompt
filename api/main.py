import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.analysis import (
    analyze_enabled,
    analyze_prompt,
    get_model,
    get_model_if_enabled,
    model_info,
    reload_model,
)
from src.demo_ops import demo_enabled, inject_shifted_stats
from src.detection.detector import detect_sensitive_data
from src.feedback import SHAPE_REGEX, get_store
from src.llm import SYSTEM_PROMPT, LLMClient, get_llm
from src.masking import mask_text, unmask_text
from src.request_log import get_request_log, record_request
from src.security import rate_limit, require_api_key
from src.store import store
from src.training.ml_glossary import GLOSSARY, REGRESSION_LINEAIRE_MULTIPLE


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if analyze_enabled():
        get_model()
    yield


app = FastAPI(
    title="SafePrompt",
    description=(
        "Proxy de sécurité : masque les données sensibles avant l'envoi à un LLM. "
        f"Modèle /analyze : régression logistique (classification). "
        f"Hors sujet ici : {REGRESSION_LINEAIRE_MULTIPLE} (cible continue)."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


class PromptPayload(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)

    @field_validator("prompt")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Le prompt ne peut pas être vide")
        return value


class ProxyRequest(PromptPayload):
    pass


class ProxyResponse(BaseModel):
    response: str
    masked_count: int


class FeedbackRequest(BaseModel):
    """Aucun champ libre : impossible d'envoyer un texte ou une valeur réelle."""

    model_config = ConfigDict(extra="forbid")

    error_type: Literal["missed", "false_positive"]
    entity_type: Literal["PERSON", "EMAIL", "PHONE", "CREDIT_CARD", "IBAN", "API_KEY"]
    shape: str | None = Field(default=None, pattern=SHAPE_REGEX)


class AnalyzeRequest(PromptPayload):
    pass


class AnalyzeResponse(BaseModel):
    verdict: str
    confidence: float | None
    detected: dict[str, int]
    n_detections: int
    review: bool


class DriftInjectRequest(BaseModel):
    n: int = Field(40, ge=1, le=500)
    intensity: float = Field(4.0, ge=0.5, le=20.0)


def require_demo() -> None:
    if not demo_enabled():
        raise HTTPException(
            status_code=503,
            detail="Démo MLOps désactivée (SAFEPROMPT_ENABLE_DEMO=1)",
        )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "message": "Requête invalide : vérifiez le schéma d'entrée (Pydantic)",
            "detail": jsonable_encoder(exc.errors()),
        },
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/demo/status", dependencies=[Depends(require_api_key)])
def demo_status() -> dict:
    return {
        "status": "ok",
        "analyze_enabled": analyze_enabled(),
        "demo_enabled": demo_enabled(),
        "production_model": "TF-IDF + régression logistique",
        "regression_lineaire_multiple": REGRESSION_LINEAIRE_MULTIPLE,
        "model": model_info(),
    }


@app.post("/demo/reload-model", dependencies=[Depends(require_api_key), Depends(require_demo)])
def demo_reload_model() -> dict:
    """Recharge models/model.pkl après un réentraînement (partage de volume avec la démo)."""
    info = reload_model()
    if analyze_enabled():
        get_model()
        info["analyze_enabled"] = True
    return info


@app.post(
    "/proxy",
    response_model=ProxyResponse,
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
)
def proxy(request: ProxyRequest, llm: LLMClient = Depends(get_llm)) -> ProxyResponse:
    started = time.perf_counter()
    status = 500

    detections = detect_sensitive_data(request.prompt)
    masked_prompt, mapping = mask_text(request.prompt, detections)

    session_id = store.create_session(mapping)
    try:
        try:
            llm_answer = llm.complete(SYSTEM_PROMPT, masked_prompt)
        except httpx.HTTPError as error:
            status = 502
            raise HTTPException(
                status_code=502,
                detail="Le LLM est indisponible, réessayez dans un instant",
            ) from error

        local_mapping = store.get_mapping(session_id) or {}
        final = unmask_text(llm_answer, local_mapping)
        status = 200
    finally:
        store.delete_session(session_id)
        record_request(request.prompt, detections, started, status)

    return ProxyResponse(response=final, masked_count=len(mapping))


@app.post("/feedback", status_code=201, dependencies=[Depends(require_api_key)])
def feedback(request: FeedbackRequest) -> dict:
    if not get_store().add(request.error_type, request.entity_type, request.shape):
        raise HTTPException(status_code=503, detail="Journal de feedback plein")
    return {"status": "recorded"}


@app.get("/feedback/summary", dependencies=[Depends(require_api_key)])
def feedback_summary() -> dict:
    return get_store().summary()


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
)
def analyze(request: AnalyzeRequest, model=Depends(get_model_if_enabled)) -> AnalyzeResponse:
    """Second avis du modèle model.pkl : ne renvoie que des compteurs, jamais de valeur."""
    return AnalyzeResponse(**analyze_prompt(request.prompt, model))


@app.get("/feedback/export", dependencies=[Depends(require_api_key)])
def feedback_export() -> dict:
    """Journal de feedback (type, entité, forme) : jamais de valeur. Alimente la boucle."""
    return {"records": get_store().records()}


@app.get(
    "/monitoring/export",
    response_class=PlainTextResponse,
    dependencies=[Depends(require_api_key)],
)
def monitoring_export(limit: Annotated[int, Query(ge=1, le=5000)] = 1000) -> str:
    """Statistiques anonymes des dernières requêtes (nombres seulement), au format CSV."""
    return get_request_log().to_csv(limit)


@app.get("/demo/glossary", dependencies=[Depends(require_api_key)])
def demo_glossary() -> dict:
    return {
        "regression_lineaire_multiple": REGRESSION_LINEAIRE_MULTIPLE,
        "entries": GLOSSARY,
        "production_model": "TF-IDF + régression logistique (classification)",
    }


@app.post(
    "/demo/inject-drift",
    dependencies=[Depends(require_api_key), Depends(require_demo)],
)
def demo_inject_drift(request: DriftInjectRequest) -> dict:
    added = inject_shifted_stats(request.n, request.intensity)
    return {"added": added, "n": request.n, "intensity": request.intensity}
