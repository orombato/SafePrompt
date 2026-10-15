from typing import Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.analysis import analyze_prompt, get_model_if_enabled
from src.feedback import SHAPE_REGEX, get_store
from src.llm import SYSTEM_PROMPT, LLMClient, get_llm
from src.masking import mask_text, unmask_text
from src.security import rate_limit, require_api_key
from src.store import store

app = FastAPI(
    title="SafePrompt",
    description="Proxy de sécurité : masque les données sensibles avant l'envoi à un LLM externe.",
    version="0.1.0",
)


class ProxyRequest(BaseModel):
    prompt: str


class ProxyResponse(BaseModel):
    response: str
    masked_count: int


class FeedbackRequest(BaseModel):
    """Aucun champ libre : impossible d'envoyer un texte ou une valeur réelle."""

    model_config = ConfigDict(extra="forbid")

    error_type: Literal["missed", "false_positive"]
    entity_type: Literal["PERSON", "EMAIL", "PHONE", "CREDIT_CARD", "IBAN", "API_KEY"]
    shape: str | None = Field(default=None, pattern=SHAPE_REGEX)


class AnalyzeRequest(BaseModel):
    prompt: str


class AnalyzeResponse(BaseModel):
    verdict: str
    confidence: float | None
    detected: dict[str, int]
    n_detections: int
    review: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post(
    "/proxy",
    response_model=ProxyResponse,
    dependencies=[Depends(require_api_key), Depends(rate_limit)],
)
def proxy(request: ProxyRequest, llm: LLMClient = Depends(get_llm)) -> ProxyResponse:
    # 1. Détection + masquage (local)
    masked_prompt, mapping = mask_text(request.prompt)

    # 2. Le mapping reste local, avec expiration
    session_id = store.create_session(mapping)
    try:
        # 3. Le LLM ne reçoit QUE le prompt masqué
        try:
            llm_answer = llm.complete(SYSTEM_PROMPT, masked_prompt)
        except httpx.HTTPError as error:
            raise HTTPException(
                status_code=502,
                detail="Le LLM est indisponible, réessayez dans un instant",
            ) from error

        # 4. Unmasking local avec le mapping de la session
        local_mapping = store.get_mapping(session_id) or {}
        final = unmask_text(llm_answer, local_mapping)
    finally:
        # 5. Le mapping est supprimé dans tous les cas
        store.delete_session(session_id)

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
