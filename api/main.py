from fastapi import Depends, FastAPI
from pydantic import BaseModel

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
        llm_answer = llm.complete(SYSTEM_PROMPT, masked_prompt)

        # 4. Unmasking local avec le mapping de la session
        local_mapping = store.get_mapping(session_id) or {}
        final = unmask_text(llm_answer, local_mapping)
    finally:
        # 5. Le mapping est supprimé dans tous les cas
        store.delete_session(session_id)

    return ProxyResponse(response=final, masked_count=len(mapping))
