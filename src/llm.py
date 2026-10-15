import os
import time
from functools import lru_cache
from typing import Protocol

import httpx
from dotenv import load_dotenv

load_dotenv()  # lit .env (ignoré par Git) s'il existe

DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_MODEL = "gemini-3.5-flash"

SYSTEM_PROMPT = (
    "Les données sensibles du message ont été remplacées par des tokens entre crochets, "
    "par exemple [PERSON_1], [EMAIL_1], [PHONE_1], [CREDIT_CARD_1], [IBAN_1], [API_KEY_1]. "
    "Tu dois conserver ces tokens EXACTEMENT tels quels dans ta réponse : "
    "ne les modifie pas, ne les traduis pas, ne les supprime pas et n'essaie pas de deviner "
    "les valeurs qu'ils remplacent."
)


class LLMClient(Protocol):
    def complete(self, system_prompt: str, user_prompt: str) -> str: ...


class FakeLLM:
    """LLM de test : répète le prompt masqué. Aucun réseau, aucune clé."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return f"Reçu : {user_prompt}"


class AnthropicLLM:
    """Client Claude. Ne reçoit QUE le prompt masqué."""

    def __init__(
        self, api_key: str, model: str = DEFAULT_ANTHROPIC_MODEL, max_tokens: int = 1000
    ):
        from anthropic import Anthropic

        self._client = Anthropic(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        message = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return "".join(b.text for b in message.content if b.type == "text")


RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class OpenAICompatibleLLM:
    """
    Client pour toute API au format OpenAI (Gemini, Groq, OpenRouter, Mistral...).
    Ne reçoit QUE le prompt masqué. N'écrit rien dans les logs.
    Reprend les erreurs passagères (429, 5xx, réseau) puis, si configuré, essaie un modèle de secours.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 1000,
        timeout: float = 60.0,
        retries: int = 2,
        backoff: float = 1.5,
        fallback_model: str | None = None,
    ):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._retries = retries
        self._backoff = backoff
        self._fallback_model = fallback_model

    def _post(self, model: str, system_prompt: str, user_prompt: str) -> httpx.Response:
        return httpx.post(
            f"{self._base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": model,
                "max_tokens": self._max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self._timeout,
        )

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        models = [self._model]
        if self._fallback_model and self._fallback_model != self._model:
            models.append(self._fallback_model)

        last_response = None
        last_error = None
        for model in models:
            for attempt in range(self._retries + 1):
                if attempt:
                    time.sleep(self._backoff * attempt)
                try:
                    response = self._post(model, system_prompt, user_prompt)
                except httpx.TransportError as error:
                    last_error, last_response = error, None
                    continue
                if response.status_code not in RETRYABLE_STATUS:
                    response.raise_for_status()
                    return response.json()["choices"][0]["message"]["content"] or ""
                last_response, last_error = response, None

        if last_response is not None:
            last_response.raise_for_status()
        raise last_error


@lru_cache(maxsize=1)
def _build_llm() -> LLMClient:
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if anthropic_key:
        return AnthropicLLM(
            anthropic_key, os.getenv("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
        )
    api_key = os.getenv("LLM_API_KEY")
    if api_key:
        return OpenAICompatibleLLM(
            api_key,
            os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL),
            os.getenv("LLM_MODEL", DEFAULT_MODEL),
            retries=int(os.getenv("LLM_RETRIES", "2")),
            fallback_model=os.getenv("LLM_FALLBACK_MODEL") or None,
        )
    return FakeLLM()


def get_llm() -> LLMClient:
    return _build_llm()
