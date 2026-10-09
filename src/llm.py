import os
from functools import lru_cache
from typing import Protocol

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


class OpenAICompatibleLLM:
    """
    Client pour toute API au format OpenAI (Gemini, Groq, OpenRouter, Mistral...).
    Ne reçoit QUE le prompt masqué. N'écrit rien dans les logs.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 1000,
        timeout: float = 60.0,
    ):
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._max_tokens = max_tokens
        self._timeout = timeout

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        import httpx

        response = httpx.post(
            f"{self._base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={
                "model": self._model,
                "max_tokens": self._max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=self._timeout,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"] or ""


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
        )
    return FakeLLM()


def get_llm() -> LLMClient:
    return _build_llm()
