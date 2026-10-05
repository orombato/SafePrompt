from typing import Protocol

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


_client: LLMClient = FakeLLM()


def get_llm() -> LLMClient:
    return _client
