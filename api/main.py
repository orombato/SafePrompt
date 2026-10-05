from fastapi import FastAPI

app = FastAPI(
    title="SafePrompt",
    description="Proxy de sécurité : masque les données sensibles avant l'envoi à un LLM externe.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
