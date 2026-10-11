import pytest


@pytest.fixture(autouse=True)
def neutral_security_env(monkeypatch, tmp_path):
    """Tests déterministes : pas de clé d'accès, pas de limite de débit, feedback isolé."""
    monkeypatch.delenv("SAFEPROMPT_API_KEY", raising=False)
    monkeypatch.setenv("SAFEPROMPT_RATE_LIMIT", "0")
    monkeypatch.setenv("SAFEPROMPT_FEEDBACK_FILE", str(tmp_path / "feedback.jsonl"))
    monkeypatch.delenv("SAFEPROMPT_FEEDBACK_MAX", raising=False)
