import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.feedback import SHAPE_PATTERN, FeedbackStore, shape_of

client = TestClient(app)
GOOD = {"error_type": "missed", "entity_type": "PHONE", "shape": "+DDD DD DD DDD DD"}


def _file() -> Path:
    return Path(os.environ["SAFEPROMPT_FEEDBACK_FILE"])


# ---------- shape_of : la valeur ne sort jamais ----------

def test_shape_hides_phone_digits():
    assert shape_of("+261 34 12 345 67") == "+DDD DD DD DDD DD"


def test_shape_hides_email_letters():
    assert shape_of("jean@example.com") == "LLLL@LLLLLLL.LLL"


def test_shape_replaces_unknown_characters():
    shape = shape_of("a#1")
    assert shape == "L D"
    assert SHAPE_PATTERN.match(shape)


def test_shape_is_truncated():
    assert len(shape_of("1" * 100)) == 60


# ---------- le journal ----------

def test_store_records_only_four_fields(tmp_path):
    store = FeedbackStore(tmp_path / "f.jsonl")
    assert store.add("missed", "PHONE", "+DDD DD") is True
    record = store.records()[0]
    assert set(record) == {"ts", "error_type", "entity_type", "shape"}


def test_store_rejects_invalid_values(tmp_path):
    store = FeedbackStore(tmp_path / "f.jsonl")
    with pytest.raises(ValueError):
        store.add("autre", "PHONE")
    with pytest.raises(ValueError):
        store.add("missed", "ADRESSE")
    with pytest.raises(ValueError):
        store.add("missed", "PHONE", "0612345678")


def test_store_is_capped(tmp_path):
    store = FeedbackStore(tmp_path / "f.jsonl", max_records=2)
    assert store.add("missed", "EMAIL") is True
    assert store.add("missed", "EMAIL") is True
    assert store.add("missed", "EMAIL") is False
    assert len(store.records()) == 2


def test_store_summary(tmp_path):
    store = FeedbackStore(tmp_path / "f.jsonl")
    store.add("missed", "PHONE")
    store.add("missed", "EMAIL")
    store.add("false_positive", "PERSON")
    assert store.summary() == {
        "total": 3,
        "by_error_type": {"missed": 2, "false_positive": 1},
        "by_entity_type": {"PHONE": 1, "EMAIL": 1, "PERSON": 1},
    }


# ---------- l'API : refus de tout contenu réel ----------

def test_feedback_is_recorded():
    response = client.post("/feedback", json=GOOD)
    assert response.status_code == 201
    assert len(_file().read_text().splitlines()) == 1


def test_extra_text_field_is_refused_and_nothing_written():
    response = client.post("/feedback", json={**GOOD, "text": "Jean Dupont"})
    assert response.status_code == 422
    assert not _file().exists()


def test_real_phone_number_is_refused():
    response = client.post("/feedback", json={**GOOD, "shape": "+261 34 12 345 67"})
    assert response.status_code == 422
    assert not _file().exists()


def test_real_email_is_refused():
    response = client.post("/feedback", json={**GOOD, "shape": "jean@example.com"})
    assert response.status_code == 422


def test_unknown_entity_type_is_refused():
    assert client.post("/feedback", json={**GOOD, "entity_type": "ADRESSE"}).status_code == 422


def test_shape_is_optional():
    body = {"error_type": "false_positive", "entity_type": "PERSON"}
    assert client.post("/feedback", json=body).status_code == 201


def test_file_never_contains_free_text():
    client.post("/feedback", json=GOOD)
    content = _file().read_text()
    assert "Jean" not in content and "@" not in content
    assert "+DDD DD DD DDD DD" in content


def test_summary_counts():
    client.post("/feedback", json=GOOD)
    client.post("/feedback", json={"error_type": "false_positive", "entity_type": "PERSON"})
    assert client.get("/feedback/summary").json() == {
        "total": 2,
        "by_error_type": {"missed": 1, "false_positive": 1},
        "by_entity_type": {"PHONE": 1, "PERSON": 1},
    }


def test_full_journal_returns_503(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_FEEDBACK_MAX", "1")
    assert client.post("/feedback", json=GOOD).status_code == 201
    assert client.post("/feedback", json=GOOD).status_code == 503


# ---------- authentification ----------

def test_feedback_requires_key_when_configured(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_API_KEY", "cle-de-test")
    assert client.post("/feedback", json=GOOD).status_code == 401
    assert client.get("/feedback/summary").status_code == 401
    ok = client.post("/feedback", json=GOOD, headers={"X-API-Key": "cle-de-test"})
    assert ok.status_code == 201
