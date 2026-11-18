import csv
import io
import json
import os
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.llm import FakeLLM, get_llm
from src.request_log import COLUMNS, STAT_COLUMNS, RequestLog

client = TestClient(app)
PROMPT = "Bonjour Jean Dupont, mon email est jean.dupont@example.com et ma carte 4111 1111 1111 1111."


@pytest.fixture(autouse=True)
def fake_llm():
    app.dependency_overrides[get_llm] = lambda: FakeLLM()
    yield
    app.dependency_overrides.clear()


def _log_path() -> Path:
    return Path(os.environ["SAFEPROMPT_REQUEST_LOG_FILE"])


def _lines() -> list[dict]:
    path = _log_path()
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_request_is_logged_with_numbers_only():
    assert client.post("/proxy", json={"prompt": PROMPT}).status_code == 200
    rows = _lines()
    assert len(rows) == 1
    row = rows[0]
    assert set(row) == set(COLUMNS)
    assert row["status"] == 200
    assert all(isinstance(row[c], (int, float)) for c in COLUMNS if c != "ts")
    assert row["n_PERSON"] >= 1
    assert row["n_EMAIL"] == 1
    assert row["n_CREDIT_CARD"] == 1


def test_log_never_contains_prompt_content():
    client.post("/proxy", json={"prompt": PROMPT})
    raw = _log_path().read_text(encoding="utf-8")
    for fragment in ["Jean", "Dupont", "example", "4111", "@"]:
        assert fragment not in raw


def test_failed_llm_is_logged_as_502():
    class Unavailable:
        def complete(self, system_prompt, user_prompt):
            raise httpx.ConnectError("indisponible")

    app.dependency_overrides[get_llm] = lambda: Unavailable()
    assert client.post("/proxy", json={"prompt": PROMPT}).status_code == 502
    assert _lines()[0]["status"] == 502


def test_unexpected_error_is_logged_as_500():
    class Broken:
        def complete(self, system_prompt, user_prompt):
            raise RuntimeError("panne")

    app.dependency_overrides[get_llm] = lambda: Broken()
    failing = TestClient(app, raise_server_exceptions=False)
    assert failing.post("/proxy", json={"prompt": PROMPT}).status_code == 500
    assert _lines()[0]["status"] == 500


def test_log_failure_never_breaks_the_request(monkeypatch, tmp_path):
    blocker = tmp_path / "bloqueur"
    blocker.write_text("je suis un fichier, pas un dossier")
    monkeypatch.setenv("SAFEPROMPT_REQUEST_LOG_FILE", str(blocker / "requests.jsonl"))
    assert client.post("/proxy", json={"prompt": PROMPT}).status_code == 200


def test_detection_runs_once_per_request(monkeypatch):
    import api.main as main_module
    import src.detection.detector as detector_module
    import src.masking as masking_module

    calls = []
    real = detector_module.detect_sensitive_data

    def counting(text):
        calls.append(1)
        return real(text)

    for module in (main_module, masking_module, detector_module):
        monkeypatch.setattr(module, "detect_sensitive_data", counting)
    client.post("/proxy", json={"prompt": PROMPT})
    assert len(calls) == 1


def test_export_csv_has_header_and_rows():
    client.post("/proxy", json={"prompt": PROMPT})
    client.post("/proxy", json={"prompt": "La commande est prête."})
    response = client.get("/monitoring/export")
    assert response.status_code == 200
    rows = list(csv.reader(io.StringIO(response.text)))
    assert rows[0] == COLUMNS
    assert len(rows) == 3
    assert "Jean" not in response.text


def test_export_limit_keeps_the_last_rows():
    for _ in range(3):
        client.post("/proxy", json={"prompt": PROMPT})
    rows = list(csv.reader(io.StringIO(client.get("/monitoring/export?limit=1").text)))
    assert len(rows) == 2


def test_export_empty_gives_header_only():
    assert client.get("/monitoring/export").text.strip() == ",".join(COLUMNS)


def test_export_rejects_invalid_limit():
    assert client.get("/monitoring/export?limit=0").status_code == 422


def test_export_requires_key_when_configured(monkeypatch):
    monkeypatch.setenv("SAFEPROMPT_API_KEY", "cle-de-test")
    assert client.get("/monitoring/export").status_code == 401
    ok = client.get("/monitoring/export", headers={"X-API-Key": "cle-de-test"})
    assert ok.status_code == 200


def test_log_is_capped(tmp_path):
    log = RequestLog(tmp_path / "x.jsonl", max_records=2)
    stats = {column: 0 for column in STAT_COLUMNS}
    assert log.add(stats, 1.0, 200) is True
    assert log.add(stats, 1.0, 200) is True
    assert log.add(stats, 1.0, 200) is False
    assert len(log.records()) == 2


def test_columns_match_the_evidently_reference():
    header = Path("monitoring/data/reference_stats.csv").read_text().splitlines()[0]
    assert header.split(",") == STAT_COLUMNS


def test_feedback_export_has_no_content():
    body = {"error_type": "missed", "entity_type": "PHONE", "shape": "DDD DD DDD DD"}
    assert client.post("/feedback", json=body).status_code == 201
    records = client.get("/feedback/export").json()["records"]
    assert len(records) == 1
    assert set(records[0]) == {"ts", "error_type", "entity_type", "shape"}
    assert records[0]["shape"] == "DDD DD DDD DD"
