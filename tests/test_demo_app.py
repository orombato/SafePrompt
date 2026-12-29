from types import SimpleNamespace

import httpx
import pandas as pd

from demo_app import helpers
from src.request_log import STAT_COLUMNS


def test_build_prompt_is_deterministic_and_fictional():
    a = helpers.build_prompt(n_words=12, digit_ratio=0.25, include_person=True, include_email=True)
    b = helpers.build_prompt(n_words=12, digit_ratio=0.25, include_person=True, include_email=True)
    assert a == b
    assert "example.org" in a
    assert "REF" in a
    assert any(name in a for name in helpers.FAKE_FIRST_NAMES)


def test_headers():
    assert helpers.headers("") == {}
    assert helpers.headers("cle") == {"X-API-Key": "cle"}


def _mock_http(monkeypatch, routes):
    def fake_request(method, url, *, headers=None, timeout=None, **kwargs):
        path = url.split("8000", 1)[-1] if "8000" in url else url
        handler = routes.get((method, path))
        if handler is None:
            raise AssertionError(f"Requête inattendue : {method} {path}")
        status, payload = handler(kwargs)
        if isinstance(payload, str):
            return httpx.Response(status, text=payload, request=httpx.Request(method, url))
        return httpx.Response(status, json=payload, request=httpx.Request(method, url))

    monkeypatch.setattr(helpers.httpx, "request", fake_request)


def test_predict_calls_proxy_and_analyze(monkeypatch):
    _mock_http(
        monkeypatch,
        {
            ("POST", "/proxy"): lambda kw: (200, {"response": "Bonjour [PERSON_1].", "masked_count": 1}),
            ("POST", "/analyze"): lambda kw: (
                200,
                {"verdict": "PERSON", "confidence": 0.9, "detected": {}, "n_detections": 1, "review": False},
            ),
        },
    )
    result = helpers.predict("Bonjour Alice Exemple.")
    assert result["proxy"]["masked_count"] == 1
    assert result["analyze"]["verdict"] == "PERSON"
    assert result["analyze_error"] is None


def test_inject_drift_and_seed_feedback(monkeypatch):
    posted = []

    def feedback(kw):
        posted.append(kw["json"])
        return (201, {"status": "recorded"})

    _mock_http(
        monkeypatch,
        {
            ("POST", "/demo/inject-drift"): lambda kw: (200, {"added": kw["json"]["n"]}),
            ("GET", "/feedback/summary"): lambda kw: (200, {"total": 0}),
            ("POST", "/feedback"): feedback,
        },
    )
    assert helpers.inject_drift(12, 5.0)["added"] == 12
    assert helpers.seed_feedback() == len(helpers.FICTIONAL_FEEDBACK)
    assert all(set(item) <= {"error_type", "entity_type", "shape"} for item in posted)


def test_evaluate_drift_uses_evidently(monkeypatch, tmp_path):
    frame = pd.DataFrame(
        {
            "ts": ["2026-01-01T00:00:00+00:00"] * 30,
            "status": [200] * 30,
            "duration_ms": [12.0] * 30,
            **{col: [1.0] * 30 for col in STAT_COLUMNS},
        }
    )
    csv_text = frame.to_csv(index=False)
    ref_path = tmp_path / "ref.csv"
    ref_path.write_text(csv_text, encoding="utf-8")
    _mock_http(monkeypatch, {("GET", "/monitoring/export"): lambda kw: (200, csv_text)})
    fake_drift = SimpleNamespace(
        REFERENCE=ref_path,
        load_export=lambda text: pd.read_csv(__import__("io").StringIO(text)),
        check_drift=lambda ref, cur: {"share": 0.6, "count": 3, "drifted": ["n_chars"]},
        infra_summary=lambda cur: {"p95_latency_ms": 12.0, "error_rate": 0.0, "n_requests": 30},
    )
    import sys

    monkeypatch.setitem(sys.modules, "monitoring.check_drift", fake_drift)
    monkeypatch.setitem(
        sys.modules,
        "monitoring",
        SimpleNamespace(check_drift=fake_drift),
    )
    report = helpers.evaluate_drift()
    assert report["alert"] is True
    assert report["drift"]["share"] == 0.6


def test_run_retrain_loop_calls_pipeline_and_reload(monkeypatch):
    import retrain_pipeline

    status = {"status": "ok", "model": {"sha256": "abc"}}
    calls = []

    def fake_http(method, url, *, headers=None, timeout=None, **kwargs):
        return httpx.Response(
            200,
            json=status,
            request=httpx.Request(method, url),
        )

    monkeypatch.setattr(helpers.httpx, "request", fake_http)
    monkeypatch.setattr(
        helpers,
        "evaluate_drift",
        lambda *a, **k: {
            "n_rows": 40,
            "drift": {"share": 0.6, "count": 3, "drifted": ["n_chars"]},
            "infra": {"p95_latency_ms": 12.0, "error_rate": 0.0},
            "alert": True,
            "message": "ALERTE",
        },
    )
    monkeypatch.setattr(helpers, "seed_feedback", lambda *a, **k: 0)
    monkeypatch.setattr(
        retrain_pipeline,
        "run",
        lambda *a, **k: calls.append(k)
        or {
            "action": "retrained",
            "promoted": True,
            "message": "modèle promu",
            "metrics": {"f1_before": 0.94, "f1_after": 0.95, "f1_delta": 0.01},
            "dvc_snapshot": {"path": "data/feedback/production_stats.csv", "rows": 40, "versioned": True},
        },
    )
    result = helpers.run_retrain_loop()
    assert result["promoted"] is True
    assert len(result["steps"]) == 5
    assert calls[0]["api_key"] == helpers.DEFAULT_API_KEY
