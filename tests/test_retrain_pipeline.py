import json
from types import SimpleNamespace
from typing import ClassVar

import pandas as pd
import pytest

import retrain_pipeline as rp

ORIGINAL_SNAPSHOT = rp.snapshot_dataset_dvc


class FakeDrift:
    REFERENCE = None
    LAST_METRICS: ClassVar[dict] = {"f1_before": 0.94, "f1_after": 0.95, "f1_delta": 0.01, "promoted": True}

    @staticmethod
    def fetch_csv(url, path, api_key):
        return "ok"

    @staticmethod
    def load_export(text):
        return pd.DataFrame(
            {"n_chars": [1, 2], "duration_ms": [10, 10], "status": [200, 200]}
        )

    @staticmethod
    def check_drift(reference, current):
        return {"share": 0.5, "count": 4, "drifted": ["n_chars"]}

    @staticmethod
    def infra_summary(current):
        return {"p95_latency_ms": 10, "error_rate": 0, "n_requests": 2}

    @staticmethod
    def trigger_retrain(url, api_key, dry_run):
        return 0


@pytest.fixture(autouse=True)
def no_real_dvc(monkeypatch):
    monkeypatch.setattr(
        rp,
        "snapshot_dataset_dvc",
        lambda current, path=None: {"path": "data/feedback/production_stats.csv", "rows": len(current), "versioned": True},
    )


def test_dvc_snapshot_message_uses_percent():
    text = rp.dvc_snapshot_message(0.25)
    assert "25%" in text
    assert "DVC" in text


def test_snapshot_dataset_dvc_writes_csv_and_calls_dvc(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(rp, "ROOT", tmp_path)
    monkeypatch.setattr(
        rp.subprocess,
        "run",
        lambda cmd, **kwargs: calls.append((cmd, kwargs)) or SimpleNamespace(returncode=0, stdout="ok", stderr=""),
    )
    df = pd.DataFrame({"n_chars": [10, 20]})
    snapshot = ORIGINAL_SNAPSHOT(df, tmp_path / "production_stats.csv")
    assert snapshot["versioned"] is True
    assert snapshot["rows"] == 2
    assert len(pd.read_csv(tmp_path / "production_stats.csv")) == 2
    assert calls[0][0][-4:-1] == ["-m", "dvc", "add"]


def test_run_insufficient_data(monkeypatch):
    fake = SimpleNamespace(
        fetch_csv=lambda *a, **k: "ok",
        load_export=lambda text: pd.DataFrame({"n_chars": [1]}),
        check_drift=lambda *a, **k: None,
        infra_summary=lambda *a, **k: None,
        trigger_retrain=lambda *a, **k: 0,
    )
    monkeypatch.setattr(rp, "_drift_mod", lambda: fake)
    result = rp.run("http://example", False, False, 0.2, 30)
    assert result["action"] == "insufficient_data"


def test_run_drift_alert_without_retrain(monkeypatch, tmp_path):
    fake = FakeDrift()
    monkeypatch.setattr(rp, "_drift_mod", lambda: fake)
    monkeypatch.setattr(rp, "REFERENCE", tmp_path / "ref.csv")
    pd.DataFrame({"n_chars": [1, 1]}).to_csv(tmp_path / "ref.csv", index=False)
    fake.trigger_retrain = lambda *a, **k: 1 / 0
    result = rp.run("http://example", False, False, 0.2, 2)
    assert result["action"] == "drift_alert"


def test_run_triggers_retrain(monkeypatch, tmp_path):
    monkeypatch.setattr(rp, "_drift_mod", lambda: FakeDrift())
    monkeypatch.setattr(rp, "REFERENCE", tmp_path / "ref.csv")
    pd.DataFrame({"n_chars": [1, 1]}).to_csv(tmp_path / "ref.csv", index=False)
    result = rp.run("http://example", True, False, 0.2, 2)
    assert result["action"] == "retrained"
    assert result["promoted"] is True
    assert result["dvc_snapshot"]["versioned"] is True
    assert result["metrics"]["f1_before"] == 0.94
    assert result["metrics"]["f1_after"] == 0.95


def test_run_no_feedback_does_not_claim_promotion(monkeypatch, tmp_path):
    fake = SimpleNamespace(**vars(FakeDrift))
    fake.LAST_METRICS = {"reason": "no_feedback", "promoted": False}
    monkeypatch.setattr(rp, "_drift_mod", lambda: fake)
    monkeypatch.setattr(rp, "REFERENCE", tmp_path / "ref.csv")
    pd.DataFrame({"n_chars": [1, 1]}).to_csv(tmp_path / "ref.csv", index=False)
    result = rp.run("http://example", True, False, 0.2, 2)
    assert result["action"] == "retrain_skipped"
    assert result["promoted"] is False


def test_json_cli(monkeypatch, capsys):
    monkeypatch.setattr(
        rp,
        "run",
        lambda *a, **k: {"message": "ok", "action": "ok", "promoted": False},
    )
    assert rp.main(["--url", "http://x", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["action"] == "ok"
