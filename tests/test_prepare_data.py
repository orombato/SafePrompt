from pathlib import Path

import pandas as pd

from src.training import prepare_data


def test_prepare_writes_val_split(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = Path("data/raw")
    raw.mkdir(parents=True)
    ext = Path("data/external")
    ext.mkdir()
    Path("data/feedback").mkdir()
    labels = ["PERSON"] * 8 + ["EMAIL"] * 8
    texts = [f"texte {i} Alice" if lab == "PERSON" else f"mail {i} a@b.c" for i, lab in enumerate(labels)]
    pd.DataFrame({"text": texts, "label": labels}).to_csv(raw / "sensitive_data.csv", index=False)
    pd.DataFrame({"text": ["WikiNER Alice"], "label": ["PERSON"]}).to_csv(
        ext / "wikiner_fr_augmentation.csv", index=False
    )
    Path("data/feedback/feedback_examples.csv").write_text("text,label\n", encoding="utf-8")

    prepare_data.main()
    assert Path("data/processed/train.csv").exists()
    assert Path("data/processed/val.csv").exists()
    assert Path("data/processed/test.csv").exists()
    val = pd.read_csv("data/processed/val.csv")
    test = pd.read_csv("data/processed/test.csv")
    assert len(val) > 0 and len(test) > 0
    train = pd.read_csv("data/processed/train.csv")
    assert "WikiNER Alice" in set(train["text"])
    assert "WikiNER Alice" not in set(val["text"])
    assert "WikiNER Alice" not in set(test["text"])
