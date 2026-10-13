import csv
import random

from src.feedback import FeedbackStore, shape_of
from src.training.feedback_examples import build_examples, fake_from_shape, main


def test_fake_value_has_the_requested_shape():
    rng = random.Random(1)
    for shape in ["+DDD DD DDD DD", "DD DD DD DD DD", "LLLL LLLLLL", "LLLL@LLLLLLL.LLL"]:
        assert shape_of(fake_from_shape(shape, rng)) == shape


def test_missed_person_gives_person_examples_with_capitalized_name():
    rows, skipped = build_examples(
        [{"error_type": "missed", "entity_type": "PERSON", "shape": "LLLL LLLLLL"}]
    )
    assert skipped == 0
    assert rows and all(row["label"] == "PERSON" for row in rows)
    assert all(any(word[:1].isupper() for word in row["text"].split()) for row in rows)


def test_phone_feedback_gives_non_person_examples():
    rows, _ = build_examples(
        [{"error_type": "missed", "entity_type": "PHONE", "shape": "DDD DD DDD DD"}]
    )
    assert rows and all(row["label"] == "NON_PERSON" for row in rows)
    assert all(any(c.isdigit() for c in row["text"]) for row in rows)


def test_false_positive_person_gives_non_person_examples():
    rows, _ = build_examples(
        [{"error_type": "false_positive", "entity_type": "PERSON", "shape": "LLLLLLLLL"}]
    )
    assert rows and all(row["label"] == "NON_PERSON" for row in rows)


def test_record_without_shape_is_skipped():
    rows, skipped = build_examples(
        [{"error_type": "missed", "entity_type": "EMAIL", "shape": None}]
    )
    assert rows == []
    assert skipped == 1


def test_only_three_fields_are_used_never_free_text():
    record = {
        "error_type": "missed",
        "entity_type": "PERSON",
        "shape": "LLLL LLLLLL",
        "text": "Jean Dupont",
        "value": "0612345678",
    }
    rows, _ = build_examples([record])
    joined = " ".join(row["text"] for row in rows)
    assert "Jean" not in joined and "Dupont" not in joined and "0612345678" not in joined


def test_generation_is_deterministic():
    records = [{"error_type": "missed", "entity_type": "PHONE", "shape": "DDD DD DDD DD"}]
    assert build_examples(records) == build_examples(records)


def test_main_writes_header_only_when_journal_is_empty(tmp_path):
    out = tmp_path / "out.csv"
    main(["--feedback", str(tmp_path / "absent.jsonl"), "--out", str(out)])
    assert out.read_text(encoding="utf-8").strip() == "text,label,source"


def test_main_roundtrip(tmp_path):
    store = FeedbackStore(tmp_path / "fb.jsonl")
    store.add("missed", "PHONE", "DDD DD DDD DD")
    store.add("missed", "PERSON", "LLLL LLLLLL")
    out = tmp_path / "out.csv"
    main(["--feedback", str(tmp_path / "fb.jsonl"), "--out", str(out)])
    with out.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert {row["label"] for row in rows} == {"PERSON", "NON_PERSON"}
    assert all(row["source"] == "feedback" for row in rows)
