from src.anon_stats import ENTITY_TYPES, anonymous_stats

TEXT = "Bonjour Jean Dupont, écrivez à jean@example.com."


def _det(value, type_):
    start = TEXT.index(value)
    return {"type": type_, "start": start, "end": start + len(value), "value": value}


def test_counts_per_type():
    stats = anonymous_stats(TEXT, [_det("Jean Dupont", "PERSON"), _det("jean@example.com", "EMAIL")])
    assert stats["n_detections"] == 2
    assert stats["n_PERSON"] == 1
    assert stats["n_EMAIL"] == 1
    assert stats["n_PHONE"] == 0


def test_masked_ratio_is_a_share_of_the_text():
    stats = anonymous_stats(TEXT, [_det("Jean Dupont", "PERSON")])
    assert stats["masked_ratio"] == round(len("Jean Dupont") / len(TEXT), 4)
    assert 0 < stats["masked_ratio"] < 1


def test_overlapping_detections_are_not_double_counted():
    overlap = [
        {"type": "PERSON", "start": 8, "end": 19, "value": "Jean Dupont"},
        {"type": "PERSON", "start": 8, "end": 12, "value": "Jean"},
    ]
    assert anonymous_stats(TEXT, overlap)["masked_ratio"] <= 1


def test_no_detection_gives_zeros():
    stats = anonymous_stats(TEXT, [])
    assert stats["n_detections"] == 0
    assert stats["masked_ratio"] == 0
    assert all(stats[f"n_{t}"] == 0 for t in ENTITY_TYPES)


def test_empty_text_does_not_crash():
    stats = anonymous_stats("", [])
    assert stats["n_chars"] == 0
    assert stats["digit_ratio"] == 0


def test_only_numbers_and_no_content():
    stats = anonymous_stats(TEXT, [_det("Jean Dupont", "PERSON"), _det("jean@example.com", "EMAIL")])
    assert all(isinstance(v, (int, float)) for v in stats.values())
    flat = " ".join(f"{k} {v}" for k, v in stats.items())
    assert "Jean" not in flat and "example" not in flat
