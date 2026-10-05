import pytest

from src.masking import mask_text, unmask_text


def _det(text, value, type_):
    start = text.index(value)
    return {"type": type_, "start": start, "end": start + len(value), "value": value}


# ---------- Tests rapides : logique du masking seule (détections injectées) ----------

def test_same_value_same_token():
    text = "Jean Dupont puis Jean Dupont"
    dets = [
        {"type": "PERSON", "start": 0, "end": 11, "value": "Jean Dupont"},
        {"type": "PERSON", "start": 17, "end": 28, "value": "Jean Dupont"},
    ]
    masked, mapping = mask_text(text, dets)
    assert masked == "[PERSON_1] puis [PERSON_1]"
    assert mapping == {"[PERSON_1]": "Jean Dupont"}


def test_different_values_different_tokens():
    text = "Jean Dupont et Marie Rakoto"
    dets = [_det(text, "Jean Dupont", "PERSON"), _det(text, "Marie Rakoto", "PERSON")]
    masked, mapping = mask_text(text, dets)
    assert masked == "[PERSON_1] et [PERSON_2]"
    assert len(mapping) == 2


def test_overlap_keeps_first():
    text = "Jean Dupont"
    dets = [
        {"type": "PERSON", "start": 0, "end": 11, "value": "Jean Dupont"},
        {"type": "PERSON", "start": 0, "end": 4, "value": "Jean"},
    ]
    masked, mapping = mask_text(text, dets)
    assert masked == "[PERSON_1]"
    assert mapping == {"[PERSON_1]": "Jean Dupont"}


def test_unknown_token_left_untouched():
    assert unmask_text("Bonjour [PERSON_9]", {"[PERSON_1]": "Jean"}) == "Bonjour [PERSON_9]"


def test_unmask_llm_response():
    mapping = {"[PERSON_1]": "Jean Dupont", "[EMAIL_1]": "jean.dupont@example.com"}
    response = "Bonjour [PERSON_1], votre dossier est associé à [EMAIL_1]."
    assert unmask_text(response, mapping) == (
        "Bonjour Jean Dupont, votre dossier est associé à jean.dupont@example.com."
    )


def test_empty_detections():
    masked, mapping = mask_text("Rien à masquer.", [])
    assert masked == "Rien à masquer."
    assert mapping == {}


# ---------- Tests d'intégration : vrai détecteur (regex + NER) ----------

ROUND_TRIP_CASES = [
    ("email", "Écrivez à jean.dupont@example.com dès que possible.", ["jean.dupont@example.com"]),
    ("phone", "Appelez le +261 34 12 345 67 demain.", ["+261 34 12 345 67"]),
    ("card", "Sa carte est 4111 1111 1111 1111.", ["4111 1111 1111 1111"]),
    ("iban", "Son IBAN est FR7630006000011234567890189.", ["FR7630006000011234567890189"]),
    ("api_key", "Son API key est sk_test_abcdefghijklmnopqrstuvwxyz.", ["sk_test_abcdefghijklmnopqrstuvwxyz"]),
    ("person", "Contactez Jean Dupont demain.", ["Jean Dupont"]),
    ("multi_occurrence", "Contactez Marie Rakoto. Merci Marie Rakoto.", ["Marie Rakoto"]),
    ("accents", "Contactez Hélène Müller à helene@example.com.", ["helene@example.com"]),
    ("compound_name", "Contactez Jean-Baptiste Dupont demain.", ["Jean-Baptiste Dupont"]),
    ("no_sensitive", "La commande est prête.", []),
]


@pytest.mark.parametrize("name,text,must_be_hidden", ROUND_TRIP_CASES, ids=[c[0] for c in ROUND_TRIP_CASES])
def test_round_trip_and_no_leak(name, text, must_be_hidden):
    masked, mapping = mask_text(text)
    for secret in must_be_hidden:
        assert secret not in masked, f"fuite en clair : {secret}"
    assert unmask_text(masked, mapping) == text


def test_full_text_round_trip():
    text = (
        "Contactez Jean Dupont ou Marie Rakoto. Jean utilise jean.dupont@example.com "
        "et le +261 34 12 345 67. Sa carte est 4111 1111 1111 1111. "
        "Son IBAN est FR7630006000011234567890189. "
        "Son API key est sk_test_abcdefghijklmnopqrstuvwxyz. Merci Jean Dupont."
    )
    masked, mapping = mask_text(text)
    for secret in mapping.values():
        assert secret not in masked
    assert masked.count("[PERSON_1]") == 2
    assert unmask_text(masked, mapping) == text


# ---------- Chevauchements partiels : aucune fuite en clair ----------

def test_partial_overlap_is_merged_without_leak():
    text = "Contact: Jean Dupontel ici"
    dets = [
        {"type": "PERSON", "start": 9, "end": 20, "value": "Jean Dupont"},
        {"type": "PERSON", "start": 14, "end": 22, "value": "Dupontel"},
    ]
    masked, mapping = mask_text(text, dets)
    assert masked == "Contact: [PERSON_1] ici"
    assert mapping == {"[PERSON_1]": "Jean Dupontel"}
    assert unmask_text(masked, mapping) == text


def test_adjacent_detections_are_not_merged():
    text = "ab cd"
    dets = [
        {"type": "PERSON", "start": 0, "end": 2, "value": "ab"},
        {"type": "PERSON", "start": 3, "end": 5, "value": "cd"},
    ]
    masked, _ = mask_text(text, dets)
    assert masked == "[PERSON_1] [PERSON_2]"
