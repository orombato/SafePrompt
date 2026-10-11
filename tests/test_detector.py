from src.detection.detector import detect_sensitive_data

TEXT = (
    "Contactez Jean Dupont ou Marie Rakoto. Jean utilise jean.dupont@example.com "
    "et le +261 34 12 345 67. Sa carte est 4111 1111 1111 1111. "
    "Son IBAN est FR7630006000011234567890189. "
    "Son API key est sk_test_abcdefghijklmnopqrstuvwxyz."
)


def test_all_entity_types_detected():
    dets = detect_sensitive_data(TEXT)
    values = {(d["type"], d["value"]) for d in dets}
    assert ("PERSON", "Jean Dupont") in values
    assert ("PERSON", "Marie Rakoto") in values
    assert ("EMAIL", "jean.dupont@example.com") in values
    assert ("PHONE", "+261 34 12 345 67") in values
    assert ("CREDIT_CARD", "4111 1111 1111 1111") in values
    assert ("IBAN", "FR7630006000011234567890189") in values
    assert ("API_KEY", "sk_test_abcdefghijklmnopqrstuvwxyz") in values


def test_isolated_first_name_is_alias():
    dets = detect_sensitive_data(TEXT)
    jean = [d for d in dets if d["type"] == "PERSON" and d["value"] == "Jean"]
    assert len(jean) == 1
    assert jean[0]["alias_of"] == "Jean Dupont"


def test_seven_canonical_entities():
    dets = detect_sensitive_data(TEXT)
    canonical = [d for d in dets if "alias_of" not in d]
    assert len(canonical) == 7


def test_no_sensitive_data():
    assert detect_sensitive_data("La commande est prête.") == []
