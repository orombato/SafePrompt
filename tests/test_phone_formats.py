"""Formats de téléphone. N'utilise que des numéros FICTIFS et aucun fichier DVC."""
import pytest

from src.detection.regex_rules import REGEX_RULES
from src.masking import mask_text, unmask_text

PHONE = REGEX_RULES["PHONE"]

NATIONAL = [
    "034 12 345 67",
    "0341234567",
    "034.12.345.67",
    "032 11 222 33",
    "038 12 345 67",
    "06 12 34 56 78",
    "0612345678",
    "07 12 34 56 78",
    "01 23 45 67 89",
]
INTERNATIONAL = ["+261 34 12 345 67", "+261341234567", "+33 6 12 34 56 78", "+1 202 555 0143"]

NOT_PHONE = [
    "Commande n° 2026100112 livrée le 11/10/2026",
    "Référence 0123456789 à rappeler dans le courrier",
    "Montant : 1234567890 Ar, TVA 20%",
    "Code postal 75001 Paris, bâtiment 12",
    "Facture 2026-10-11-0042",
    "Version 3.14.4 de Python, build 20261011",
    "Réunion le 03 12 2026 à 14 h",
    "Appelez le 0912345678",  # 09 sans séparateurs : volontairement non couvert
]


@pytest.mark.parametrize("value", INTERNATIONAL + NATIONAL)
def test_phone_is_detected_exactly(value):
    text = f"Appelez le {value} demain."
    assert [m.group() for m in PHONE.finditer(text)] == [value]


@pytest.mark.parametrize("text", NOT_PHONE)
def test_innocent_text_is_not_flagged(text):
    assert not PHONE.search(text)


@pytest.mark.parametrize("value", NATIONAL)
def test_national_number_is_masked_and_restored(value):
    text = f"Appelez le {value} demain."
    detections = [
        {"type": "PHONE", "start": m.start(), "end": m.end(), "value": m.group()}
        for m in PHONE.finditer(text)
    ]
    masked, mapping = mask_text(text, detections)
    assert value not in masked
    assert masked == "Appelez le [PHONE_1] demain."
    assert unmask_text(masked, mapping) == text
