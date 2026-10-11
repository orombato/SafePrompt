import re

REGEX_RULES = {
    "EMAIL": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),

    # PHONE : international (+indicatif), national malgache (03x), national français.
    # Compromis assumé : une suite de chiffres qui ressemble à un de ces formats
    # (ex. une référence commençant par 034 ou 06) sera masquée à tort.
    "PHONE": re.compile(
        r"(?<!\d)(?:\+\d{1,3}[\s.-]?)(?:\d[\s.-]?){6,13}\d(?!\d)"
        r"|(?<![\d+])03[23478][\s.-]?\d{2}[\s.-]?\d{3}[\s.-]?\d{2}(?!\d)"
        r"|(?<![\d+])0[1-9](?:[\s.-]\d{2}){4}(?!\d)"
        r"|(?<![\d+])0[67]\d{8}(?!\d)"
    ),

    "CREDIT_CARD": re.compile(
        r"(?<!\d)(?:\d{4}[\s-]?){3}\d{4}(?!\d)"
    ),

    "IBAN": re.compile(
        r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"
    ),

    "API_KEY": re.compile(
        r"(?i)\b(?:"
        r"sk_(?:test|live)_[A-Za-z0-9_-]+"
        r"|ghp_[A-Za-z0-9]+"
        r"|(?:api[_-]?key|access[_-]?token|token)"
        r"\s*[:=]\s*[A-Za-z0-9._-]+"
        r"|Bearer\s+[A-Za-z0-9._-]+"
        r")\b"
    ),
}
