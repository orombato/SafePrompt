import re


REGEX_RULES = {
    "EMAIL": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),

    "PHONE": re.compile(
        r"(?<!\d)"
        r"(?:\+\d{1,3}[\s.-]?)"
        r"(?:\d[\s.-]?){6,13}\d"
        r"(?!\d)"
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
