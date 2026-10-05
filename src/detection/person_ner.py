from pathlib import Path

from transformers import pipeline


MODEL_NAME = "Jean-Baptiste/camembert-ner"


class PersonNER:
    def __init__(self, model_name: str = MODEL_NAME):
        self.ner = pipeline(
            "token-classification",
            model=model_name,
            aggregation_strategy="simple",
        )

    def detect(self, text: str):
        results = self.ner(text)

        detections = []

        for result in results:
            entity_group = result.get("entity_group", "")

            if entity_group not in {"PER", "PERSON"}:
                continue

            start = int(result["start"])
            end = int(result["end"])

            value = text[start:end].strip()

            if not value:
                continue

            detections.append(
                {
                    "type": "PERSON",
                    "start": start,
                    "end": end,
                    "value": value,
                }
            )

        return detections


_person_ner = None


def detect_persons(text: str):
    global _person_ner

    if _person_ner is None:
        _person_ner = PersonNER()

    return _person_ner.detect(text)
