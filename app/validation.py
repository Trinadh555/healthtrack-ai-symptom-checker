"""Input parsing and validation for the symptom form."""
import re

MAX_SYMPTOMS = 20
MAX_LENGTH = 50


class ValidationError(ValueError):
    """Raised when user input is not acceptable."""


def parse_symptoms(raw):
    """Turn 'Fever, Sore  Throat' into ['fever', 'sore throat'].

    Raises ValidationError if nothing usable was supplied.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValidationError("Please enter at least one symptom.")

    symptoms = []
    for part in re.split(r"[,\n;]", raw):
        item = re.sub(r"\s+", " ", part).strip().lower()
        if not item:
            continue
        if len(item) > MAX_LENGTH:
            raise ValidationError(f"Each symptom must be under {MAX_LENGTH} characters.")
        if item not in symptoms:
            symptoms.append(item)

    if not symptoms:
        raise ValidationError("Please enter at least one symptom.")
    if len(symptoms) > MAX_SYMPTOMS:
        raise ValidationError(f"Please enter at most {MAX_SYMPTOMS} symptoms.")
    return symptoms
