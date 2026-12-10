import pytest

from app.validation import ValidationError, parse_symptoms


def test_normalises_case_spacing_and_duplicates():
    assert parse_symptoms(" Fever,  Sore   Throat, fever ") == ["fever", "sore throat"]


@pytest.mark.parametrize("raw", ["", "   ", ",,, ", None])
def test_empty_input_rejected(raw):
    with pytest.raises(ValidationError):
        parse_symptoms(raw)


def test_too_long_item_rejected():
    with pytest.raises(ValidationError):
        parse_symptoms("x" * 200)


def test_too_many_symptoms_rejected():
    with pytest.raises(ValidationError):
        parse_symptoms(",".join(f"s{i}" for i in range(50)))
