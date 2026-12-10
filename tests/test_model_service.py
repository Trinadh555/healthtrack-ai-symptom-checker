import pytest

from app.model_service import ModelService, ModelUnavailableError, NoPredictionError


@pytest.fixture
def service(model_path):
    return ModelService(model_path)


def test_distinctive_symptoms_give_expected_condition(service):
    result = service.predict(["wheezing", "chest tightness", "shortness of breath"])
    assert result["predictions"][0]["condition"] == "Asthma"
    assert all(0 <= p["confidence"] <= 100 for p in result["predictions"])


def test_unknown_symptoms_raise_no_prediction(service):
    with pytest.raises(NoPredictionError):
        service.predict(["xyz", "abc"])


def test_unknown_symptoms_are_reported_not_fatal(service):
    result = service.predict(["wheezing", "chest tightness", "xyz"])
    assert result["unrecognized"] == ["xyz"]


def test_too_general_input_gives_no_confident_prediction(service):
    with pytest.raises(NoPredictionError):
        service.predict(["fatigue"])


def test_missing_model_raises_unavailable(tmp_path):
    with pytest.raises(ModelUnavailableError):
        ModelService(tmp_path / "nope.joblib").predict(["fever"])
