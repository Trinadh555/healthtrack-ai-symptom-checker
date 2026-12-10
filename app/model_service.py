"""Loads the trained model and turns symptoms into ranked predictions."""
from pathlib import Path

import joblib
import numpy as np

CONFIDENCE_THRESHOLD = 0.25   # top prediction must reach this, else "no confident match"
MIN_DISPLAY = 0.05            # hide conditions below 5%
TOP_N = 5


class ModelUnavailableError(RuntimeError):
    """Model file missing or unreadable."""


class NoPredictionError(RuntimeError):
    """Input was valid but no reliable prediction can be made."""


class ModelService:
    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self._model = None
        self._vocabulary = []
        self._load()

    def _load(self):
        try:
            bundle = joblib.load(self.model_path)
            self._model = bundle["model"]
            self._vocabulary = bundle["vocabulary"]
        except Exception:  # missing file, corrupt file, wrong format
            self._model = None
            self._vocabulary = []

    @property
    def vocabulary(self):
        return list(self._vocabulary)

    def predict(self, symptoms):
        """Return {'predictions': [...], 'recognized': [...], 'unrecognized': [...]}."""
        if self._model is None:
            raise ModelUnavailableError("Model not found. Run `python -m ml.train` first.")

        known = set(self._vocabulary)
        recognized = [s for s in symptoms if s in known]
        unrecognized = [s for s in symptoms if s not in known]
        if not recognized:
            raise NoPredictionError(
                "None of the symptoms you entered are recognised by the model.")

        vector = np.zeros((1, len(self._vocabulary)), dtype=np.int8)
        for s in recognized:
            vector[0, self._vocabulary.index(s)] = 1

        probabilities = self._model.predict_proba(vector)[0]
        order = np.argsort(probabilities)[::-1][:TOP_N]

        if probabilities[order[0]] < CONFIDENCE_THRESHOLD:
            raise NoPredictionError(
                "The symptoms are too general to suggest a condition with confidence. "
                "Try adding more specific symptoms.")

        predictions = [
            {"condition": str(self._model.classes_[i]),
             "confidence": round(float(probabilities[i]) * 100, 1)}
            for i in order if probabilities[i] >= MIN_DISPLAY
        ]
        return {"predictions": predictions, "recognized": recognized,
                "unrecognized": unrecognized}
