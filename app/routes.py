"""Thin HTTP layer: parse input, call services, render templates."""
from flask import Blueprint, current_app, redirect, render_template, request, url_for

from . import storage
from .model_service import ModelUnavailableError, NoPredictionError
from .validation import ValidationError, parse_symptoms

bp = Blueprint("main", __name__)


def _service():
    return current_app.extensions["model_service"]


def _form(error=None, raw="", status=200):
    return render_template("index.html", error=error, raw=raw,
                           known=_service().vocabulary), status


@bp.get("/")
def index():
    return _form()


@bp.post("/predict")
def predict():
    raw = request.form.get("symptoms", "")
    try:
        symptoms = parse_symptoms(raw)
        result = _service().predict(symptoms)
    except ValidationError as exc:
        return _form(str(exc), raw, 400)
    except ModelUnavailableError as exc:
        return _form(str(exc), raw, 503)
    except NoPredictionError as exc:
        return render_template("results.html", result=None, message=str(exc),
                               symptoms=symptoms)
    return render_template("results.html", result=result, message=None,
                           symptoms=result["recognized"])


@bp.post("/save")
def save():
    # Re-run the prediction server-side instead of trusting client-sent results.
    try:
        symptoms = parse_symptoms(request.form.get("symptoms", ""))
        result = _service().predict(symptoms)
    except (ValidationError, NoPredictionError) as exc:
        return _form(str(exc), request.form.get("symptoms", ""), 400)
    except ModelUnavailableError as exc:
        return _form(str(exc), "", 503)
    storage.save_result(current_app.config["DB_PATH"],
                        result["recognized"], result["predictions"])
    return redirect(url_for("main.saved", saved=1))


@bp.get("/saved")
def saved():
    results = storage.list_results(current_app.config["DB_PATH"])
    return render_template("saved.html", results=results,
                           just_saved=request.args.get("saved") == "1")
