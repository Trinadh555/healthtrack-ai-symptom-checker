"""Application factory."""
import os
import secrets
from pathlib import Path

from flask import Flask

from . import storage
from .model_service import ModelService
from .routes import bp
from .security import get_csrf_token, verify_csrf

ROOT = Path(__file__).resolve().parent.parent


def create_app(config=None):
    app = Flask(__name__)
    app.config.update(MODEL_PATH=str(ROOT / "model.joblib"),
                      DB_PATH=str(ROOT / "healthtrack.db"))
    if config:
        app.config.update(config)

    # Secret comes from the environment; falls back to a random per-process key
    # (sessions reset on restart, which is fine for this app). Never hard-coded.
    app.secret_key = app.config.get("SECRET_KEY") or os.environ.get("SECRET_KEY") \
        or secrets.token_hex(32)

    storage.init_db(app.config["DB_PATH"])
    app.extensions["model_service"] = ModelService(app.config["MODEL_PATH"])
    app.before_request(verify_csrf)
    app.jinja_env.globals["csrf_token"] = get_csrf_token
    app.register_blueprint(bp)
    return app
