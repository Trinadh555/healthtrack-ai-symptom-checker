"""Minimal CSRF protection (session token, no extra dependencies)."""
import hmac
import secrets

from flask import abort, request, session


def get_csrf_token():
    token = session.get("csrf_token")
    if not token:
        token = session["csrf_token"] = secrets.token_hex(16)
    return token


def verify_csrf():
    """Reject any POST that does not carry the token stored in the session."""
    if request.method != "POST":
        return
    sent = request.form.get("csrf_token", "")
    expected = session.get("csrf_token", "")
    if not expected or not hmac.compare_digest(sent, expected):
        abort(400, description="Invalid or missing CSRF token.")
