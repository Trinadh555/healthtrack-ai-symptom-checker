"""SQLite persistence for saved results (standard library only)."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone


def _connect(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path):
    with closing(_connect(db_path)) as conn, conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS results (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   created_at TEXT NOT NULL,
                   symptoms TEXT NOT NULL,
                   predictions TEXT NOT NULL)""")


def save_result(db_path, symptoms, predictions):
    with closing(_connect(db_path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO results (created_at, symptoms, predictions) VALUES (?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"),
             json.dumps(symptoms), json.dumps(predictions)))  # parameterised: no SQL injection
        return cur.lastrowid


def list_results(db_path):
    with closing(_connect(db_path)) as conn:
        rows = conn.execute("SELECT * FROM results ORDER BY id DESC").fetchall()
    return [{"id": r["id"], "created_at": r["created_at"],
             "symptoms": json.loads(r["symptoms"]),
             "predictions": json.loads(r["predictions"])} for r in rows]
