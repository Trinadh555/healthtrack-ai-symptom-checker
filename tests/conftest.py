import pytest

from app import create_app
from ml.generate_data import generate_rows, write_csv
from ml.train import train


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    csv_path, path = folder / "data.csv", folder / "model.joblib"
    write_csv(csv_path, generate_rows(per_condition=100, seed=1))
    train(csv_path, path)
    return str(path)


@pytest.fixture
def client(model_path, tmp_path):
    app = create_app({"TESTING": True, "MODEL_PATH": model_path,
                      "DB_PATH": str(tmp_path / "test.db")})
    return app.test_client()


@pytest.fixture
def client_no_model(tmp_path):
    app = create_app({"TESTING": True, "MODEL_PATH": str(tmp_path / "missing.joblib"),
                      "DB_PATH": str(tmp_path / "test.db")})
    return app.test_client()


@pytest.fixture
def post():
    """POST helper that first loads the form to obtain a valid CSRF token."""
    def _post(client, url, data):
        client.get("/")
        with client.session_transaction() as sess:
            token = sess["csrf_token"]
        return client.post(url, data={**data, "csrf_token": token})
    return _post
