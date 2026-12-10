def test_index_loads(client):
    assert client.get("/").status_code == 200


def test_empty_submission_shows_error(client, post):
    resp = post(client, "/predict", {"symptoms": "  "})
    assert resp.status_code == 400
    assert b"at least one symptom" in resp.data


def test_valid_submission_shows_confidence(client, post):
    resp = post(client, "/predict", {"symptoms": "sneezing, itchy eyes, runny nose"})
    assert resp.status_code == 200
    assert b"%" in resp.data and b"Save these results" in resp.data


def test_unknown_symptoms_show_graceful_message(client, post):
    resp = post(client, "/predict", {"symptoms": "zzz"})
    assert resp.status_code == 200
    assert b"recognised by the model" in resp.data


def test_missing_model_returns_503(client_no_model, post):
    resp = post(client_no_model, "/predict", {"symptoms": "fever"})
    assert resp.status_code == 503


def test_save_and_list(client, post):
    resp = post(client, "/save", {"symptoms": "wheezing, chest tightness"})
    assert resp.status_code == 302
    page = client.get("/saved")
    assert b"wheezing" in page.data and b"Asthma" in page.data


def test_save_invalid_rejected(client, post):
    assert post(client, "/save", {"symptoms": ""}).status_code == 400


def test_html_is_escaped(client, post):
    resp = post(client, "/predict", {"symptoms": "<script>alert(1)</script>"})
    assert b"<script>alert(1)</script>" not in resp.data


def test_post_without_csrf_token_rejected(client):
    assert client.post("/predict", data={"symptoms": "fever"}).status_code == 400
    assert client.post("/save", data={"symptoms": "wheezing"}).status_code == 400
