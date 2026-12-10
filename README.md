# HealthTrack AI - Patient Symptom Checker

A small Flask web app: enter your symptoms, get possible conditions with confidence scores, and optionally save the results.
**It is trained on synthetic data and is not medical advice.**

## Setup & run
```bash
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python -m ml.generate_data       # creates data/symptoms.csv (mock dataset)
python -m ml.train               # trains the model, prints metrics, writes model.joblib
python run.py                    # open http://127.0.0.1:5000
```
Other commands: `python -m pytest` (tests) and `python -m ml.evaluate` (overfitting check, confusion matrix).
Optional: set the `SECRET_KEY` environment variable; otherwise a random key is generated at startup.

Note: `model.joblib` and the SQLite database are not committed, so run `python -m ml.train` once after cloning.

## How to use
1. Type symptoms separated by commas (e.g. `fever, cough, fatigue`) and press **Check**.
2. See ranked conditions with confidence bars. Unrecognised symptoms are ignored and listed.
3. Press **Save these results**, then see them under **Saved results**.

## Project structure
| Path | Purpose |
|---|---|
| `ml/generate_data.py` | Builds the mock dataset (12 conditions, noisy rows so classes overlap) |
| `ml/train.py` | Multi-hot encoding, stratified 80/20 split, MultinomialNB, metrics, joblib export |
| `ml/evaluate.py` | Train vs test accuracy, 5-fold CV, confusion matrix plot |
| `app/validation.py` | Parses and validates user input |
| `app/model_service.py` | Loads the model, predicts, applies the confidence threshold |
| `app/storage.py` | SQLite persistence (parameterised queries) |
| `app/security.py` | CSRF token creation and verification |
| `app/routes.py` | Thin HTTP layer; `app/__init__.py` is the app factory |
| `tests/` | 22 pytest tests (validation, model, routes, CSRF, evaluation) |
| `docs/` | Confusion matrix image used in this README |

## Model training & evaluation

**Model:** `MultinomialNB` (Naive Bayes) from scikit-learn, trained on 1,800 synthetic rows (12 conditions x 150 rows).
Each symptom is a 0/1 feature (multi-hot encoding). The data is split 80/20 (stratified), so the test set has
360 rows, 30 per condition. The confidence score shown in the app is the model's `predict_proba` output.

### Overall results

| Check | Result |
|---|---|
| Train accuracy | 0.966 |
| Test accuracy | 0.939 |
| Gap (overfitting check) | 0.027 -> no sign of overfitting |
| 5-fold cross-validation | mean 0.953, std 0.005 (stable) |
| Macro-average F1 (test) | 0.94 |

### Per-condition results (test set)

| Condition | Precision | Recall | F1 |
|---|---|---|---|
| Allergic Rhinitis | 0.97 | 1.00 | 0.98 |
| Anemia | 1.00 | 0.90 | 0.95 |
| Asthma | 1.00 | 1.00 | 1.00 |
| COVID-19 | 0.94 | 0.97 | 0.95 |
| Common Cold | 0.97 | 0.97 | 0.97 |
| Dengue | 1.00 | 1.00 | 1.00 |
| Food Poisoning | 0.70 | 0.77 | 0.73 |
| Gastroenteritis | 0.77 | 0.67 | 0.71 |
| Influenza | 1.00 | 1.00 | 1.00 |
| Migraine | 0.94 | 1.00 | 0.97 |
| Strep Throat | 1.00 | 1.00 | 1.00 |
| Urinary Tract Infection | 1.00 | 1.00 | 1.00 |

### Confusion matrix

![Confusion matrix](docs/confusion_matrix.png)

Rows are the true condition and columns are the predicted condition. The dark diagonal shows correct predictions;
anything off the diagonal is a mistake. The main confusion is **Gastroenteritis <-> Food Poisoning**
(10 and 6 mistakes), because the two share symptoms (vomiting, diarrhea, stomach pain) by design.
The only other mistakes are a few single cases, such as Anemia predicted as COVID-19.

Regenerate the numbers and the image with `python -m ml.evaluate`.

These numbers come from synthetic data that I generated, so they say little about real-world performance.

## Key decisions
- **Flask + Jinja**: no separate frontend build; the brief says advanced UI is not needed.
- **Naive Bayes**: fast, works on small data, gives `predict_proba` for confidence, easy to explain.
- **Confidence threshold (0.25)**: if the top probability is lower, or no symptom is recognised, the app says
  "no confident prediction" instead of giving a misleading answer.
- **Save re-runs the prediction on the server** instead of trusting results sent by the browser (prevents tampering).
- **Graceful errors**: invalid input -> 400, missing model -> 503, unrecognised/too-general input -> friendly message.
- **Security**: server-side validation, Jinja autoescaping, parameterised SQL, CSRF tokens on all POSTs,
  secret key from environment (never committed). Out of scope: authentication, rate limiting, deployment hardening.

## Limitations / next steps
Synthetic data; no synonyms (e.g. "tummy ache"); no age/severity features; probabilities from Naive Bayes are not
calibrated. Next: try Logistic Regression, calibrate probabilities, add symptom synonyms.

## AI usage

**Tool used:** Claude (Anthropic), through the chat interface. No other AI tools were used.

**Which parts of the work Claude helped with**

| Area | How Claude helped |
|---|---|
| Planning | Broke the brief into steps and time estimates; suggested the stack (Flask, scikit-learn, SQLite, pytest) |
| Dataset | Wrote the mock dataset generator (`ml/generate_data.py`): the condition-to-symptom mapping and the random noise that makes classes overlap |
| ML code | Wrote the first version of `ml/train.py` (multi-hot encoding, Naive Bayes) and `ml/evaluate.py` (train vs test accuracy, cross-validation, confusion matrix) |
| Application code | Wrote the first version of the Flask app: validation, model service with confidence threshold, SQLite storage, routes, templates, CSRF protection |
| Tests | Wrote the first version of the pytest suite (22 tests) |
| Documentation | Drafted this README |
| Debugging | Helped fix setup problems: nested project folder, virtual environment, `pip install scikit-learn` (not `sklearn`), running modules with `python -m`, and a "model not found" error caused by a missing `model.joblib` |
| Learning | Explained concepts such as overfitting, cross-validation, confusion matrices and CSRF, so I could understand and explain them |

**What I verified or changed myself**
- Ran the whole pipeline on my own machine: dataset generation, training, evaluation, the web app and the tests.
- Checked the model results myself (train 0.966 vs test 0.939, 5-fold CV 0.953) and looked at the confusion matrix to understand where it makes mistakes.
- Tested the app by hand: empty input, valid symptoms, unknown symptoms, too-general input, saving and viewing saved results.
- Decided on the scope (no login, no deployment) and chose to keep CSRF protection after understanding how it works.
- Read through the code, mainly `model_service.py` and `validation.py`, so I can explain how they work and why they are built this way.