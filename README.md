# The Verifier — Fake News Detector

A full-stack machine learning application that classifies news text as **Real** or **Fake**
using an ensemble of four classical ML models, served through a REST API with a
connected web frontend.

> Rebuilt from an earlier Colab-notebook prototype into a runnable, testable, portfolio-ready
> project: a real Flask API, a frontend that talks to it (not a random-number simulation),
> shared preprocessing code, saved/reloadable models, and automated tests.

---

## Live demo (screenshot)

The frontend submits text to the API and renders a per-model breakdown with confidence bars:

```
"You won't believe what this celebrity did, doctors hate this one trick"
                                                    →  [ FAKE ]  stamp
  Logistic Regression   Fake   89.5%  ████████░░
  Decision Tree          Fake  100%   ██████████
  Gradient Boosting      Fake   83.8% ████████░░
  Random Forest          Fake   91.0% █████████░
```

## Architecture

```
┌─────────────────┐        POST /api/predict         ┌──────────────────────┐
│  Frontend (HTML) │  ───────────────────────────────▶ │   Flask REST API     │
│  frontend/       │  ◀───────────────────────────────  │   backend/app.py     │
│  index.html      │        JSON verdict + scores       │                       │
└─────────────────┘                                    │  loads on startup:    │
                                                         │  vectorizer.pkl       │
                                                         │  logistic_regression  │
                                                         │  decision_tree        │
                                                         │  gradient_boosting    │
                                                         │  random_forest        │
                                                         └──────────┬────────────┘
                                                                    │
                                                          trained offline by
                                                                    │
                                                         ┌──────────▼────────────┐
                                                         │ backend/train_model.py │
                                                         │  TF-IDF vectorizer +   │
                                                         │  4 scikit-learn models │
                                                         └────────────────────────┘
```

## Tech stack

| Layer          | Choice                                                   |
|----------------|-----------------------------------------------------------|
| ML             | scikit-learn (Logistic Regression, Decision Tree, Gradient Boosting, Random Forest), TF-IDF |
| Backend        | Flask + flask-cors, REST JSON API                        |
| Frontend       | Vanilla HTML/CSS/JS (no build step, fetches the API directly) |
| Testing        | pytest, using Flask's built-in test client               |
| Persistence    | joblib (model + vectorizer serialization)                 |

## Project structure

```
fake-news-detector/
├── backend/
│   ├── app.py              # Flask API (health + predict endpoints)
│   ├── train_model.py      # Training script (real dataset or --demo)
│   ├── preprocessing.py    # Shared text-cleaning logic (used by both)
│   └── models/             # Saved .pkl artifacts (generated, not committed)
├── frontend/
│   └── index.html          # UI, calls the API via fetch()
├── data/
│   └── README.md           # Where to get the dataset
├── tests/
│   └── test_api.py         # pytest suite for the API
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <your-repo-url>
cd fake-news-detector
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 1. Train the models

**Option A — real dataset (recommended):** follow `data/README.md` to download
`Fake.csv` / `True.csv` from Kaggle, then:

```bash
cd backend
python train_model.py
```

**Option B — quick demo (no download needed):**

```bash
cd backend
python train_model.py --demo
```

This writes `vectorizer.pkl`, four model `.pkl` files, and `metrics.json` into
`backend/models/`.

### 2. Start the API

```bash
cd backend
python app.py
```

The API runs on `http://localhost:5000`.

### 3. Open the frontend

Open `frontend/index.html` directly in a browser (double-click it, or serve it with
any static server). The API address field defaults to `http://localhost:5000/api` —
change it if your backend runs elsewhere.

### 4. Run tests

```bash
pytest tests/
```

## API reference

### `GET /api/health`
```json
{ "status": "ok", "models_loaded": true, "models": ["Logistic Regression", "..."] }
```

### `POST /api/predict`
Request:
```json
{ "text": "Officials announced a new policy on public health today." }
```
Response:
```json
{
  "input_text": "...",
  "final_verdict": "Real",
  "vote_summary": { "real_votes": 4, "fake_votes": 0, "total_models": 4 },
  "model_predictions": {
    "Logistic Regression": { "prediction": "Real", "confidence": 84.6 },
    "Decision Tree": { "prediction": "Real", "confidence": 100.0 },
    "Gradient Boosting": { "prediction": "Real", "confidence": 100.0 },
    "Random Forest": { "prediction": "Real", "confidence": 96.0 }
  }
}
```
`400` is returned for missing/short input; `503` if models haven't been trained yet.

## How it works

1. **Preprocessing** (`preprocessing.py`): lowercases text and strips URLs, HTML,
   punctuation, and digit-containing tokens — identical logic used at both training
   and inference time so the model sees the same kind of input in both places.
2. **Vectorization**: TF-IDF turns cleaned text into weighted term-frequency vectors.
3. **Classification**: four independently trained models each vote Real/Fake;
   the API returns each model's prediction and confidence plus a majority-vote verdict.
4. **Serving**: models are trained offline and loaded once at API startup (not
   retrained per request), so predictions are fast.

## Known limitations & next steps

- This flags **linguistic style** associated with fabricated news (sensational
  phrasing, clickbait structure) — it does not verify factual claims against
  real-world sources. It is a writing-pattern classifier, not a fact-checker.
- The public dataset skews toward US political news from 2016–2017; performance
  on other domains/time periods/languages is unverified.
- Possible extensions: swap TF-IDF + classical ML for a fine-tuned transformer
  (e.g. DistilBERT) for stronger generalization; add confidence calibration;
  add a `/api/batch-predict` endpoint for CSV uploads; containerize with Docker;
  deploy the API to Render/Railway and the frontend to GitHub Pages.

## Credits

Dataset: Ahmed, H., Traore, I., & Saad, S. (2017), *Fake and Real News Dataset*,
via Kaggle. Original project concept by Harshita & Priyanshu Chaturvedi;
this version restructures it into a deployable app.
