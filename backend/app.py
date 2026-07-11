"""
app.py
------
Flask REST API for the Fake News Detector.

Endpoints
---------
GET  /api/health   -> { "status": "ok", "models_loaded": bool }
POST /api/predict  -> body: { "text": "some news article or headline" }
                      returns per-model predictions + a majority-vote verdict

Run with:  python app.py
Default port: 5000
"""

import os

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

from preprocessing import clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Gradient Boosting": "gradient_boosting.pkl",
    "Random Forest": "random_forest.pkl",
}

app = Flask(__name__)
CORS(app)  # allow the frontend (served from a different origin/file) to call this API

vectorizer = None
models = {}
models_loaded = False


def load_models():
    """Load the vectorizer + all classifiers into memory once at startup."""
    global vectorizer, models, models_loaded

    vectorizer_path = os.path.join(MODELS_DIR, "vectorizer.pkl")
    if not os.path.exists(vectorizer_path):
        print(
            f"[warning] No trained models found in {MODELS_DIR}.\n"
            "Run `python train_model.py --demo` (quick test) or "
            "`python train_model.py` (real dataset) before starting the API."
        )
        models_loaded = False
        return

    vectorizer = joblib.load(vectorizer_path)
    for label, filename in MODEL_FILES.items():
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            models[label] = joblib.load(path)
    models_loaded = len(models) > 0
    print(f"Loaded {len(models)} model(s): {list(models.keys())}")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models_loaded": models_loaded, "models": list(models.keys())})


@app.route("/api/predict", methods=["POST"])
def predict():
    if not models_loaded:
        return jsonify({
            "error": "Models are not trained yet. Run train_model.py (or train_model.py --demo) "
                     "on the server, then restart the API."
        }), 503

    data = request.get_json(silent=True) or {}
    text = data.get("text", "")

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Please provide non-empty 'text' in the request body."}), 400

    if len(text.strip()) < 10:
        return jsonify({"error": "Text is too short to classify reliably. Please provide a full sentence or article excerpt."}), 400

    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])

    results = {}
    votes = []
    for label, model in models.items():
        pred = int(model.predict(vector)[0])
        confidence = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(vector)[0]
            confidence = round(float(max(proba)) * 100, 1)
        results[label] = {
            "prediction": "Real" if pred == 1 else "Fake",
            "confidence": confidence,
        }
        votes.append(pred)

    real_votes = sum(votes)
    fake_votes = len(votes) - real_votes
    final_verdict = "Real" if real_votes >= fake_votes else "Fake"

    return jsonify({
        "input_text": text,
        "final_verdict": final_verdict,
        "vote_summary": {"real_votes": real_votes, "fake_votes": fake_votes, "total_models": len(votes)},
        "model_predictions": results,
    })


load_models()

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
