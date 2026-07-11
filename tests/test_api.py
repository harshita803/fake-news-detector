"""
test_api.py
------------
Basic tests for the Flask API. Run with:

    pytest tests/

These tests assume models have already been trained (run
`python backend/train_model.py --demo` first if you haven't trained yet).
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app import app as flask_app  # noqa: E402


@pytest.fixture
def client():
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as client:
        yield client


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "status" in data
    assert data["status"] == "ok"


def test_predict_requires_text(client):
    resp = client.post("/api/predict", json={})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_rejects_short_text(client):
    resp = client.post("/api/predict", json={"text": "hi"})
    assert resp.status_code == 400


def test_predict_returns_verdict_when_models_loaded(client):
    resp = client.post(
        "/api/predict",
        json={"text": "Officials announced a new policy on public health today."},
    )
    data = resp.get_json()
    if resp.status_code == 503:
        pytest.skip("Models not trained yet — run train_model.py --demo first.")
    assert resp.status_code == 200
    assert data["final_verdict"] in ("Real", "Fake")
    assert "model_predictions" in data
    assert len(data["model_predictions"]) > 0
