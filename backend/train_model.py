"""
train_model.py
----------------
Trains the fake-news classifiers and saves them to backend/models/.

USAGE
-----
1. Real dataset (recommended for an actual resume/portfolio result):
   Download "Fake and Real News Dataset" from Kaggle:
   https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
   Place Fake.csv and True.csv inside the `data/` folder, then run:

       python train_model.py

2. No dataset yet / just want to test the app works end to end:
   Run with the --demo flag. This generates a small synthetic dataset so
   every part of the pipeline (training -> saving -> API -> frontend) is
   provably working. Demo accuracy is NOT meaningful — retrain on the real
   dataset before using this for anything real or putting numbers on a resume.

       python train_model.py --demo

OUTPUT
------
backend/models/vectorizer.pkl
backend/models/logistic_regression.pkl
backend/models/decision_tree.pkl
backend/models/gradient_boosting.pkl
backend/models/random_forest.pkl
backend/models/metrics.json   <- accuracy/precision/recall per model, for the README/report
"""

import argparse
import json
import os
import sys

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from preprocessing import clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_real_dataset():
    fake_path = os.path.join(DATA_DIR, "Fake.csv")
    true_path = os.path.join(DATA_DIR, "True.csv")

    if not (os.path.exists(fake_path) and os.path.exists(true_path)):
        print(
            f"Could not find Fake.csv / True.csv in {DATA_DIR}\n"
            "Download the dataset from Kaggle (see the docstring at the top of "
            "this file) or run with --demo to try the pipeline with sample data."
        )
        sys.exit(1)

    df_fake = pd.read_csv(fake_path)
    df_true = pd.read_csv(true_path)
    df_fake["label"] = 0  # 0 = fake
    df_true["label"] = 1  # 1 = real

    df = pd.concat([df_fake, df_true], axis=0, ignore_index=True)
    df = df.drop(columns=[c for c in ["title", "subject", "date"] if c in df.columns])
    df = df.dropna(subset=["text"])
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def build_demo_dataset(n_per_class: int = 150):
    """Small synthetic dataset with clear lexical signal, just so the whole
    app (train -> save -> serve -> predict) can be demonstrated without the
    ~120MB Kaggle download. Not meant to produce a production-quality model.
    """
    import random

    random.seed(42)

    fake_templates = [
        "You won't believe what {celeb} did, doctors hate this one trick",
        "SHOCKING: Secret cure for {disease} that {org} doesn't want you to know",
        "BREAKING: {celeb} secretly {action}, insiders reveal shocking truth",
        "Miracle {product} melts fat overnight, click here to find out how",
        "Government hiding the truth about {topic}, anonymous source reveals all",
        "This one weird trick will make you rich, banks hate it",
        "{celeb} spotted doing {action}, fans in complete shock and disbelief",
        "Scientists baffled by this simple {topic} hack that changes everything",
    ]
    real_templates = [
        "{org} reports quarterly earnings of {number} percent growth this year",
        "Officials from {org} announced new policy on {topic} on Tuesday",
        "Researchers at {org} publish peer reviewed study on {disease} treatment",
        "{celeb} addressed reporters regarding the upcoming {topic} summit",
        "The {org} committee voted to approve funding for {topic} infrastructure",
        "Local authorities confirmed updates to {topic} regulations this week",
        "According to {org}, unemployment figures changed by {number} percent",
        "{org} released a statement clarifying its position on {topic}",
    ]

    celebs = ["a well-known senator", "a Hollywood actor", "a tech CEO", "a famous athlete"]
    diseases = ["diabetes", "the common cold", "hair loss", "back pain"]
    orgs = ["the World Health Organization", "the Ministry of Finance", "a major university", "the central bank"]
    products = ["supplement", "device", "tea", "patch"]
    topics = ["climate policy", "trade regulations", "public health", "education funding"]
    actions = ["quit their job", "moved abroad", "changed careers", "sold their company"]
    numbers = ["2.3", "4.1", "0.8", "5.6"]

    rows = []
    for _ in range(n_per_class):
        t = random.choice(fake_templates)
        text = t.format(
            celeb=random.choice(celebs), disease=random.choice(diseases),
            org=random.choice(orgs), product=random.choice(products),
            topic=random.choice(topics), action=random.choice(actions),
        )
        rows.append({"text": text, "label": 0})

    for _ in range(n_per_class):
        t = random.choice(real_templates)
        text = t.format(
            celeb=random.choice(celebs), disease=random.choice(diseases),
            org=random.choice(orgs), topic=random.choice(topics),
            number=random.choice(numbers),
        )
        rows.append({"text": text, "label": 1})

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser(description="Train the fake news detection models.")
    parser.add_argument("--demo", action="store_true", help="Use a small synthetic dataset instead of the real Kaggle data.")
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)

    if args.demo:
        print("Using synthetic DEMO dataset (for pipeline testing only, not real accuracy).")
        df = build_demo_dataset()
    else:
        print(f"Loading real dataset from {DATA_DIR} ...")
        df = load_real_dataset()

    print(f"Dataset size: {len(df)} rows")
    df["clean_text"] = df["text"].apply(clean_text)

    x = df["clean_text"]
    y = df["label"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    print("Vectorizing text (TF-IDF)...")
    vectorizer = TfidfVectorizer(max_df=0.7)
    xv_train = vectorizer.fit_transform(x_train)
    xv_test = vectorizer.transform(x_test)

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
        "random_forest": RandomForestClassifier(random_state=42),
    }

    metrics = {}
    for name, model in models.items():
        print(f"Training {name} ...")
        model.fit(xv_train, y_train)
        preds = model.predict(xv_test)
        metrics[name] = {
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "precision": round(precision_score(y_test, preds, zero_division=0), 4),
            "recall": round(recall_score(y_test, preds, zero_division=0), 4),
            "f1_score": round(f1_score(y_test, preds, zero_division=0), 4),
        }
        joblib.dump(model, os.path.join(MODELS_DIR, f"{name}.pkl"))
        print(f"  -> accuracy: {metrics[name]['accuracy']}")

    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "vectorizer.pkl"))

    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved all models + vectorizer to:", MODELS_DIR)
    print("Metrics summary:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
