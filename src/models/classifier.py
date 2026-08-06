"""
Resume Category Classifier
Trains Logistic Regression, Random Forest, and SVM on TF-IDF features.
Saves the best model and vectorizer to models/.
"""

from __future__ import annotations
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "resume_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def load_data(path: str = DATA_PATH):
    df = pd.read_csv(path)
    df = df.dropna(subset=["resume_text", "category"])
    return df["resume_text"].tolist(), df["category"].tolist()


def build_pipeline(clf) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=15000,
            sublinear_tf=True,
            min_df=2,
        )),
        ("clf", clf),
    ])


MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, C=5.0, class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=None, class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "SVM (LinearSVC)": LinearSVC(
        C=1.0, class_weight="balanced", max_iter=2000, random_state=42
    ),
}


def evaluate(pipeline: Pipeline, X_test, y_test, label_encoder: LabelEncoder) -> dict:
    y_pred = pipeline.predict(X_test)
    y_true_enc = label_encoder.transform(y_test)
    y_pred_enc = label_encoder.transform(y_pred)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "report": classification_report(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classes": label_encoder.classes_,
    }


def train(data_path: str = DATA_PATH, save: bool = True) -> dict:
    print("Loading data...")
    texts, labels = load_data(data_path)

    le = LabelEncoder()
    le.fit(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    results = {}
    best_f1 = -1
    best_name = None
    best_pipeline = None

    for name, clf in MODELS.items():
        print(f"\nTraining {name}...")
        pipeline = build_pipeline(clf)
        pipeline.fit(X_train, y_train)

        metrics = evaluate(pipeline, X_test, y_test, le)
        results[name] = metrics

        print(f"  Accuracy : {metrics['accuracy']:.4f}")
        print(f"  F1 Score : {metrics['f1']:.4f}")

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_name = name
            best_pipeline = pipeline

    print(f"\nBest model: {best_name}  (F1={best_f1:.4f})")

    if save and best_pipeline is not None:
        joblib.dump(best_pipeline, os.path.join(MODELS_DIR, "resume_classifier.pkl"))
        joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.pkl"))
        print("Saved resume_classifier.pkl and label_encoder.pkl")

    return results


def load_classifier():
    path = os.path.join(MODELS_DIR, "resume_classifier.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Classifier not found. Run: python src/models/classifier.py"
        )
    return joblib.load(path)


def predict_category(text: str) -> str:
    pipeline = load_classifier()
    return pipeline.predict([text])[0]


def predict_proba(text: str) -> dict:
    """Return probability dict for models that support predict_proba."""
    pipeline = load_classifier()
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        tfidf = pipeline.named_steps["tfidf"]
        X = tfidf.transform([text])
        proba = clf.predict_proba(X)[0]
        le_path = os.path.join(MODELS_DIR, "label_encoder.pkl")
        if os.path.exists(le_path):
            le = joblib.load(le_path)
            return dict(zip(le.classes_, proba))
        return dict(enumerate(proba))
    # Fallback: just return the predicted class
    return {predict_category(text): 1.0}


if __name__ == "__main__":
    train()
