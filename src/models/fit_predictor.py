"""
Fit Predictor (Optional Module)
Predicts a candidate's probability of being shortlisted for a job.
Features: skill overlap, experience match, education match, text similarity.
Trains Logistic Regression + XGBoost.
"""

from __future__ import annotations
import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

EDUCATION_LEVELS = {
    "diploma": 1, "associate": 2, "associate's": 2,
    "bachelor": 3, "bachelor's": 3, "master": 4, "master's": 4, "phd": 5,
}

EXPERIENCE_MAP = {
    "0-1": 0.5, "1-3": 2, "3-5": 4, "5-8": 6.5, "8+": 10,
}


def _edu_score(text: str) -> int:
    text = text.lower()
    best = 0
    for kw, val in EDUCATION_LEVELS.items():
        if kw in text:
            best = max(best, val)
    return best


def _exp_years(text: str) -> float:
    """Extract years of experience from text as a numeric value."""
    text = text.lower()
    for pattern, years in EXPERIENCE_MAP.items():
        if pattern in text:
            return years
    match = re.search(r"(\d+)\s*(years?|yrs?)", text)
    return float(match.group(1)) if match else 2.0


def build_features(resume_text: str, job_text: str) -> np.ndarray:
    """
    Build a feature vector:
    [skill_overlap, edu_diff, exp_diff, cosine_sim]
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from src.features.skill_extractor import extract_skills

    r_skills = set(extract_skills(resume_text))
    j_skills = set(extract_skills(job_text))
    skill_overlap = len(r_skills & j_skills) / max(len(j_skills), 1)

    r_edu = _edu_score(resume_text)
    j_edu = _edu_score(job_text)
    edu_diff = max(0, j_edu - r_edu)  # positive means candidate is under-qualified

    r_exp = _exp_years(resume_text)
    j_exp = _exp_years(job_text)
    exp_diff = max(0, j_exp - r_exp)

    vec = TfidfVectorizer(max_features=5000, sublinear_tf=True)
    try:
        tfidf = vec.fit_transform([resume_text, job_text])
        sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    except Exception:
        sim = 0.0

    return np.array([skill_overlap, edu_diff, exp_diff, sim], dtype=float)


def generate_synthetic_training_data(n: int = 2000) -> pd.DataFrame:
    """
    Generate synthetic (features, label) pairs for demonstration.
    In production, replace with real shortlisting data.
    """
    np.random.seed(42)
    skill_overlap = np.random.beta(2, 3, n)
    edu_diff = np.random.choice([0, 1, 2], n, p=[0.6, 0.3, 0.1])
    exp_diff = np.random.exponential(1.5, n)
    cosine_sim = np.random.beta(2, 2, n)

    # Positive label if good skill overlap, low edu/exp gap, high similarity
    score = (
        0.5 * skill_overlap
        - 0.15 * edu_diff
        - 0.05 * exp_diff
        + 0.3 * cosine_sim
    )
    label = (score > score.mean()).astype(int)

    return pd.DataFrame({
        "skill_overlap": skill_overlap,
        "edu_diff": edu_diff,
        "exp_diff": exp_diff,
        "cosine_sim": cosine_sim,
        "label": label,
    })


def train_fit_predictor(save: bool = True) -> dict:
    print("Generating synthetic training data for fit predictor...")
    df = generate_synthetic_training_data(2000)

    X = df[["skill_overlap", "edu_diff", "exp_diff", "cosine_sim"]].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = {}

    # Logistic Regression
    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))])
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    y_proba = lr.predict_proba(X_test)[:, 1]
    results["Logistic Regression"] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "report": classification_report(y_test, y_pred),
    }
    print(f"  LR  Accuracy: {results['Logistic Regression']['accuracy']:.4f}  "
          f"ROC-AUC: {results['Logistic Regression']['roc_auc']:.4f}")

    best_model = lr

    # XGBoost
    if XGBOOST_AVAILABLE:
        xgb = XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=4,
            eval_metric="logloss", random_state=42
        )
        xgb.fit(X_train, y_train)
        y_pred_xgb = xgb.predict(X_test)
        y_proba_xgb = xgb.predict_proba(X_test)[:, 1]
        results["XGBoost"] = {
            "accuracy": accuracy_score(y_test, y_pred_xgb),
            "roc_auc": roc_auc_score(y_test, y_proba_xgb),
            "report": classification_report(y_test, y_pred_xgb),
        }
        print(f"  XGB Accuracy: {results['XGBoost']['accuracy']:.4f}  "
              f"ROC-AUC: {results['XGBoost']['roc_auc']:.4f}")

        if results["XGBoost"]["roc_auc"] > results["Logistic Regression"]["roc_auc"]:
            best_model = xgb

    if save:
        joblib.dump(best_model, os.path.join(MODELS_DIR, "fit_predictor.pkl"))
        print("Saved fit_predictor.pkl")

    return results


def load_fit_predictor():
    path = os.path.join(MODELS_DIR, "fit_predictor.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Fit predictor not found. Run: python src/models/fit_predictor.py"
        )
    return joblib.load(path)


def predict_fit_score(resume_text: str, job_text: str) -> float:
    """Return probability (0–100) that the candidate is a good fit."""
    model = load_fit_predictor()
    features = build_features(resume_text, job_text).reshape(1, -1)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(features)[0][1]
    else:
        prob = float(model.predict(features)[0])
    return round(prob * 100, 2)


if __name__ == "__main__":
    train_fit_predictor()
