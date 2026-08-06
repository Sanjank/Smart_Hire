"""
Model Evaluation Script
Loads trained models, evaluates on held-out data, and saves a report.
"""

from __future__ import annotations
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    average_precision_score,
)

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, BASE_DIR)

from src.models.classifier import load_data as load_resume_data, load_classifier
from src.models.recommender import load_recommender

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)


# ── Classifier Evaluation ───────────────────────────────────────────────────────

def evaluate_classifier() -> dict:
    print("\n=== Resume Classifier Evaluation ===")
    texts, labels = load_resume_data()
    _, X_test, _, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    pipeline = load_classifier()
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Confusion matrix
    classes = sorted(set(labels))
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt="d", xticklabels=classes, yticklabels=classes,
        cmap="Blues", ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix – Resume Classifier")
    plt.tight_layout()
    cm_path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved to {cm_path}")

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ── Recommender Precision@K ─────────────────────────────────────────────────────

def evaluate_recommender_precision_at_k(k: int = 5) -> float:
    """
    Heuristic Precision@K:
    For a sample of resumes, check if the true category appears
    in the top-K recommended jobs.
    """
    print(f"\n=== Job Recommender Precision@{k} ===")
    from src.data.generate_data import CATEGORIES, make_resume_text
    import random
    random.seed(42)

    recommender = load_recommender()
    hits = 0
    n_eval = 100

    for _ in range(n_eval):
        cat = random.choice(list(CATEGORIES.keys()))
        resume = make_resume_text(cat)
        recs = recommender.recommend(resume, top_n=k)
        if "category" in recs.columns and cat in recs["category"].values:
            hits += 1

    precision_at_k = hits / n_eval
    print(f"  Precision@{k} : {precision_at_k:.4f}  ({hits}/{n_eval})")
    return precision_at_k


# ── Category Distribution Chart ────────────────────────────────────────────────

def plot_category_distribution():
    data_path = os.path.join(BASE_DIR, "data", "resume_dataset.csv")
    if not os.path.exists(data_path):
        print("resume_dataset.csv not found, skipping distribution plot.")
        return

    df = pd.read_csv(data_path)
    counts = df["category"].value_counts()

    plt.figure(figsize=(12, 6))
    sns.barplot(x=counts.values, y=counts.index, palette="viridis")
    plt.title("Resume Category Distribution")
    plt.xlabel("Count")
    plt.ylabel("Category")
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "category_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\nCategory distribution chart saved to {path}")


# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    report = {}

    try:
        report["classifier"] = evaluate_classifier()
    except Exception as e:
        print(f"Classifier evaluation failed: {e}")

    try:
        report["recommender_precision_at_5"] = evaluate_recommender_precision_at_k(5)
    except Exception as e:
        print(f"Recommender evaluation failed: {e}")

    plot_category_distribution()

    report_path = os.path.join(REPORTS_DIR, "evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nEvaluation report saved to {report_path}")


if __name__ == "__main__":
    main()
