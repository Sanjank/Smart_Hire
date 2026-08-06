"""Unit tests for the classifier module (train + predict)."""
import sys, os
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_train_classifier_runs(tmp_path):
    """Train on a small synthetic dataset and verify output keys."""
    import pandas as pd
    from src.data.generate_data import generate_resume_dataset

    data_path = str(tmp_path / "resumes.csv")
    df = generate_resume_dataset(200)
    df.to_csv(data_path, index=False)

    from src.models.classifier import train
    results = train(data_path=data_path, save=False)

    assert isinstance(results, dict)
    assert len(results) > 0
    for name, metrics in results.items():
        assert "accuracy" in metrics
        assert 0 <= metrics["accuracy"] <= 1.0
        assert "f1" in metrics


def test_predict_category_with_pipeline(tmp_path):
    """Train a quick pipeline and verify prediction is a known category."""
    import pandas as pd
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from src.data.generate_data import generate_resume_dataset, CATEGORIES

    df = generate_resume_dataset(300)
    texts = df["resume_text"].tolist()
    labels = df["category"].tolist()

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipeline.fit(texts, labels)

    sample = "Python developer with machine learning and pandas experience"
    pred = pipeline.predict([sample])[0]
    assert pred in CATEGORIES.keys()
