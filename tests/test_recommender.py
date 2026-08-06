"""Unit tests for the JobRecommender."""
import sys, os
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_recommender_fit_and_recommend(tmp_path):
    from src.data.generate_data import generate_jobs_dataset
    from src.models.recommender import JobRecommender

    jobs_df = generate_jobs_dataset(100)
    rec = JobRecommender()
    rec.fit(jobs_df)

    resume = "Python developer with machine learning and pandas experience"
    results = rec.recommend(resume, top_n=5)

    assert len(results) == 5
    assert "match_score" in results.columns
    assert (results["match_score"] >= 0).all()
    assert (results["match_score"] <= 100).all()


def test_recommender_scores_decreasing(tmp_path):
    from src.data.generate_data import generate_jobs_dataset
    from src.models.recommender import JobRecommender

    jobs_df = generate_jobs_dataset(100)
    rec = JobRecommender()
    rec.fit(jobs_df)

    results = rec.recommend("data scientist with deep learning skills", top_n=10)
    scores = results["match_score"].tolist()
    assert scores == sorted(scores, reverse=True)


def test_recommender_save_load(tmp_path):
    from src.data.generate_data import generate_jobs_dataset
    from src.models.recommender import JobRecommender

    jobs_df = generate_jobs_dataset(50)
    rec = JobRecommender()
    rec.fit(jobs_df)

    save_path = str(tmp_path / "rec.pkl")
    rec.save(save_path)
    loaded = JobRecommender.load(save_path)

    results = loaded.recommend("software engineer with java experience", top_n=3)
    assert len(results) == 3
