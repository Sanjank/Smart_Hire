"""
Job Recommendation Engine
Uses TF-IDF + Cosine Similarity to rank jobs against a resume.
"""

from __future__ import annotations
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "jobs_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


class JobRecommender:
    """
    Fit on a job corpus, then recommend top-N jobs for any resume text.
    """

    def __init__(self, max_features: int = 20000):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True,
            min_df=1,
        )
        self.job_matrix = None
        self.jobs_df: pd.DataFrame | None = None

    def fit(self, jobs_df: pd.DataFrame, text_col: str = "description"):
        self.jobs_df = jobs_df.reset_index(drop=True)
        corpus = jobs_df[text_col].fillna("").tolist()
        self.job_matrix = self.vectorizer.fit_transform(corpus)
        return self

    def recommend(self, resume_text: str, top_n: int = 10) -> pd.DataFrame:
        if self.job_matrix is None:
            raise RuntimeError("Fit the recommender first.")
        resume_vec = self.vectorizer.transform([resume_text])
        scores = cosine_similarity(resume_vec, self.job_matrix).flatten()
        top_idx = np.argsort(scores)[::-1][:top_n]
        results = self.jobs_df.iloc[top_idx].copy()
        results["match_score"] = (scores[top_idx] * 100).round(2)
        return results.reset_index(drop=True)

    def save(self, path: str):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "JobRecommender":
        return joblib.load(path)


def train_recommender(data_path: str = DATA_PATH, save: bool = True) -> JobRecommender:
    print("Loading jobs dataset...")
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["description"])
    print(f"  {len(df)} jobs loaded.")

    recommender = JobRecommender()
    recommender.fit(df)
    print("Recommender fitted.")

    if save:
        out = os.path.join(MODELS_DIR, "job_recommender.pkl")
        recommender.save(out)
        print(f"Saved to {out}")

    return recommender


def load_recommender() -> JobRecommender:
    path = os.path.join(MODELS_DIR, "job_recommender.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Recommender not found. Run: python src/models/recommender.py"
        )
    return JobRecommender.load(path)


def get_recommendations(resume_text: str, top_n: int = 10) -> pd.DataFrame:
    rec = load_recommender()
    return rec.recommend(resume_text, top_n=top_n)


if __name__ == "__main__":
    train_recommender()
