"""
Master training script.
Run this once to generate data and train all models.

Usage:
    python train_all.py
"""

import os
import sys
import time

BASE_DIR = os.path.dirname(__file__)
sys.path.insert(0, BASE_DIR)


def step(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def main():
    total_start = time.time()

    # ── Step 1: Generate datasets ───────────────────────────────────────────────
    step("Step 1/5 – Generating datasets")
    from src.data.generate_data import generate_resume_dataset, generate_jobs_dataset
    import pandas as pd

    data_dir = os.path.join(BASE_DIR, "data")
    os.makedirs(data_dir, exist_ok=True)

    resumes = generate_resume_dataset(1000)
    resumes.to_csv(os.path.join(data_dir, "resume_dataset.csv"), index=False)
    print(f"  resume_dataset.csv  ({len(resumes)} rows)")

    jobs = generate_jobs_dataset(500)
    jobs.to_csv(os.path.join(data_dir, "jobs_dataset.csv"), index=False)
    print(f"  jobs_dataset.csv    ({len(jobs)} rows)")

    # ── Step 2: Train classifier ────────────────────────────────────────────────
    step("Step 2/5 – Training resume classifier")
    from src.models.classifier import train as train_classifier
    results = train_classifier(
        data_path=os.path.join(data_dir, "resume_dataset.csv"), save=True
    )
    for name, m in results.items():
        print(f"  {name:25s}  Acc={m['accuracy']:.4f}  F1={m['f1']:.4f}")

    # ── Step 3: Train recommender ───────────────────────────────────────────────
    step("Step 3/5 – Training job recommender")
    from src.models.recommender import train_recommender
    train_recommender(
        data_path=os.path.join(data_dir, "jobs_dataset.csv"), save=True
    )

    # ── Step 4: Job clustering ──────────────────────────────────────────────────
    step("Step 4/5 – Job clustering")
    from src.models.clustering import run_clustering
    _, _, top_terms, sil = run_clustering(
        data_path=os.path.join(data_dir, "jobs_dataset.csv"), save=True
    )
    print(f"  Silhouette Score: {sil:.4f}")

    # ── Step 5: Fit predictor ───────────────────────────────────────────────────
    step("Step 5/5 – Training fit predictor")
    from src.models.fit_predictor import train_fit_predictor
    train_fit_predictor(save=True)

    elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"  All models trained in {elapsed:.1f}s")
    print(f"  Models saved to: {os.path.join(BASE_DIR, 'models')}/")
    print(f"  Reports saved to: {os.path.join(BASE_DIR, 'reports')}/")
    print(f"{'='*60}")
    print("\nNext step: run 'streamlit run app/streamlit_app.py'")


if __name__ == "__main__":
    main()
