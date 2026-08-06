"""
Job Clustering Module
K-Means on TF-IDF job descriptions.
Elbow Method + Silhouette Score + PCA / t-SNE visualisation.
"""

from __future__ import annotations
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from scipy.sparse import issparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "jobs_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


def load_jobs(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path).dropna(subset=["description"])
    return df


def vectorize(texts: list[str], max_features: int = 10000):
    vec = TfidfVectorizer(max_features=max_features, sublinear_tf=True, min_df=2)
    X = vec.fit_transform(texts)
    return X, vec


def elbow_analysis(X, k_range=range(2, 16), save_path: str | None = None):
    inertias, sil_scores = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)
        if k > 1:
            labels = km.labels_
            score = silhouette_score(X, labels, sample_size=min(3000, X.shape[0]))
            sil_scores.append(score)
        else:
            sil_scores.append(0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(list(k_range), inertias, marker="o", color="steelblue")
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(True)

    axes[1].plot(list(k_range), sil_scores, marker="s", color="coral")
    axes[1].set_title("Silhouette Score vs k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()

    best_k = list(k_range)[np.argmax(sil_scores)]
    return best_k, inertias, sil_scores


def fit_kmeans(X, n_clusters: int = 10) -> KMeans:
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    km.fit(X)
    return km


def visualize_clusters_pca(X, labels, save_path: str | None = None):
    X_dense = X.toarray() if issparse(X) else X
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_dense)

    df_plot = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "cluster": labels.astype(str)})
    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=df_plot, x="x", y="y", hue="cluster", palette="tab20", alpha=0.7, s=40)
    plt.title("Job Clusters (PCA 2D)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", ncol=1)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def visualize_clusters_tsne(X, labels, save_path: str | None = None, sample: int = 1000):
    X_dense = X.toarray() if issparse(X) else X
    if X_dense.shape[0] > sample:
        idx = np.random.choice(X_dense.shape[0], sample, replace=False)
        X_dense = X_dense[idx]
        labels = labels[idx]

    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=300)
    coords = tsne.fit_transform(X_dense)

    df_plot = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "cluster": labels.astype(str)})
    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=df_plot, x="x", y="y", hue="cluster", palette="tab20", alpha=0.7, s=40)
    plt.title("Job Clusters (t-SNE 2D)")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", ncol=1)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def get_cluster_top_terms(vectorizer: TfidfVectorizer, km: KMeans, n_terms: int = 10) -> dict:
    terms = vectorizer.get_feature_names_out()
    cluster_terms = {}
    for i, center in enumerate(km.cluster_centers_):
        top_idx = center.argsort()[-n_terms:][::-1]
        cluster_terms[i] = [terms[idx] for idx in top_idx]
    return cluster_terms


def run_clustering(data_path: str = DATA_PATH, n_clusters: int | None = None, save: bool = True):
    print("Loading jobs...")
    df = load_jobs(data_path)
    texts = df["description"].tolist()

    print("Vectorizing...")
    X, vec = vectorize(texts)

    elbow_img = os.path.join(REPORTS_DIR, "elbow_silhouette.png")
    print("Running elbow analysis (k=2..15)...")
    best_k, inertias, sil_scores = elbow_analysis(X, save_path=elbow_img)
    print(f"  Best k by silhouette: {best_k}")

    k = n_clusters if n_clusters else best_k
    print(f"Fitting K-Means with k={k}...")
    km = fit_kmeans(X, n_clusters=k)
    df["cluster"] = km.labels_

    sil = silhouette_score(X, km.labels_, sample_size=min(3000, X.shape[0]))
    print(f"  Final Silhouette Score: {sil:.4f}")

    visualize_clusters_pca(X, km.labels_, save_path=os.path.join(REPORTS_DIR, "clusters_pca.png"))
    visualize_clusters_tsne(X, km.labels_, save_path=os.path.join(REPORTS_DIR, "clusters_tsne.png"))

    top_terms = get_cluster_top_terms(vec, km)

    if save:
        joblib.dump({"kmeans": km, "vectorizer": vec, "top_terms": top_terms},
                    os.path.join(MODELS_DIR, "job_clustering.pkl"))
        df.to_csv(os.path.join(BASE_DIR, "data", "jobs_clustered.csv"), index=False)
        print("Saved job_clustering.pkl and jobs_clustered.csv")

    return km, vec, top_terms, sil


if __name__ == "__main__":
    run_clustering()
