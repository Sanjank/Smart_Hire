"""Analytics Dashboard page – EDA visualisations, clustering insights."""
import streamlit as st
import os, sys
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


@st.cache_data
def _load_resume_data():
    path = os.path.join(ROOT, "data", "resume_dataset.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data
def _load_jobs_data():
    path = os.path.join(ROOT, "data", "jobs_dataset.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data
def _load_clustered_jobs():
    path = os.path.join(ROOT, "data", "jobs_clustered.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def plot_category_distribution(df: pd.DataFrame):
    counts = df["category"].value_counts().reset_index()
    counts.columns = ["category", "count"]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=counts, x="count", y="category", hue="category",
                palette="viridis", legend=False, ax=ax)
    ax.set_xlabel("Count")
    ax.set_ylabel("Category")
    ax.set_title("Resume Category Distribution")
    plt.tight_layout()
    return fig


def plot_resume_length_distribution(df: pd.DataFrame):
    df = df.copy()
    df["word_count"] = df["resume_text"].fillna("").apply(lambda x: len(str(x).split()))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df["word_count"], kde=True, color="steelblue", ax=axes[0], bins=30)
    axes[0].set_title("Resume Word Count Distribution")
    axes[0].set_xlabel("Word Count")
    sns.boxplot(data=df, x="word_count", y="category", hue="category",
                palette="Set2", legend=False, ax=axes[1])
    axes[1].set_title("Word Count by Category")
    axes[1].set_xlabel("Word Count")
    plt.tight_layout()
    return fig


def plot_job_category_distribution(df: pd.DataFrame):
    counts = df["category"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(
        counts.values, labels=counts.index, autopct="%1.1f%%",
        startangle=90, pctdistance=0.85,
        colors=sns.color_palette("tab20", len(counts))
    )
    ax.set_title("Job Category Distribution")
    plt.tight_layout()
    return fig


def plot_salary_distribution(df: pd.DataFrame):
    if "salary_range" not in df.columns:
        return None
    def parse_low(s):
        try:
            return int(str(s).replace("$", "").replace(",", "").split("-")[0].strip().replace("+", ""))
        except Exception:
            return np.nan
    df = df.copy()
    df["salary_low"] = df["salary_range"].apply(parse_low)
    df = df.dropna(subset=["salary_low"])
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df, x="salary_low", y="category", hue="category",
                palette="coolwarm", legend=False, ax=ax)
    ax.set_title("Salary Distribution by Job Category")
    ax.set_xlabel("Salary (Low End, USD)")
    plt.tight_layout()
    return fig


def plot_cluster_distribution(df: pd.DataFrame):
    counts = df["cluster"].value_counts().sort_index().reset_index()
    counts.columns = ["cluster", "count"]
    counts["cluster"] = counts["cluster"].astype(str)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=counts, x="cluster", y="count", hue="cluster",
                palette="tab20", legend=False, ax=ax)
    ax.set_title("Job Cluster Sizes")
    ax.set_xlabel("Cluster ID")
    ax.set_ylabel("Number of Jobs")
    plt.tight_layout()
    return fig


def render():
    st.title("📊 Analytics Dashboard")
    st.markdown("---")

    resume_df = _load_resume_data()
    jobs_df = _load_jobs_data()
    clustered_df = _load_clustered_jobs()

    # ── Dataset overview ─────────────────────────────────────────────────────────
    st.markdown("## 📁 Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Resumes", len(resume_df) if resume_df is not None else "—")
    c2.metric("Total Jobs", len(jobs_df) if jobs_df is not None else "—")
    c3.metric("Job Categories", resume_df["category"].nunique() if resume_df is not None else "—")
    c4.metric("Companies", jobs_df["company"].nunique() if jobs_df is not None else "—")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📄 Resumes", "💼 Jobs", "🗺️ Clusters", "📈 Model Reports", "🌐 Word Cloud"
    ])

    # ── Tab 1: Resume EDA ────────────────────────────────────────────────────────
    with tab1:
        if resume_df is None:
            st.info("Run `python train_all.py` to generate datasets.")
        else:
            st.markdown("### Category Distribution")
            st.pyplot(plot_category_distribution(resume_df))

            st.markdown("### Resume Length Analysis")
            st.pyplot(plot_resume_length_distribution(resume_df))

            st.markdown("### Sample Data")
            st.dataframe(resume_df.head(20), width="stretch")

    # ── Tab 2: Jobs EDA ──────────────────────────────────────────────────────────
    with tab2:
        if jobs_df is None:
            st.info("Run `python train_all.py` to generate datasets.")
        else:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("### Job Category Distribution")
                st.pyplot(plot_job_category_distribution(jobs_df))
            with col_b:
                st.markdown("### Salary by Category")
                sal_fig = plot_salary_distribution(jobs_df)
                if sal_fig:
                    st.pyplot(sal_fig)

            st.markdown("### Sample Jobs")
            st.dataframe(jobs_df.head(20), width="stretch")

    # ── Tab 3: Cluster Insights ──────────────────────────────────────────────────
    with tab3:
        if clustered_df is None:
            st.info("Run clustering first: `python src/models/clustering.py`")
        else:
            st.markdown("### Cluster Size Distribution")
            st.pyplot(plot_cluster_distribution(clustered_df))

        reports_dir = os.path.join(ROOT, "reports")
        for img_file, title in [
            ("clusters_pca.png", "PCA 2D Cluster Visualisation"),
            ("clusters_tsne.png", "t-SNE 2D Cluster Visualisation"),
            ("elbow_silhouette.png", "Elbow & Silhouette Analysis"),
        ]:
            img_path = os.path.join(reports_dir, img_file)
            if os.path.exists(img_path):
                st.markdown(f"### {title}")
                st.image(img_path)

        models_dir = os.path.join(ROOT, "models")
        cluster_pkl = os.path.join(models_dir, "job_clustering.pkl")
        if os.path.exists(cluster_pkl):
            import joblib
            cluster_data = joblib.load(cluster_pkl)
            top_terms = cluster_data.get("top_terms", {})
            if top_terms:
                st.markdown("### Top Keywords per Cluster")
                n_cols = 3
                items = list(top_terms.items())
                for row_start in range(0, len(items), n_cols):
                    cols = st.columns(n_cols)
                    for col, (cid, terms) in zip(cols, items[row_start:row_start + n_cols]):
                        col.markdown(f"**Cluster {cid}**")
                        col.write(", ".join(terms))

    # ── Tab 4: Model Reports ─────────────────────────────────────────────────────
    with tab4:
        reports_dir = os.path.join(ROOT, "reports")
        cm_path = os.path.join(reports_dir, "confusion_matrix.png")
        dist_path = os.path.join(reports_dir, "category_distribution.png")
        report_json = os.path.join(reports_dir, "evaluation_report.json")

        if os.path.exists(cm_path):
            st.markdown("### Confusion Matrix")
            st.image(cm_path)
        if os.path.exists(dist_path):
            st.markdown("### Category Distribution")
            st.image(dist_path)
        if os.path.exists(report_json):
            import json
            with open(report_json) as f:
                report = json.load(f)
            st.markdown("### Evaluation Metrics")
            for model_name, metrics in report.items():
                if isinstance(metrics, dict):
                    st.markdown(f"**{model_name}**")
                    st.json(metrics)
                else:
                    st.write(f"**{model_name}:** {metrics}")
        if not any(os.path.exists(p) for p in [cm_path, dist_path, report_json]):
            st.info("Run `python src/evaluate.py` to generate model reports.")

    # ── Tab 5: Word Cloud ────────────────────────────────────────────────────────
    with tab5:
        if resume_df is None:
            st.info("Dataset not found.")
        else:
            try:
                from wordcloud import WordCloud
                text_all = " ".join(resume_df["resume_text"].fillna("").tolist())
                wc = WordCloud(
                    width=900, height=450, background_color="white",
                    colormap="viridis", max_words=200
                ).generate(text_all)
                fig, ax = plt.subplots(figsize=(12, 6))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                ax.set_title("Most Common Words in Resumes")
                st.pyplot(fig)
                plt.close()
            except ImportError:
                st.info("Install `wordcloud` for this visualisation: `pip install wordcloud`")
            except Exception as e:
                st.error(f"Word cloud error: {e}")
