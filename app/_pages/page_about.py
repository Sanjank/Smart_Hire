"""About page."""
import streamlit as st


def render():
    st.title("ℹ️ About SmartHire")
    st.markdown("---")

    st.markdown(
        """
## What is SmartHire?

**SmartHire** is an end-to-end Machine Learning project that bridges the gap between
job seekers and employers by intelligently matching resumes to job descriptions.

### 🎯 Objectives

- **Resume Classification** – automatically predict the professional domain of a resume.
- **Job Recommendation** – rank job listings by similarity to the candidate's profile.
- **Fit Scoring** – predict the probability of a candidate being shortlisted.
- **Skill Gap Analysis** – identify missing skills and provide learning resources.
- **Career Guidance** – generate personalised roadmaps based on skill gaps.
- **Job Clustering** – discover natural groupings in the job market using unsupervised ML.

---

## 🤖 Machine Learning Modules

| Module | Algorithm | Type |
|---|---|---|
| Resume Classifier | Logistic Regression, Random Forest, SVM | Supervised |
| Job Recommender | TF-IDF + Cosine Similarity | Content-Based |
| Fit Predictor | Logistic Regression + XGBoost | Supervised |
| Job Clustering | K-Means + PCA/t-SNE | Unsupervised |

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.10+ | Core language |
| Scikit-learn | ML algorithms, TF-IDF, pipelines |
| XGBoost | Gradient boosting classifier |
| NLTK | NLP preprocessing |
| Pandas / NumPy | Data manipulation |
| Matplotlib / Seaborn / Plotly | Visualisation |
| Streamlit | Web application framework |
| Joblib | Model serialisation |
| PyPDF2 | PDF text extraction |
| python-docx | DOCX text extraction |
| WordCloud | Resume visualisation |

---

## 📁 Project Structure

```
SmartHire/
├── data/                    # Datasets (CSV)
├── models/                  # Trained models (.pkl)
├── notebooks/               # EDA Jupyter notebooks
├── reports/                 # Evaluation plots & reports
├── src/
│   ├── data/                # Dataset generation
│   ├── parsing/             # Resume parser (PDF/DOCX)
│   ├── features/            # Skill extraction & gap analysis
│   ├── models/              # Classifier, recommender, clustering, fit predictor
│   └── evaluate.py          # Model evaluation script
├── app/
│   ├── streamlit_app.py     # Main app entry point
│   └── pages/               # Individual page modules
├── tests/                   # Unit tests
├── train_all.py             # Master training script
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download NLTK data
python -c "import nltk; nltk.download('all')"

# 3. Train all models
python train_all.py

# 4. Run the app
streamlit run app/streamlit_app.py
```

---

## 📊 Evaluation Metrics

- **Accuracy, Precision, Recall, F1-Score** – Classifier performance
- **ROC-AUC** – Fit predictor discrimination
- **Confusion Matrix** – Class-level error analysis
- **Silhouette Score** – Cluster quality
- **Precision@K** – Recommender relevance

---

## ☁️ Deployment

Deploy to **Streamlit Cloud** in 3 steps:
1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and connect the repo.
3. Set **Main file path** to `app/streamlit_app.py`.
"""
    )
