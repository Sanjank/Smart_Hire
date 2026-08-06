# 🎯 SmartHire – Resume-to-Job Matching & Career Guidance Engine

A complete, end-to-end Machine Learning project that matches resumes to job listings,
predicts fit probability, identifies skill gaps, and provides personalised career guidance —
all through an interactive Streamlit web portal.

---

## ✨ Features

| Feature | Description |
|---|---|
| Resume Upload | PDF and DOCX support with automatic text extraction |
| Resume Classifier | Predicts the professional domain (10 categories) |
| Job Recommender | Top-N jobs ranked by TF-IDF cosine similarity |
| Fit Score | ML-predicted shortlisting probability (0–100%) |
| Skill Gap Report | Missing skills identified with curated learning resources |
| Career Guidance | Personalised roadmap based on skill gaps |
| Job Clustering | K-Means clusters of the job market with visualisations |
| Analytics Dashboard | EDA charts, word clouds, model reports |

---

## 🤖 ML Modules

```
A. Resume Category Classifier  →  Logistic Regression + Random Forest + SVM
B. Job Recommendation Engine   →  TF-IDF + Cosine Similarity
C. Skill Gap Analyzer          →  Rule-based skill taxonomy matching
D. Job Clustering              →  K-Means + PCA + t-SNE
E. Fit Predictor               →  Logistic Regression + XGBoost
```

---

## 📁 Project Structure

```
SmartHire/
├── data/                        # Auto-generated CSV datasets
│   ├── resume_dataset.csv
│   ├── jobs_dataset.csv
│   └── jobs_clustered.csv
├── models/                      # Serialised model artefacts (.pkl)
│   ├── resume_classifier.pkl
│   ├── label_encoder.pkl
│   ├── job_recommender.pkl
│   ├── job_clustering.pkl
│   └── fit_predictor.pkl
├── notebooks/
│   ├── 01_EDA.ipynb             # Exploratory data analysis
│   └── 02_Model_Training.ipynb # Training & evaluation walkthrough
├── reports/                     # Auto-generated plots & metrics
│   ├── confusion_matrix.png
│   ├── category_distribution.png
│   ├── clusters_pca.png
│   ├── clusters_tsne.png
│   ├── elbow_silhouette.png
│   └── evaluation_report.json
├── src/
│   ├── data/
│   │   └── generate_data.py     # Synthetic dataset generator
│   ├── parsing/
│   │   └── resume_parser.py     # PDF/DOCX parser + NLP preprocessing
│   ├── features/
│   │   └── skill_extractor.py   # Skill extraction & gap analysis
│   ├── models/
│   │   ├── classifier.py        # Resume category classifier
│   │   ├── recommender.py       # Job recommender
│   │   ├── clustering.py        # Job clustering
│   │   └── fit_predictor.py     # Fit probability predictor
│   └── evaluate.py              # Evaluation script
├── app/
│   ├── streamlit_app.py         # Main app entry point
│   └── pages/
│       ├── page_home.py
│       ├── page_upload.py
│       ├── page_jobs.py
│       ├── page_skills.py
│       ├── page_analytics.py
│       └── page_about.py
├── tests/
│   ├── test_parser.py
│   ├── test_skill_extractor.py
│   ├── test_classifier.py
│   └── test_recommender.py
├── .streamlit/
│   └── config.toml              # Streamlit theme & server config
├── train_all.py                 # Master training script
├── setup.py
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### Prerequisites
- Python 3.10 or higher
- pip

### 1. Clone the repository

```bash
git clone https://github.com/your-username/SmartHire.git
cd SmartHire
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK data

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('wordnet')"
```

### 5. Train all models (one command)

```bash
python train_all.py
```

This will:
- Generate `resume_dataset.csv` (1,000 samples) and `jobs_dataset.csv` (500 jobs)
- Train the Resume Classifier (LR + RF + SVM), save best model
- Train the Job Recommender
- Run Job Clustering with elbow analysis
- Train the Fit Predictor

Expected time: **1–3 minutes** depending on hardware.

### 6. Launch the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

Open your browser at **http://localhost:8501**

---

## 🧪 Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## 📊 Running Evaluation

```bash
python src/evaluate.py
```

Generates confusion matrix, category distribution, and Precision@5 in `reports/`.

---

## 🤖 Module Reference

### Resume Parser (`src/parsing/resume_parser.py`)
```python
from src.parsing.resume_parser import parse_resume

with open("resume.pdf", "rb") as f:
    result = parse_resume(f.read(), "resume.pdf")

print(result["predicted_category"])  # e.g. "Data Science"
print(result["email"])
```

### Skill Extractor (`src/features/skill_extractor.py`)
```python
from src.features.skill_extractor import extract_skills, analyze_skill_gap

skills = extract_skills(resume_text)
gap = analyze_skill_gap(skills, required_job_skills)
print(gap["missing_skills"])
print(gap["match_percentage"])
```

### Classifier (`src/models/classifier.py`)
```python
from src.models.classifier import predict_category
category = predict_category("Python developer with ML experience")
```

### Recommender (`src/models/recommender.py`)
```python
from src.models.recommender import get_recommendations
recs = get_recommendations(resume_text, top_n=10)
print(recs[["title", "company", "match_score"]])
```

### Fit Predictor (`src/models/fit_predictor.py`)
```python
from src.models.fit_predictor import predict_fit_score
score = predict_fit_score(resume_text, job_description)
print(f"Fit probability: {score:.1f}%")
```

---

## 📏 Evaluation Metrics

| Metric | Module | Value (typical) |
|---|---|---|
| Accuracy | Classifier | ~0.97 |
| F1 Score (weighted) | Classifier | ~0.97 |
| ROC-AUC | Fit Predictor | ~0.82 |
| Silhouette Score | Clustering | ~0.12–0.25 |
| Precision@5 | Recommender | ~0.80 |

*Values are on the synthetic dataset. Real-world data will vary.*

---

## ☁️ Deployment on Streamlit Cloud

1. **Push to GitHub** (remove `.pkl` files from `.gitignore` or use Git LFS)

2. **Add a `packages.txt`** if system deps are needed (usually not required)

3. **Go to** [share.streamlit.io](https://share.streamlit.io)

4. Click **New app** → connect your GitHub repo

5. Set:
   - **Repository:** `your-username/SmartHire`
   - **Branch:** `main`
   - **Main file path:** `app/streamlit_app.py`

6. Add a `startup command` or pre-run script to call `train_all.py` if models aren't committed:
   ```toml
   # .streamlit/config.toml already configured
   ```
   Or commit the pre-trained `.pkl` files directly (recommended for cloud).

7. Click **Deploy** 🚀

---

## 🧩 Adding Real Data

Replace the synthetic datasets with real data:

1. **Resume dataset** – scrape LinkedIn/Kaggle resume datasets, format as:
   ```
   resume_text,category
   "Full text of resume...",Data Science
   ```

2. **Jobs dataset** – use job boards APIs (Indeed, LinkedIn), format as:
   ```
   job_id,title,company,category,description,required_skills,...
   ```

3. Re-run `python train_all.py`

---

## 📦 Dependencies

See `requirements.txt`. Key packages:

| Package | Version | Purpose |
|---|---|---|
| streamlit | 1.35.0 | Web UI |
| scikit-learn | 1.5.0 | ML algorithms |
| xgboost | 2.0.3 | Gradient boosting |
| nltk | 3.8.1 | NLP |
| pandas | 2.2.2 | Data manipulation |
| PyPDF2 | 3.0.1 | PDF parsing |
| python-docx | 1.1.2 | DOCX parsing |
| wordcloud | 1.9.3 | Visualisation |
| joblib | 1.4.2 | Model serialisation |

---

## 📄 License

MIT License – free to use, modify, and distribute.

---

*Built with ❤️ using Python, Scikit-learn, and Streamlit*
