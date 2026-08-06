"""Home page"""
import streamlit as st


def render():
    st.title("🎯 SmartHire – Resume-to-Job Matching & Career Guidance Engine")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 📄 Upload Resume")
        st.markdown(
            "Upload your PDF or DOCX resume and let our AI parse, classify, "
            "and match it against hundreds of real job listings."
        )
    with col2:
        st.markdown("### 💼 Job Recommendations")
        st.markdown(
            "Get personalised Top-10 job recommendations ranked by cosine "
            "similarity between your resume and each job description."
        )
    with col3:
        st.markdown("### 🔍 Skill Gap Report")
        st.markdown(
            "Discover exactly which skills you are missing for your target role "
            "and get curated learning resources to close the gap."
        )

    st.markdown("---")

    col4, col5 = st.columns(2)
    with col4:
        st.markdown("### 🤖 ML Modules")
        st.markdown(
            """
| Module | Algorithm |
|---|---|
| Resume Classifier | Logistic Regression · Random Forest · SVM |
| Job Recommender | TF-IDF + Cosine Similarity |
| Fit Predictor | Logistic Regression · XGBoost |
| Job Clustering | K-Means · Elbow · Silhouette |
"""
        )
    with col5:
        st.markdown("### 🚀 How to get started")
        st.markdown(
            """
1. Click **📄 Upload Resume** in the sidebar.  
2. Upload your PDF or DOCX file.  
3. Click **Analyse Resume**.  
4. Explore the **Jobs**, **Skill Gap**, and **Analytics** pages.
"""
        )

    st.markdown("---")
    st.info(
        "💡 **Tip:** Make sure you have trained the models first by running "
        "`python train_all.py` from the project root."
    )

    # Quick-stats from data if available
    import os, sys
    ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    resume_csv = os.path.join(ROOT, "data", "resume_dataset.csv")
    jobs_csv = os.path.join(ROOT, "data", "jobs_dataset.csv")

    if os.path.exists(resume_csv) and os.path.exists(jobs_csv):
        import pandas as pd
        r = pd.read_csv(resume_csv)
        j = pd.read_csv(jobs_csv)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Resumes in DB", len(r))
        c2.metric("Jobs in DB", len(j))
        c3.metric("Job Categories", r["category"].nunique())
        c4.metric("Companies", j["company"].nunique() if "company" in j.columns else "—")
