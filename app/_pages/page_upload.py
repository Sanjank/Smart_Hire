"""Upload Resume page – parse, classify, and persist results in session state."""
import streamlit as st
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, ROOT)


@st.cache_resource(show_spinner="Loading classifier…")
def _get_classifier():
    from src.models.classifier import load_classifier
    return load_classifier()


@st.cache_resource(show_spinner="Loading recommender…")
def _get_recommender():
    from src.models.recommender import load_recommender
    return load_recommender()


def _run_analysis(file_bytes: bytes, filename: str):
    """Run full pipeline and persist every result into session_state."""
    from src.parsing.resume_parser import parse_resume
    from src.features.skill_extractor import (
        extract_skills, extract_skills_by_category, analyze_skill_gap
    )

    # 1. Parse
    with st.spinner("Parsing resume…"):
        parsed = parse_resume(file_bytes, filename)

    # 2. Classify
    with st.spinner("Classifying resume…"):
        pipeline = _get_classifier()
        category = pipeline.predict([parsed["processed_text"]])[0]

    # 3. Skills
    with st.spinner("Extracting skills…"):
        resume_skills = extract_skills(parsed["raw_text"])
        skills_by_cat = extract_skills_by_category(parsed["raw_text"])

    # 4. Recommend
    with st.spinner("Fetching job recommendations…"):
        recommender = _get_recommender()
        recs = recommender.recommend(parsed["processed_text"], top_n=10)

    # 5. Skill gap vs top job
    if not recs.empty and "required_skills" in recs.columns:
        top_job_skills = [
            s.strip() for s in str(recs.iloc[0]["required_skills"]).split(",")
            if s.strip()
        ]
        gap = analyze_skill_gap(resume_skills, top_job_skills)
    else:
        gap = {
            "matched_skills": [], "missing_skills": [],
            "match_percentage": 0, "suggestions": []
        }

    # Persist everything permanently in session state
    st.session_state["resume_text"]         = parsed["raw_text"]
    st.session_state["processed_text"]      = parsed["processed_text"]
    st.session_state["predicted_category"]  = category
    st.session_state["recommendations"]     = recs
    st.session_state["skill_gap"]           = gap
    st.session_state["resume_skills"]       = resume_skills
    st.session_state["parsed_meta"]         = parsed
    st.session_state["skills_by_category"]  = skills_by_cat
    st.session_state["analysis_done"]       = True
    st.session_state["resume_filename"]     = filename


def _show_results():
    """Render stored analysis results from session state."""
    parsed        = st.session_state["parsed_meta"]
    category      = st.session_state["predicted_category"]
    resume_skills = st.session_state["resume_skills"]
    gap           = st.session_state["skill_gap"]
    skills_by_cat = st.session_state.get("skills_by_category", {})
    filename      = st.session_state.get("resume_filename", "resume")

    st.success(f"✅ Analysis ready for **{filename}**")

    # Contact info
    col1, col2, col3 = st.columns(3)
    col1.metric("👤 Name",  parsed["name"])
    col2.metric("📧 Email", parsed["email"] or "—")
    col3.metric("📞 Phone", parsed["phone"] or "—")

    with st.expander("📃 View extracted raw text"):
        st.text_area("Raw text", parsed["raw_text"], height=200, disabled=True)

    st.markdown("---")
    st.markdown("## 🎯 Analysis Results")

    r1, r2, r3 = st.columns(3)
    r1.success(f"**Predicted Category:** {category}")
    r2.info(f"**Skills Found:** {len(resume_skills)}")
    r3.warning(f"**Missing Skills (vs top job):** {len(gap['missing_skills'])}")

    match_pct = gap["match_percentage"]
    st.markdown(f"### 📊 Match Score vs Top Job: **{match_pct:.1f}%**")
    st.progress(int(min(match_pct, 100)))

    st.markdown("#### ✅ Skills Detected on Your Resume")
    if resume_skills:
        st.write(" · ".join(f"`{s}`" for s in resume_skills))
    else:
        st.write("No standard skills detected.")

    if skills_by_cat:
        st.markdown("#### 🗂 Skills by Category")
        cols = st.columns(2)
        for i, (cat, skills) in enumerate(skills_by_cat.items()):
            with cols[i % 2].expander(f"{cat} ({len(skills)})"):
                st.write(", ".join(skills))

    st.markdown("---")
    st.info(
        "Navigate to **💼 Recommended Jobs** or **🔍 Skill Gap Analysis** "
        "in the sidebar to explore further."
    )

    # Clear button
    if st.button("🗑️ Clear & Upload a New Resume"):
        for key in ("resume_text", "processed_text", "predicted_category",
                    "recommendations", "skill_gap", "resume_skills",
                    "parsed_meta", "skills_by_category",
                    "analysis_done", "resume_filename"):
            st.session_state[key] = None
        st.session_state["analysis_done"] = False
        st.rerun()


def render():
    st.title("📄 Upload Your Resume")
    st.markdown("---")

    models_dir = os.path.join(ROOT, "models")
    if not os.path.exists(os.path.join(models_dir, "resume_classifier.pkl")):
        st.warning("Models not found. Run `python train_all.py` first, then refresh.")
        return

    # If analysis already done, show stored results
    if st.session_state.get("analysis_done"):
        _show_results()
        return

    # Otherwise show uploader
    st.markdown("Upload a **PDF** or **DOCX** resume to begin analysis.")

    uploaded = st.file_uploader(
        "Choose your resume file",
        type=["pdf", "docx", "doc"],
        help="Supported formats: PDF, DOCX, DOC",
        key="resume_uploader",
    )

    if uploaded is None:
        st.info("Please upload a resume file to continue.")
        return

    # Show filename and analyse button
    st.markdown(f"📎 **File selected:** `{uploaded.name}`  ({uploaded.size:,} bytes)")

    if st.button("🔍 Analyse Resume", type="primary"):
        try:
            file_bytes = uploaded.read()
            _run_analysis(file_bytes, uploaded.name)
            st.rerun()   # re-render to show persistent results
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.exception(e)
