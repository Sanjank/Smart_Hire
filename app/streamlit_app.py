"""
SmartHire – Main Streamlit Application Entry Point
"""

import os
import sys

# Ensure project root is on the path
ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

import streamlit as st

st.set_page_config(
    page_title="SmartHire – Resume-to-Job Matching",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar navigation ──────────────────────────────────────────────────────────
PAGES = {
    "🏠 Home": "home",
    "📄 Upload Resume": "upload",
    "💼 Recommended Jobs": "jobs",
    "🔍 Skill Gap Analysis": "skills",
    "📊 Analytics Dashboard": "analytics",
    "ℹ️ About": "about",
}

st.sidebar.image(
    "https://img.icons8.com/fluency/96/resume.png", width=80
)
st.sidebar.title("SmartHire")
st.sidebar.markdown("*Resume-to-Job Matching & Career Guidance*")
st.sidebar.markdown("---")

selection = st.sidebar.radio("Navigate", list(PAGES.keys()))
page_key = PAGES[selection]

# ── Session state initialisation ───────────────────────────────────────────────
for key in ("resume_text", "processed_text", "predicted_category",
            "recommendations", "skill_gap", "resume_skills", "parsed_meta",
            "skills_by_category", "analysis_done", "resume_filename"):
    if key not in st.session_state:
        st.session_state[key] = None

# analysis_done defaults to False not None
if st.session_state["analysis_done"] is None:
    st.session_state["analysis_done"] = False

# ── Sidebar: show resume status if loaded ──────────────────────────────────────
if st.session_state.get("analysis_done"):
    st.sidebar.markdown("---")
    st.sidebar.success(
        f"✅ Resume loaded\n\n"
        f"**{st.session_state.get('resume_filename', 'resume')}**\n\n"
        f"Category: **{st.session_state.get('predicted_category', '—')}**"
    )

# ── Page routing ────────────────────────────────────────────────────────────────
if page_key == "home":
    from app._pages.page_home import render
    render()

elif page_key == "upload":
    from app._pages.page_upload import render
    render()

elif page_key == "jobs":
    from app._pages.page_jobs import render
    render()

elif page_key == "skills":
    from app._pages.page_skills import render
    render()

elif page_key == "analytics":
    from app._pages.page_analytics import render
    render()

elif page_key == "about":
    from app._pages.page_about import render
    render()

# ── Footer ──────────────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.caption("SmartHire v1.0 · Built with Streamlit")
