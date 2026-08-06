"""Recommended Jobs page."""
import streamlit as st
import os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, ROOT)


def render():
    st.title("💼 Recommended Jobs")
    st.markdown("---")

    recs = st.session_state.get("recommendations")
    category = st.session_state.get("predicted_category")
    resume_text = st.session_state.get("resume_text")

    if recs is None or (isinstance(recs, pd.DataFrame) and recs.empty):
        st.warning("No recommendations yet. Please upload and analyse a resume first.")
        return

    st.markdown(f"### Showing top matches for predicted category: **{category}**")
    st.markdown(f"*{len(recs)} jobs ranked by cosine similarity to your resume.*")
    st.markdown("---")

    # Top-K slider
    top_k = st.slider("Show top N jobs", min_value=1, max_value=len(recs), value=10)
    show_df = recs.head(top_k)

    # ── Match score bar chart ────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, max(4, top_k * 0.45)))
    titles = (show_df["title"] + " @ " + show_df["company"]).tolist()
    scores = show_df["match_score"].tolist()
    colors = ["#2ecc71" if s >= 60 else "#f39c12" if s >= 40 else "#e74c3c" for s in scores]
    bars = ax.barh(titles[::-1], scores[::-1], color=colors[::-1])
    ax.set_xlabel("Match Score (%)")
    ax.set_title("Job Match Scores")
    ax.set_xlim(0, 100)
    for bar, score in zip(bars, scores[::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{score:.1f}%", va="center", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # ── Job cards ────────────────────────────────────────────────────────────────
    for _, row in show_df.iterrows():
        score = row.get("match_score", 0)
        badge = "🟢" if score >= 60 else "🟡" if score >= 40 else "🔴"

        with st.expander(f"{badge} **{row['title']}** at **{row['company']}**  —  {score:.1f}% match"):
            c1, c2, c3 = st.columns(3)
            c1.markdown(f"**Category:** {row.get('category', '—')}")
            c2.markdown(f"**Location:** {row.get('location', '—')}")
            c3.markdown(f"**Salary:** {row.get('salary_range', '—')}")

            c4, c5 = st.columns(2)
            c4.markdown(f"**Experience:** {row.get('experience_required', '—')}")
            c5.markdown(f"**Education:** {row.get('education_required', '—')}")

            st.markdown("**Required Skills:**")
            skills_str = str(row.get("required_skills", ""))
            if skills_str and skills_str != "nan":
                skills = [s.strip() for s in skills_str.split(",")]
                st.write(" · ".join(f"`{s}`" for s in skills))

            st.markdown("**Job Description:**")
            st.write(row.get("description", "—"))

            # Fit score for this specific job
            if resume_text:
                try:
                    from src.models.fit_predictor import predict_fit_score
                    fit = predict_fit_score(resume_text, str(row.get("description", "")))
                    st.metric("🎯 Fit Score (ML)", f"{fit:.1f}%")
                    st.progress(int(min(fit, 100)))
                except Exception:
                    pass

    # ── Download recommendations ─────────────────────────────────────────────────
    st.markdown("---")
    csv = show_df.to_csv(index=False)
    st.download_button(
        label="⬇️ Download Recommendations as CSV",
        data=csv,
        file_name="smarthire_recommendations.csv",
        mime="text/csv",
    )
