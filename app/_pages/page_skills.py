"""Skill Gap Analysis page."""
import streamlit as st
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, ROOT)


def render():
    st.title("🔍 Skill Gap Analysis")
    st.markdown("---")

    gap = st.session_state.get("skill_gap")
    resume_skills = st.session_state.get("resume_skills")
    category = st.session_state.get("predicted_category")
    recs = st.session_state.get("recommendations")

    if gap is None:
        st.warning("No analysis available. Please upload and analyse a resume first.")
        return

    # ── Summary metrics ──────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    col1.metric("✅ Skills You Have", len(resume_skills or []))
    col2.metric("❌ Skills You're Missing", len(gap["missing_skills"]))
    col3.metric("📊 Match %", f"{gap['match_percentage']:.1f}%")

    st.markdown(f"*Skill gap computed against the **top recommended job** for category: **{category}**.*")
    st.markdown("---")

    # ── Re-analyse against a selected job ───────────────────────────────────────
    if recs is not None and not recs.empty and "title" in recs.columns:
        st.markdown("### 🎯 Analyse Against a Specific Job")
        job_labels = [
            f"{row['title']} @ {row['company']} ({row.get('match_score', 0):.1f}%)"
            for _, row in recs.iterrows()
        ]
        selected = st.selectbox("Select a job to compare", job_labels)
        selected_idx = job_labels.index(selected)
        selected_job = recs.iloc[selected_idx]

        if st.button("Re-run Gap Analysis"):
            from src.features.skill_extractor import (
                extract_skills, analyze_skill_gap
            )
            job_skills = [
                s.strip() for s in str(selected_job.get("required_skills", "")).split(",")
                if s.strip()
            ]
            gap = analyze_skill_gap(resume_skills or [], job_skills)
            st.session_state["skill_gap"] = gap

        st.markdown("---")

    # ── Match vs gap donut chart ─────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matched = gap["matched_skills"]
    missing = gap["missing_skills"]
    match_pct = gap["match_percentage"]

    if matched or missing:
        col_a, col_b = st.columns(2)

        with col_a:
            fig, ax = plt.subplots(figsize=(5, 5))
            values = [len(matched), len(missing)]
            labels = [f"Present\n({len(matched)})", f"Missing\n({len(missing)})"]
            colors = ["#2ecc71", "#e74c3c"]
            wedges, texts, autotexts = ax.pie(
                values, labels=labels, colors=colors,
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 2},
            )
            ax.set_title("Skill Coverage")
            st.pyplot(fig)
            plt.close()

        with col_b:
            fig2, ax2 = plt.subplots(figsize=(5, 5))
            ax2.barh(["Match Score"], [match_pct], color="#3498db", height=0.4)
            ax2.barh(["Match Score"], [100 - match_pct], left=[match_pct],
                     color="#ecf0f1", height=0.4)
            ax2.set_xlim(0, 100)
            ax2.set_xlabel("Percentage")
            ax2.set_title(f"Overall Match: {match_pct:.1f}%")
            ax2.text(match_pct / 2, 0, f"{match_pct:.1f}%", ha="center", va="center",
                     fontweight="bold", color="white", fontsize=14)
            st.pyplot(fig2)
            plt.close()

    # ── Matched skills ───────────────────────────────────────────────────────────
    st.markdown("### ✅ Skills You Already Have")
    if matched:
        cols = st.columns(4)
        for i, skill in enumerate(matched):
            cols[i % 4].success(f"✓ {skill}")
    else:
        st.write("No matching skills found.")

    # ── Missing skills + learning resources ─────────────────────────────────────
    st.markdown("### ❌ Skills to Acquire")
    if missing:
        for suggestion in gap["suggestions"]:
            with st.expander(f"📚 Learn: **{suggestion['skill'].title()}**"):
                st.markdown(
                    f"Recommended resource: [{suggestion['resource']}]({suggestion['resource']})"
                )
    else:
        st.success("🎉 You have all the required skills for this job!")

    # ── Career Guidance ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🗺️ Career Guidance")

    if match_pct >= 80:
        st.success(
            "**Excellent match!** You are well-qualified for this role. "
            "Focus on tailoring your resume to highlight relevant experience and apply confidently."
        )
    elif match_pct >= 50:
        st.info(
            f"**Good potential.** You have {len(matched)} of the required skills. "
            f"Bridge the gap by learning: {', '.join(missing[:5]) if missing else 'nothing specific'}. "
            "Aim for 3–6 months of focused upskilling."
        )
    else:
        st.warning(
            f"**Skill gap is significant.** Consider taking courses or building projects in: "
            f"{', '.join(missing[:8]) if missing else 'the required technologies'}. "
            "A structured 6–12 month learning plan is recommended."
        )

    # Priority learning roadmap
    if missing:
        st.markdown("#### 🗓️ Suggested Learning Roadmap")
        priority = missing[:6]
        for i, skill in enumerate(priority, 1):
            st.markdown(f"{i}. **{skill.title()}** — allocate ~{2 + i} weeks")
