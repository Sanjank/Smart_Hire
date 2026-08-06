"""Unit tests for skill_extractor module."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.features.skill_extractor import (
    extract_skills, extract_skills_by_category,
    analyze_skill_gap, compute_fit_score,
)


def test_extract_skills_basic():
    text = "Experienced in python, machine learning, and sql."
    skills = extract_skills(text)
    assert "python" in skills
    assert "machine learning" in skills
    assert "sql" in skills


def test_extract_skills_case_insensitive():
    text = "Proficient in PYTHON and TensorFlow."
    skills = extract_skills(text)
    assert "python" in skills
    assert "tensorflow" in skills


def test_extract_skills_returns_list():
    result = extract_skills("java developer")
    assert isinstance(result, list)


def test_extract_skills_by_category():
    text = "Python developer with docker and kubernetes experience."
    by_cat = extract_skills_by_category(text)
    assert isinstance(by_cat, dict)
    # At least one category should match
    assert len(by_cat) > 0


def test_analyze_skill_gap_all_present():
    resume_skills = ["python", "sql", "pandas"]
    job_skills = ["python", "sql"]
    gap = analyze_skill_gap(resume_skills, job_skills)
    assert gap["match_percentage"] == 100.0
    assert gap["missing_skills"] == []


def test_analyze_skill_gap_partial():
    resume_skills = ["python"]
    job_skills = ["python", "sql", "docker"]
    gap = analyze_skill_gap(resume_skills, job_skills)
    assert "sql" in gap["missing_skills"]
    assert "docker" in gap["missing_skills"]
    assert gap["match_percentage"] < 100.0


def test_analyze_skill_gap_empty_job():
    gap = analyze_skill_gap(["python"], [])
    assert gap["match_percentage"] == 0.0


def test_compute_fit_score_non_negative():
    score = compute_fit_score(
        "python machine learning data analysis",
        "looking for python developer with machine learning experience"
    )
    assert 0 <= score <= 100
