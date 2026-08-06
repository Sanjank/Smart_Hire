"""
Skill Extractor – identifies skills present in a resume text
and computes the skill gap against a target job's requirements.
"""

from __future__ import annotations
import re
from typing import List, Dict

# ── Master skill taxonomy ───────────────────────────────────────────────────────
SKILL_TAXONOMY: Dict[str, List[str]] = {
    "Programming Languages": [
        "python", "java", "javascript", "typescript", "c++", "c#", "go",
        "rust", "swift", "kotlin", "scala", "r", "matlab", "php", "ruby",
        "dart", "bash", "shell scripting", "perl", "objective-c",
    ],
    "Web Technologies": [
        "html", "css", "react", "angular", "vue", "nodejs", "express",
        "django", "flask", "fastapi", "graphql", "rest api", "bootstrap",
        "webpack", "redux", "next.js", "nuxt.js", "tailwind css", "sass",
    ],
    "Data & ML": [
        "machine learning", "deep learning", "nlp", "computer vision",
        "tensorflow", "pytorch", "keras", "scikit-learn", "xgboost",
        "lightgbm", "pandas", "numpy", "scipy", "statistics",
        "feature engineering", "model deployment", "mlflow", "kubeflow",
        "huggingface", "transformers", "reinforcement learning",
        "time series", "data analysis", "data visualization",
    ],
    "Databases": [
        "sql", "mysql", "postgresql", "mongodb", "redis", "oracle",
        "sqlite", "cassandra", "elasticsearch", "dynamodb", "firebase",
        "neo4j", "data warehousing", "etl", "nosql",
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "docker", "kubernetes", "terraform",
        "ansible", "jenkins", "ci/cd", "git", "linux", "nginx",
        "prometheus", "grafana", "helm", "microservices", "serverless",
        "cloud computing", "devops", "sre",
    ],
    "Mobile": [
        "android sdk", "ios", "react native", "flutter", "jetpack compose",
        "swiftui", "firebase", "room database", "retrofit", "mvvm",
        "xcode", "android studio", "cocoapods", "coroutines",
    ],
    "Security": [
        "penetration testing", "network security", "ethical hacking",
        "vulnerability assessment", "cryptography", "siem", "owasp",
        "metasploit", "wireshark", "nmap", "forensics", "compliance",
        "threat intelligence", "cloud security", "identity management",
    ],
    "Tools & Practices": [
        "agile", "scrum", "jira", "git", "github", "gitlab",
        "jupyter", "tableau", "power bi", "excel", "figma",
        "adobe xd", "sketch", "postman", "swagger",
    ],
}

ALL_SKILLS: List[str] = [s for skills in SKILL_TAXONOMY.values() for s in skills]


# ── Helpers ─────────────────────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    return text.lower().strip()


def extract_skills(text: str) -> List[str]:
    """Return list of skills found in *text* (case-insensitive, multi-word safe)."""
    text_norm = _normalize(text)
    found = []
    for skill in ALL_SKILLS:
        # Use word boundary matching; replace spaces with flexible whitespace
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_norm):
            found.append(skill)
    return sorted(set(found))


def extract_skills_by_category(text: str) -> Dict[str, List[str]]:
    """Return skills grouped by taxonomy category."""
    found: Dict[str, List[str]] = {}
    text_norm = _normalize(text)
    for category, skills in SKILL_TAXONOMY.items():
        matched = []
        for skill in skills:
            pattern = r"\b" + re.escape(skill) + r"\b"
            if re.search(pattern, text_norm):
                matched.append(skill)
        if matched:
            found[category] = matched
    return found


# ── Skill Gap Analysis ──────────────────────────────────────────────────────────

LEARNING_RESOURCES: Dict[str, str] = {
    "machine learning": "https://www.coursera.org/learn/machine-learning",
    "deep learning": "https://www.deeplearning.ai/",
    "python": "https://docs.python.org/3/tutorial/",
    "tensorflow": "https://www.tensorflow.org/learn",
    "pytorch": "https://pytorch.org/tutorials/",
    "docker": "https://docs.docker.com/get-started/",
    "kubernetes": "https://kubernetes.io/docs/tutorials/",
    "aws": "https://aws.amazon.com/training/",
    "sql": "https://www.w3schools.com/sql/",
    "react": "https://react.dev/learn",
    "javascript": "https://developer.mozilla.org/en-US/docs/Web/JavaScript",
    "git": "https://git-scm.com/doc",
    "linux": "https://linuxjourney.com/",
    "nlp": "https://www.nltk.org/book/",
    "scikit-learn": "https://scikit-learn.org/stable/tutorial/",
}

DEFAULT_RESOURCE = "https://www.google.com/search?q=learn+"


def analyze_skill_gap(resume_skills: List[str], job_required_skills: List[str]) -> dict:
    """
    Compare resume skills to job requirements.

    Returns
    -------
    dict:
        matched_skills, missing_skills, match_percentage, suggestions
    """
    resume_set = set(s.lower() for s in resume_skills)
    required_set = set(s.lower() for s in job_required_skills)

    matched = sorted(resume_set & required_set)
    missing = sorted(required_set - resume_set)

    match_pct = (len(matched) / len(required_set) * 100) if required_set else 0.0

    suggestions = []
    for skill in missing:
        url = LEARNING_RESOURCES.get(skill, DEFAULT_RESOURCE + skill.replace(" ", "+"))
        suggestions.append({"skill": skill, "resource": url})

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "match_percentage": round(match_pct, 2),
        "suggestions": suggestions,
    }


def compute_fit_score(resume_text: str, job_description: str) -> float:
    """
    Quick heuristic fit score based on skill overlap.
    Returns a value in [0, 100].
    """
    r_skills = set(extract_skills(resume_text))
    j_skills = set(extract_skills(job_description))
    if not j_skills:
        return 0.0
    overlap = r_skills & j_skills
    return round(len(overlap) / len(j_skills) * 100, 2)
