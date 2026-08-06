"""
Generate synthetic dataset for SmartHire training.
Produces resume_dataset.csv and jobs_dataset.csv in data/
"""

import pandas as pd
import numpy as np
import random
import os

random.seed(42)
np.random.seed(42)

# ── Job categories and their skill sets ────────────────────────────────────────
CATEGORIES = {
    "Data Science": [
        "python", "machine learning", "deep learning", "tensorflow", "keras",
        "pandas", "numpy", "scikit-learn", "statistics", "data analysis",
        "sql", "visualization", "matplotlib", "seaborn", "nlp",
        "feature engineering", "model deployment", "jupyter", "spark", "hadoop"
    ],
    "Web Development": [
        "html", "css", "javascript", "react", "nodejs", "angular", "vue",
        "typescript", "rest api", "graphql", "mongodb", "postgresql",
        "docker", "git", "agile", "bootstrap", "webpack", "redux",
        "express", "django"
    ],
    "Android Development": [
        "java", "kotlin", "android sdk", "xml", "firebase", "retrofit",
        "room database", "mvvm", "jetpack compose", "gradle", "rest api",
        "material design", "git", "unit testing", "rxjava", "coroutines",
        "navigation component", "viewmodel", "livedata", "android studio"
    ],
    "iOS Development": [
        "swift", "objective-c", "xcode", "uikit", "swiftui", "core data",
        "alamofire", "combine", "mvvm", "rest api", "git", "cocoapods",
        "instruments", "push notifications", "app store", "arkit",
        "coreml", "storyboard", "auto layout", "unit testing"
    ],
    "DevOps": [
        "docker", "kubernetes", "jenkins", "ci/cd", "aws", "azure",
        "terraform", "ansible", "linux", "bash scripting", "git",
        "monitoring", "prometheus", "grafana", "nginx", "helm",
        "microservices", "cloud computing", "security", "networking"
    ],
    "Machine Learning": [
        "python", "scikit-learn", "tensorflow", "pytorch", "deep learning",
        "nlp", "computer vision", "reinforcement learning", "statistics",
        "mathematics", "feature engineering", "model optimization",
        "xgboost", "lightgbm", "neural networks", "transformers",
        "huggingface", "mlflow", "kubeflow", "data pipelines"
    ],
    "Cybersecurity": [
        "penetration testing", "network security", "ethical hacking",
        "vulnerability assessment", "linux", "python", "firewalls",
        "siem", "incident response", "cryptography", "nmap", "wireshark",
        "metasploit", "owasp", "forensics", "compliance", "risk management",
        "cloud security", "identity management", "threat intelligence"
    ],
    "Database Administration": [
        "sql", "mysql", "postgresql", "oracle", "mongodb", "redis",
        "database design", "performance tuning", "backup recovery",
        "replication", "sharding", "indexing", "stored procedures",
        "data modeling", "etl", "nosql", "cassandra", "elasticsearch",
        "data warehousing", "linux"
    ],
    "Business Analyst": [
        "requirements gathering", "business analysis", "sql", "excel",
        "tableau", "power bi", "stakeholder management", "agile",
        "scrum", "process mapping", "documentation", "data analysis",
        "financial modeling", "project management", "communication",
        "problem solving", "uml", "jira", "visio", "reporting"
    ],
    "UI/UX Designer": [
        "figma", "adobe xd", "sketch", "user research", "wireframing",
        "prototyping", "usability testing", "information architecture",
        "visual design", "interaction design", "html", "css",
        "accessibility", "design systems", "typography", "color theory",
        "adobe photoshop", "illustrator", "motion design", "responsive design"
    ],
}

JOB_TITLES = {
    "Data Science": [
        "Data Scientist", "Senior Data Scientist", "Data Analyst",
        "Research Scientist", "Applied Scientist", "Data Engineer"
    ],
    "Web Development": [
        "Full Stack Developer", "Frontend Developer", "Backend Developer",
        "Web Developer", "Software Engineer", "JavaScript Developer"
    ],
    "Android Development": [
        "Android Developer", "Mobile Developer", "Senior Android Engineer",
        "Android Software Engineer", "Mobile App Developer"
    ],
    "iOS Development": [
        "iOS Developer", "Swift Developer", "Mobile Developer",
        "Senior iOS Engineer", "iOS Software Engineer"
    ],
    "DevOps": [
        "DevOps Engineer", "Site Reliability Engineer", "Cloud Engineer",
        "Infrastructure Engineer", "Platform Engineer", "DevSecOps Engineer"
    ],
    "Machine Learning": [
        "ML Engineer", "Machine Learning Engineer", "AI Engineer",
        "Deep Learning Engineer", "NLP Engineer", "Computer Vision Engineer"
    ],
    "Cybersecurity": [
        "Security Engineer", "Penetration Tester", "Security Analyst",
        "SOC Analyst", "Information Security Officer", "Ethical Hacker"
    ],
    "Database Administration": [
        "Database Administrator", "DBA", "Database Engineer",
        "Data Architect", "Database Developer", "SQL Developer"
    ],
    "Business Analyst": [
        "Business Analyst", "Senior Business Analyst", "Product Analyst",
        "Systems Analyst", "Functional Consultant", "Requirements Analyst"
    ],
    "UI/UX Designer": [
        "UX Designer", "UI Designer", "Product Designer",
        "Interaction Designer", "UX Researcher", "Visual Designer"
    ],
}

COMPANIES = [
    "TechCorp", "InnovateSoft", "DataDriven Inc", "CloudSystems",
    "NextGen Technologies", "DigitalEdge", "ByteWave", "CodeFactory",
    "AlgoMinds", "PlatformPro", "DevStudio", "NetSpark",
    "SmartSystems", "CoreTech", "InfoBridge", "ZenithSoft"
]

EXPERIENCE_LEVELS = ["0-1 years", "1-3 years", "3-5 years", "5-8 years", "8+ years"]
EDUCATION = ["Bachelor's", "Master's", "PhD", "Diploma", "Associate's"]


def make_resume_text(category: str, num_skills: int = 12) -> str:
    skills = CATEGORIES[category]
    chosen = random.sample(skills, min(num_skills, len(skills)))
    intro = (
        f"Experienced professional in {category} with a strong background in "
        f"{', '.join(chosen[:3])}. "
    )
    exp_years = random.randint(1, 10)
    exp_text = (
        f"Worked for {exp_years} years in various roles involving {chosen[3]} "
        f"and {chosen[4]}. "
    )
    skills_text = f"Technical skills include: {', '.join(chosen)}. "
    edu = random.choice(EDUCATION)
    edu_text = f"Holds a {edu} degree in Computer Science or related field."
    return intro + exp_text + skills_text + edu_text


def make_job_description(category: str, title: str) -> str:
    skills = CATEGORIES[category]
    required = random.sample(skills, min(10, len(skills)))
    nice_to_have = random.sample(skills, min(5, len(skills)))
    exp = random.choice(EXPERIENCE_LEVELS)
    edu = random.choice(EDUCATION)
    return (
        f"We are looking for a {title} to join our team. "
        f"The ideal candidate has {exp} of experience. "
        f"Required skills: {', '.join(required)}. "
        f"Nice to have: {', '.join(nice_to_have)}. "
        f"Education: {edu} in Computer Science or related field. "
        f"You will work on {category} projects and collaborate with cross-functional teams."
    )


def generate_resume_dataset(n: int = 1000) -> pd.DataFrame:
    records = []
    categories = list(CATEGORIES.keys())
    for _ in range(n):
        cat = random.choice(categories)
        text = make_resume_text(cat, num_skills=random.randint(8, 16))
        records.append({"resume_text": text, "category": cat})
    return pd.DataFrame(records)


def generate_jobs_dataset(n: int = 500) -> pd.DataFrame:
    records = []
    for _ in range(n):
        cat = random.choice(list(CATEGORIES.keys()))
        title = random.choice(JOB_TITLES[cat])
        company = random.choice(COMPANIES)
        desc = make_job_description(cat, title)
        salary_low = random.randint(40, 120) * 1000
        salary_high = salary_low + random.randint(10, 40) * 1000
        records.append({
            "job_id": len(records) + 1,
            "title": title,
            "company": company,
            "category": cat,
            "description": desc,
            "required_skills": ", ".join(random.sample(CATEGORIES[cat], 8)),
            "experience_required": random.choice(EXPERIENCE_LEVELS),
            "education_required": random.choice(EDUCATION),
            "salary_range": f"${salary_low:,} - ${salary_high:,}",
            "location": random.choice([
                "Remote", "New York", "San Francisco", "Austin",
                "Seattle", "Boston", "Chicago", "Los Angeles"
            ]),
        })
    return pd.DataFrame(records)


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data")
    os.makedirs(out_dir, exist_ok=True)

    print("Generating resume dataset (1000 samples)...")
    resumes = generate_resume_dataset(1000)
    resumes.to_csv(os.path.join(out_dir, "resume_dataset.csv"), index=False)
    print(f"  Saved resume_dataset.csv  ({len(resumes)} rows)")

    print("Generating jobs dataset (500 samples)...")
    jobs = generate_jobs_dataset(500)
    jobs.to_csv(os.path.join(out_dir, "jobs_dataset.csv"), index=False)
    print(f"  Saved jobs_dataset.csv  ({len(jobs)} rows)")

    print("Done.")
