"""Setup script for SmartHire package."""
from setuptools import setup, find_packages

setup(
    name="smarthire",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "streamlit>=1.35.0",
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "scikit-learn>=1.5.0",
        "nltk>=3.8.0",
        "matplotlib>=3.9.0",
        "seaborn>=0.13.0",
        "joblib>=1.4.0",
        "xgboost>=2.0.0",
        "PyPDF2>=3.0.0",
        "python-docx>=1.1.0",
        "plotly>=5.22.0",
        "wordcloud>=1.9.0",
    ],
    python_requires=">=3.10",
)
