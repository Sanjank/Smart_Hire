"""
Resume Parser – extracts raw text from PDF and DOCX files,
then applies NLP pre-processing.
"""

import re
import io
import nltk
import string
from pathlib import Path

# Download required NLTK data on first import
for _pkg in ("stopwords", "punkt", "punkt_tab", "wordnet"):
    try:
        nltk.data.find(f"tokenizers/{_pkg}" if _pkg.startswith("punkt") else f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


# ── Raw text extraction ─────────────────────────────────────────────────────────

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF given its raw bytes."""
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    except Exception as exc:
        raise ValueError(f"PDF extraction failed: {exc}") from exc


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from a DOCX given its raw bytes."""
    try:
        from docx import Document
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join(para.text for para in doc.paragraphs)
    except Exception as exc:
        raise ValueError(f"DOCX extraction failed: {exc}") from exc


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Route to correct extractor based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_bytes)
    if ext in (".docx", ".doc"):
        return extract_text_from_docx(file_bytes)
    raise ValueError(f"Unsupported file type: {ext}. Use PDF or DOCX.")


# ── NLP pre-processing ──────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Lowercase, remove URLs, emails, numbers, punctuation."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_and_lemmatize(text: str) -> list[str]:
    """Tokenize, remove stopwords, and lemmatize."""
    tokens = word_tokenize(text)
    return [
        LEMMATIZER.lemmatize(t)
        for t in tokens
        if t.isalpha() and t not in STOPWORDS and len(t) > 2
    ]


def preprocess(text: str) -> str:
    """Full pipeline: clean → tokenize → lemmatize → rejoin."""
    cleaned = clean_text(text)
    tokens = tokenize_and_lemmatize(cleaned)
    return " ".join(tokens)


# ── Contact / metadata extraction ──────────────────────────────────────────────

def extract_email(text: str) -> str:
    match = re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", text, re.IGNORECASE)
    return match.group(0) if match else ""


def extract_phone(text: str) -> str:
    match = re.search(
        r"(\+?\d[\d\s\-().]{7,}\d)", text
    )
    return match.group(0).strip() if match else ""


def extract_name(text: str) -> str:
    """Heuristic: first non-empty line is usually the candidate's name."""
    for line in text.splitlines():
        line = line.strip()
        if line and len(line.split()) <= 5:
            return line
    return "Unknown"


def parse_resume(file_bytes: bytes, filename: str) -> dict:
    """
    Full parse pipeline.

    Returns
    -------
    dict with keys: raw_text, processed_text, name, email, phone
    """
    raw = extract_text(file_bytes, filename)
    return {
        "raw_text": raw,
        "processed_text": preprocess(raw),
        "name": extract_name(raw),
        "email": extract_email(raw),
        "phone": extract_phone(raw),
    }
