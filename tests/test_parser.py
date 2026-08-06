"""Unit tests for resume_parser module."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.parsing.resume_parser import (
    clean_text, tokenize_and_lemmatize, preprocess,
    extract_email, extract_phone, extract_name,
)


def test_clean_text_lowercase():
    assert clean_text("Hello World") == "hello world"


def test_clean_text_removes_url():
    result = clean_text("Visit https://example.com for more")
    assert "https" not in result
    assert "example" not in result


def test_clean_text_removes_email():
    result = clean_text("Contact john@example.com today")
    assert "@" not in result


def test_clean_text_removes_numbers():
    result = clean_text("I have 5 years experience")
    assert "5" not in result


def test_tokenize_removes_stopwords():
    tokens = tokenize_and_lemmatize("i am a software engineer")
    assert "i" not in tokens
    assert "am" not in tokens


def test_preprocess_returns_string():
    result = preprocess("Experienced Python developer with 5 years of experience.")
    assert isinstance(result, str)
    assert len(result) > 0


def test_extract_email():
    text = "Reach me at alice@example.com or call me"
    assert extract_email(text) == "alice@example.com"


def test_extract_email_none():
    assert extract_email("No email here") == ""


def test_extract_phone():
    text = "Call +1 555-123-4567 for details"
    assert extract_phone(text) != ""


def test_extract_name_first_line():
    text = "Alice Johnson\nSoftware Engineer\nalice@example.com"
    assert extract_name(text) == "Alice Johnson"
