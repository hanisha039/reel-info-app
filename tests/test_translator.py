"""
tests/test_translator.py
Unit tests for on-screen text translation module (src/translator.py).
Ensures safe offline fallbacks and proper translation data structuring.
"""

from unittest.mock import patch, MagicMock
import pytest

from src.translator import translate_text, translate_lines, translate_ocr_data


def test_translate_text_empty_and_same_lang():
    """Verify empty string and same source/target return immediately without API call."""
    assert translate_text("") == ""
    assert translate_text("   ") == ""
    assert translate_text("Hello", target_lang="en", source_lang="en") == "Hello"


def test_translate_text_successful_mock():
    """Verify parsing of translation response."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = [[["Bonjour", "Hello", None, None]]]

    with patch("requests.get", return_value=mock_resp):
        translated = translate_text("Hello", target_lang="fr")
        assert translated == "Bonjour"


def test_translate_text_failure_fallback_to_original():
    """Verify network error or timeout returns original text safely."""
    with patch("requests.get", side_effect=Exception("Connection timed out")):
        result = translate_text("Sample Text", target_lang="hi")
        assert result == "Sample Text"


def test_translate_lines():
    """Verify batch translation of on-screen text lines."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = [[["Texto Traducido", "Original Text", None, None]]]

    with patch("requests.get", return_value=mock_resp):
        lines = ["Original Text"]
        results = translate_lines(lines, target_lang="es")
        assert len(results) == 1
        assert results[0]["original"] == "Original Text"
        assert results[0]["translated"] == "Texto Traducido"


def test_translate_ocr_data():
    """Verify enrichment of OCR results dictionary with translated lines."""
    fake_ocr = {
        "lines": ["EPISODE 1 IS FREE", "FOLLOW FOR MORE"],
        "hits": [{"time": 1.0, "text": "EPISODE 1 IS FREE", "confidence": 0.9}],
    }

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = [[["एपिसोड 1 मुफ़्त है", "EPISODE 1 IS FREE", None, None]]]

    with patch("requests.get", return_value=mock_resp):
        enriched = translate_ocr_data(fake_ocr, target_lang="hi")
        assert enriched["target_language"] == "hi"
        assert "translated_lines" in enriched
        assert len(enriched["translated_lines"]) == 2
        assert enriched["translated_lines"][0]["original"] == "EPISODE 1 IS FREE"
        assert enriched["translated_lines"][0]["translated"] == "एपिसोड 1 मुफ़्त है"
