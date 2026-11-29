"""
tests/test_claims.py
Unit tests for claim extraction (heuristic fallback and mocked Gemini).
"""

from unittest.mock import patch, MagicMock
from src.claims import extract_claims


def test_extract_claims_heuristic_factual():
    transcript = "Humans use only ten percent of their brain. Water boils at one hundred degrees Celsius at sea level."
    claims = extract_claims(transcript, screen_lines=[], api_key="")
    assert len(claims) >= 1
    claim_texts = [c["claim"] for c in claims]
    assert any("percent" in c.lower() for c in claim_texts)
    assert any("degrees" in c.lower() or "boils" in c.lower() for c in claim_texts)


def test_extract_claims_heuristic_ignores_opinions_and_greetings():
    transcript = "Hi everyone, welcome! This movie is amazing and you should definitely watch it. What do you think?"
    claims = extract_claims(transcript, screen_lines=[], api_key="")
    assert claims == []


def test_extract_claims_heuristic_limits_to_five():
    transcript = (
        "Item 1 is proven. "
        "Item 2 causes results. "
        "Item 3 reduces errors. "
        "Item 4 founded in 1990. "
        "Item 5 study shows 50 percent. "
        "Item 6 also has 60 percent. "
        "Item 7 has 70 percent."
    )
    claims = extract_claims(transcript, screen_lines=[], api_key="")
    assert len(claims) <= 5


def test_extract_claims_gemini_mocked():
    with patch("src.llm.get_gemini_api_key", return_value="valid_key"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_resp = MagicMock()
            mock_resp.text = '[{"claim": "The earth orbits the sun.", "type": "science", "search_query": "earth orbits sun"}]'
            mock_client.models.generate_content.return_value = mock_resp
            mock_client_cls.return_value = mock_client

            claims = extract_claims("Spoken text", screen_lines=[], api_key="valid_key")
            assert len(claims) == 1
            assert claims[0]["claim"] == "The earth orbits the sun."
            assert claims[0]["type"] == "science"
