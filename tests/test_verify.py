"""
tests/test_verify.py
Unit tests for Task 8 & 8B: claim verification (Local NLI & Gemini).
"""

import pytest
from unittest.mock import patch, MagicMock
from src.verify import verify_claim_local, verify_claim
from src.pipeline import verify_transcript_claims


def test_verify_claim_local_empty_evidence():
    res = verify_claim_local("The sky is blue.", [])
    assert res["verdict"] == "not enough info"
    assert res["confidence"] == 0.0
    assert "No evidence snippets" in res["rationale"]


def test_verify_claim_local_supported():
    mock_scores = {
        "The sky appears blue due to Rayleigh scattering.": {"entailment": 0.95, "contradiction": 0.02, "neutral": 0.03},
        "Blue light is scattered more than other wavelengths in Earth atmosphere.": {"entailment": 0.92, "contradiction": 0.01, "neutral": 0.07},
    }
    with patch("src.verify._nli_score", side_effect=lambda p, h: mock_scores.get(p, {"entailment": 0.90, "contradiction": 0.02, "neutral": 0.08})):
        evidence = [
            {"snippet_id": "s1", "title": "Rayleigh Scattering", "text": "The sky appears blue due to Rayleigh scattering."},
            {"snippet_id": "s2", "title": "Diffuse Sky Radiation", "text": "Blue light is scattered more than other wavelengths in Earth atmosphere."},
        ]
        res = verify_claim_local("The sky is blue.", evidence)
        assert res["verdict"] == "supported"
        assert res["confidence"] >= 0.70
        assert "s1" in res["evidence_ids"]
        assert "s2" in res["evidence_ids"]


def test_verify_claim_local_contradicted():
    mock_scores = {
        "Water boils at 100 degrees Celsius, not 50.": {"entailment": 0.01, "contradiction": 0.94, "neutral": 0.05},
        "Under 1 atmosphere pressure, water boiling point is 100 C.": {"entailment": 0.02, "contradiction": 0.91, "neutral": 0.07},
    }
    with patch("src.verify._nli_score", side_effect=lambda p, h: mock_scores.get(p, {"entailment": 0.01, "contradiction": 0.90, "neutral": 0.09})):
        evidence = [
            {"snippet_id": "s1", "title": "Boiling Point", "text": "Water boils at 100 degrees Celsius, not 50."},
            {"snippet_id": "s2", "title": "Thermodynamics of Water", "text": "Under 1 atmosphere pressure, water boiling point is 100 C."},
        ]
        res = verify_claim_local("Water boils at 50 degrees Celsius.", evidence)
        assert res["verdict"] == "contradicted"
        assert res["confidence"] >= 0.70
        assert "s1" in res["evidence_ids"]
        assert "s2" in res["evidence_ids"]


def test_verify_claim_local_single_source_returns_not_enough_info():
    # Task 8C rule: only 1 source entails -> not enough info
    with patch("src.verify._nli_score", return_value={"entailment": 0.95, "contradiction": 0.02, "neutral": 0.03}):
        evidence = [{"snippet_id": "s1", "title": "Source 1", "text": "Single strong proof."}]
        res = verify_claim_local("Some claim", evidence)
        assert res["verdict"] == "not enough info"
        assert "Only 1 source entails" in res["rationale"]


def test_verify_claim_local_conflicting_sources_returns_not_enough_info():
    # Task 8C rule: conflict -> not enough info
    mock_scores = {
        "Proof A": {"entailment": 0.95, "contradiction": 0.01, "neutral": 0.04},
        "Proof B": {"entailment": 0.01, "contradiction": 0.95, "neutral": 0.04},
    }
    with patch("src.verify._nli_score", side_effect=lambda p, h: mock_scores.get(p, {"entailment": 0.5, "contradiction": 0.5, "neutral": 0.0})):
        evidence = [
            {"snippet_id": "s1", "title": "Source A", "text": "Proof A"},
            {"snippet_id": "s2", "title": "Source B", "text": "Proof B"},
        ]
        res = verify_claim_local("Controversial claim", evidence)
        assert res["verdict"] == "not enough info"
        assert "Conflicting evidence" in res["rationale"]


def test_verify_claim_local_neutral():
    with patch("src.verify._nli_score", return_value={"entailment": 0.20, "contradiction": 0.15, "neutral": 0.65}):
        evidence = [{"snippet_id": "s3", "text": "Some general facts about chemistry and molecules."}]
        res = verify_claim_local("Water boils at 100 degrees Celsius.", evidence)
        assert res["verdict"] == "not enough info"


def test_verify_claim_gemini_no_key():
    # When GEMINI_API_KEY is not set or empty, must not crash and return clear notice
    res = verify_claim("Some claim", [{"snippet_id": "s1", "text": "Some text"}], api_key="")
    assert res["verdict"] == "not enough info"
    assert res["confidence"] == 0.0
    assert "error" in res
    assert "not configured" in res["rationale"].lower()


def test_verify_claim_gemini_malformed_json():
    # If Gemini returns invalid JSON, must not crash and return error structure
    with patch("src.llm.get_gemini_api_key", return_value="fake_test_key"):
        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_resp = MagicMock()
            mock_resp.text = "This is not valid JSON at all!"
            mock_client.models.generate_content.return_value = mock_resp
            mock_client_cls.return_value = mock_client

            res = verify_claim("Some claim", [{"snippet_id": "s1", "text": "Some text"}], api_key="fake_key")
            assert res["verdict"] == "not enough info"
            assert "error" in res


def test_verify_transcript_claims_helper():
    # Test pipeline helper refactoring directly from transcript string
    with patch("src.claims.extract_claims", return_value=[{"claim": "Water boils at 100C", "type": "science", "search_query": "Water boils at 100C"}]):
        with patch("src.evidence.collect_evidence", return_value=[{"snippet_id": "s1", "text": "Water boils at 100C", "source": "Wikipedia", "url": "http://wiki"}]):
            with patch("src.verify.verify_claim_local", return_value={"verdict": "supported", "confidence": 0.95, "rationale": "Entailed", "evidence_ids": ["s1"]}):
                res = verify_transcript_claims("Water boils at 100C", verifier_mode="local")
                assert len(res["claims"]) == 1
                assert len(res["claims_verification"]) == 1
                assert res["claims_verification"][0]["verification"]["verdict"] == "supported"


def test_verify_transcript_claims_opinion_empty():
    # Transcript with opinions produces 0 claims
    res = verify_transcript_claims("This movie is amazing and you should definitely watch it.", verifier_mode="local")
    assert res["claims"] == []
    assert res["claims_verification"] == []
