"""
tests/test_ask.py
Mocked unit tests for Task C (src/ask.py and pipeline.ask_assistant):
- Answer with sources (mocked Gemini + video context)
- Question outside available data ('I could not find that...')
- No-key fallback (top 3 passages + sources + Gemini key note)
- API error / 429 handling with friendly message
- Health/medical/legal disclaimer
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.ask import ADVICE_DISCLAIMER, NOT_FOUND_MSG, answer_question
from src.pipeline import ask_assistant


SAMPLE_RESULT_DATA = {
    "speech": {"text": "This anime is Attack on Titan, directed by Tetsuro Araki."},
    "ocr": {"lines": ["Attack on Titan", "Season 1"]},
    "identification": {
        "content_type": {"type": "anime", "confidence": 0.91, "why": "OpenCLIP + text"},
        "top_candidate": {
            "title": "Attack on Titan",
            "type": "anime",
            "year": "2013",
            "url": "https://anilist.co/anime/16498",
            "why": "High visual + text match",
        },
    },
    "claims_verification": [
        {
            "claim": {"claim": "Attack on Titan aired in 2013."},
            "verification": {
                "verdict": "supported",
                "explanation": "Confirmed by AniList and Wikipedia.",
                "evidence": [
                    {
                        "source": "Wikipedia",
                        "url": "https://en.wikipedia.org/wiki/Attack_on_Titan",
                        "snippet": "The anime premiered in April 2013.",
                    }
                ],
            },
        }
    ],
}


def test_ask_answer_with_sources_mocked():
    """With GEMINI_API_KEY, Gemini answers from context and returns clickable sources."""
    fake_resp = SimpleNamespace(
        text="This video is about Attack on Titan, which premiered in 2013 [Video Transcript] [Wikipedia].",
        candidates=[],
    )
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = fake_resp

    with patch("src.ask.get_gemini_api_key", return_value="fake-key"), \
         patch("google.genai.Client", return_value=fake_client), \
         patch("src.ask.sentence_embeddings", side_effect=RuntimeError("skip model download in test")):
        res = answer_question(
            "What is this video about?",
            result_data=SAMPLE_RESULT_DATA,
        )

    assert res["mode"] == "gemini"
    assert "Attack on Titan" in res["answer"]
    assert any(s["name"] == "Video Transcript" for s in res["sources_used"])
    assert any(s["url"] == "https://en.wikipedia.org/wiki/Attack_on_Titan" for s in res["sources_used"])


def test_ask_outside_data_returns_could_not_find():
    """Questions outside the available context return the 'could not find' message."""
    fake_resp = SimpleNamespace(text=NOT_FOUND_MSG, candidates=[])
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = fake_resp

    with patch("src.ask.get_gemini_api_key", return_value="fake-key"), \
         patch("google.genai.Client", return_value=fake_client), \
         patch("src.ask.retrieve_public_passages", return_value=[]), \
         patch("src.ask.sentence_embeddings", side_effect=RuntimeError("skip model download in test")):
        res = answer_question(
            "What is the secret password in episode 99?",
            result_data=SAMPLE_RESULT_DATA,
        )

    assert NOT_FOUND_MSG in res["answer"]


def test_ask_no_key_fallback_returns_top_passages():
    """Without GEMINI_API_KEY, local fallback returns top 3 passages + sources + key note."""
    with patch("src.ask.get_gemini_api_key", return_value=None), \
         patch("src.ask.retrieve_public_passages", return_value=[]), \
         patch("src.ask.sentence_embeddings", side_effect=RuntimeError("use keyword fallback")):
        res = answer_question(
            "What is this video about?",
            result_data=SAMPLE_RESULT_DATA,
        )

    assert res["mode"] == "fallback"
    assert "GEMINI_API_KEY" in res["answer"]
    assert len(res["sources_used"]) >= 1


def test_ask_api_error_friendly_message():
    """Rate-limit (429) or API errors return a friendly message without crashing."""
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = RuntimeError("429 Resource exhausted")

    with patch("src.ask.get_gemini_api_key", return_value="fake-key"), \
         patch("google.genai.Client", return_value=fake_client), \
         patch("src.ask.sentence_embeddings", side_effect=RuntimeError("use keyword fallback")):
        res = answer_question(
            "Who made it?",
            result_data=SAMPLE_RESULT_DATA,
        )

    assert res["mode"] == "error"
    assert "rate limit" in res["answer"].lower() or "429" in res["answer"]


def test_ask_medical_disclaimer_and_pipeline_wrapper():
    """Health/medical/legal questions include the required disclaimer."""
    with patch("src.ask.get_gemini_api_key", return_value=None), \
         patch("src.ask.retrieve_public_passages", return_value=[]), \
         patch("src.ask.sentence_embeddings", side_effect=RuntimeError("use keyword fallback")):
        res = ask_assistant(
            "Is this medicine a cure for headaches?",
            result_data=SAMPLE_RESULT_DATA,
        )

    assert res["disclaimer"] == ADVICE_DISCLAIMER
    assert ADVICE_DISCLAIMER in res["answer"]
