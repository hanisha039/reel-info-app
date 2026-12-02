"""
src/llm.py
Optional LLM re-ranking module using Google's official Gemini Python SDK (google-genai).
Evaluates speech transcript, on-screen OCR text, and candidate matches to provide
an intelligent final ranking and human-readable reasoning.
"""

import json
import os
import re
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv

from src.config import GEMINI_MODEL

load_dotenv()


def get_gemini_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    """Retrieve GEMINI_API_KEY from parameter or environment, validating it is non-empty."""
    key = explicit_key or os.getenv("GEMINI_API_KEY", "")
    if not key or key == "your_gemini_api_key_here" or key.strip() == "":
        return None
    return key.strip()


def rerank_candidates_with_gemini(
    candidates: List[Dict[str, Any]],
    transcript: str,
    ocr_lines: List[str],
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    frames: Optional[List[Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Reranks candidate titles using Google's Gemini Flash model.
    Passes speech transcript, on-screen text, candidate list, and optional keyframe images.
    Returns a structured dict:
        {
            "best_title": str,
            "confidence": "High" | "Medium" | "Low" | "Not sure",
            "reason": str,
            "is_in_candidates": bool,
            "model": str
        }
    Returns None if GEMINI_API_KEY is not set or if an error occurs.
    """
    valid_key = get_gemini_api_key(api_key)
    if not valid_key:
        return None

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=valid_key)
        target_model = model_name or GEMINI_MODEL

        # Format candidates into readable summary
        candidates_summary = []
        for i, c in enumerate(candidates[:5], start=1):
            title = c.get("title", "Unknown")
            year = c.get("year", "N/A")
            ctype = c.get("type", "unknown")
            score = c.get("final_score", 0.0)
            why = c.get("why", "")
            candidates_summary.append(f"{i}. {title} ({year}) [{ctype}] - Multimodal Score: {score:.2f} ({why})")

        candidates_text = "\n".join(candidates_summary) if candidates_summary else "(No candidate matches)"
        ocr_text = ", ".join(ocr_lines) if ocr_lines else "(No on-screen text detected)"
        transcript_text = transcript if transcript else "(No spoken words detected)"

        prompt = (
            "You are an expert film, television, anime, manhwa/webtoon, and book researcher helping determine the single exact title a short social media reel is about.\n\n"
            f"SPEECH TRANSCRIPT: {transcript_text}\n\n"
            f"ON-SCREEN TEXT (OCR): {ocr_text}\n\n"
            f"TOP CANDIDATE MATCHES FOUND BY VISUAL & TEXT SEARCH:\n{candidates_text}\n\n"
            "INSTRUCTIONS:\n"
            "1. Carefully examine any attached video/panel frames, the transcript, and on-screen text for art style, characters, title mentions, quotes, or plot clues.\n"
            "2. If the image or OCR text shows a book page, quote, or passage, identify the exact book title (and mention the author in the reason) from that line.\n"
            "3. Pick the SINGLE most accurate title. If the frames clearly show a specific anime/manhwa/movie/book not listed in the candidates, name that exact title and set is_in_candidates to false.\n"
            "4. If clues are ambiguous or generic, set confidence to 'Low' or 'Not sure'.\n"
            "4. Return strictly valid JSON matching this schema:\n"
            "{\n"
            '  "best_title": "<Title string>",\n'
            '  "confidence": "High" | "Medium" | "Low" | "Not sure",\n'
            '  "reason": "<1-2 concise sentences explaining why based on the panels/evidence>",\n'
            '  "is_in_candidates": true | false\n'
            "}"
        )

        contents: Any = prompt
        if frames:
            import cv2
            parts = [prompt]
            for frame in frames[:4]:
                ok, buf = cv2.imencode(".jpg", frame)
                if ok:
                    parts.append(types.Part.from_bytes(data=buf.tobytes(), mime_type="image/jpeg"))
            if len(parts) > 1:
                contents = parts

        response = client.models.generate_content(
            model=target_model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )

        resp_text = (response.text or "").strip()
        # Clean any accidental markdown code fences
        if resp_text.startswith("```"):
            resp_text = re.sub(r"^```(?:json)?\s*", "", resp_text)
            resp_text = re.sub(r"\s*```$", "", resp_text)

        result_data = json.loads(resp_text)
        result_data["model"] = target_model
        return result_data

    except Exception as e:
        # Fail gracefully: log warning, never crash the application
        print(f"[Warning] Gemini LLM re-ranking failed: {e}")
        return {
            "error": str(e),
            "status": "failed",
            "model": model_name or GEMINI_MODEL,
        }
