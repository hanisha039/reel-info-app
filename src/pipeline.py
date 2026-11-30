"""
Main pipeline: receives a video path and returns all results as a plain dict.
app.py calls only this file; this file calls the src/ modules.

Result shape:
{
  "data": {
      "video_info": {...},
      "keyframe_times": [0.0, 3.0, ...],
      "speech": {
          "language": "en",
          "language_probability": 0.98,
          "text": "Full transcript...",
          "segments": [{"start": 0.0, "end": 2.5, "text": "..."}]
      },
      "ocr": {
          "lines": ["TOP 3 REASONS", "EPISODE 1 IS FREE"],
          "hits": [{"time": 3.0, "text": "Top 3 reasons", "confidence": 0.92}]
      },
      "visual_candidates": [...],
      "text_candidates": [...],
      "combined_candidates": [...],
      "identification": {
          "status": "ok",
          "top_candidate": {...},
          "combined_candidates": [...],
          "llm_rerank": {...} or None
      },
      "timings_seconds": {"video_info": 0.01, "keyframes": 0.12, "speech": 1.2, "ocr": 0.8, ...},
      "errors": {}
  },
  "frames": [(time_float, bgr_numpy_array), ...]
}
"""

import time
from typing import Optional, List, Dict, Any

# Re-export language configurations so app.py only talks to src.pipeline
from src.config import (
    SPEECH_LANGUAGES,
    SPEECH_LANGUAGES_INDIAN,
    SPEECH_LANGUAGES_FOREIGN,
    OCR_LANGUAGES,
    OCR_LANGUAGES_INDIAN,
    OCR_LANGUAGES_FOREIGN,
    LANGUAGE_NAME_MAP,
    TRANSLATION_LANGUAGES,
)


def save_upload_to_temp(uploaded_file) -> str:
    """Helper to save an uploaded file to a temporary location."""
    from src.video_utils import save_upload_to_temp as _save
    return _save(uploaded_file)


def load_whisper_model(model_size: str = "base"):
    """Helper to lazily load the speech recognition model."""
    from src.asr import load_whisper
    return load_whisper(model_size)


def load_ocr_reader(languages: tuple = ("en",)):
    """Helper to lazily load the EasyOCR Reader instance."""
    from src.ocr import load_ocr
    return load_ocr(languages)


def load_identify_library():
    """Helper to lazily load the reference library and OpenCLIP model."""
    from src.identify import load_library
    return load_library()


def translate_text(text: str, target_lang: str = "en") -> str:
    """Helper to translate text into the user's preferred language."""
    from src.translator import translate_text as _trans
    return _trans(text, target_lang=target_lang)


def translate_ocr_lines(ocr_data: dict, target_lang: str = "en") -> dict:
    """Helper to enrich OCR data with translations in the chosen language."""
    from src.translator import translate_ocr_data as _trans_ocr
    return _trans_ocr(ocr_data, target_lang=target_lang)


def check_has_gemini_key() -> bool:
    """Check if a valid GEMINI_API_KEY is configured."""
    from src.llm import get_gemini_api_key
    return get_gemini_api_key() is not None


def rerank_with_llm(
    candidates: List[Dict[str, Any]],
    transcript: str,
    ocr_lines: List[str],
    api_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Standalone helper to perform LLM re-ranking on candidates."""
    from src.llm import rerank_candidates_with_gemini
    return rerank_candidates_with_gemini(
        candidates=candidates,
        transcript=transcript,
        ocr_lines=ocr_lines,
        api_key=api_key,
    )


def verify_transcript_claims(
    transcript: str,
    screen_lines: Optional[List[str]] = None,
    verifier_mode: str = "gemini",
    gemini_api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Extract checkable claims from transcript and on-screen lines,
    gather evidence from trusted sources, and verify each claim
    using either Gemini online or the local NLI model.

    Returns:
        dict with:
          "claims": list of extracted claims,
          "claims_verification": list of {claim, evidence, verification} dicts.
    """
    from src.claims import extract_claims
    from src.evidence import collect_evidence
    from src.verify import verify_claim, verify_claim_local

    claims = extract_claims(
        transcript=transcript,
        screen_lines=screen_lines or [],
        api_key=gemini_api_key,
    )
    claims_verification = []
    for claim_obj in claims:
        claim_text = claim_obj.get("claim", "")
        claim_type = claim_obj.get("type", "other")
        query = claim_obj.get("search_query", claim_text)
        evidence = collect_evidence(
            claim=claim_text,
            claim_type=claim_type,
            search_query=query,
        )
        if verifier_mode == "gemini":
            verification = verify_claim(claim_text, evidence, api_key=gemini_api_key)
        else:
            verification = verify_claim_local(claim_text, evidence)
        claims_verification.append({
            "claim": claim_obj,
            "evidence": evidence,
            "verification": verification,
        })
    return {
        "claims": claims,
        "claims_verification": claims_verification,
    }


def analyze_video(
    video_path: str,
    max_frames: int = 8,
    whisper_model=None,
    speech_model_size: str = "base",
    speech_language: Optional[str] = None,
    ocr_reader=None,
    ocr_languages: tuple = ("en",),
    identify_library=None,
    translate_target_lang: Optional[str] = None,
    enable_llm_rerank: bool = False,
    gemini_api_key: Optional[str] = None,
    verifier_mode: str = "gemini",
) -> dict:
    """
    Run all analysis steps on the given video file.
    Each step is wrapped in try/except so one failure never stops the rest.
    Returns a dict with 'data' (JSON-friendly) and 'frames' (numpy arrays).
    """
    from src.video_utils import get_video_info, extract_keyframes

    data = {
        "video_info": {},
        "timings_seconds": {},
        "errors": {},
        "speech": {
            "language": "unknown",
            "language_probability": 0.0,
            "text": "",
            "segments": [],
        },
        "ocr": {
            "lines": [],
            "hits": [],
        },
        "visual_candidates": [],
        "visual_status": "ok",
        "text_candidates": [],
        "combined_candidates": [],
        "identification": {
            "status": "ok",
            "top_candidate": None,
            "combined_candidates": [],
            "visual_candidates": [],
            "text_candidates": [],
            "llm_rerank": None,
        },
        "manipulation": {
            "synthetic": {
                "status": "ok",
                "average_score": 0.0,
                "summary_label": "possible synthetic-media signal: 0.00",
                "frame_results": [],
            },
            "provenance": {
                "has_provenance": False,
                "note": "No provenance data found. This does not mean the video is fake.",
                "missing_fields": [],
            },
        },
    }

    frames = []

    # ── Step 1: Video metadata ───────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        data["video_info"] = get_video_info(video_path)
    except Exception as e:
        data["errors"]["video_info"] = str(e)
    data["timings_seconds"]["video_info"] = round(time.perf_counter() - t0, 3)

    # ── Step 2: Keyframes ────────────────────────────────────────────────────
    t0 = time.perf_counter()
    try:
        frames = extract_keyframes(video_path, max_frames=max_frames)
        data["keyframe_times"] = [round(t, 2) for t, _ in frames]
    except Exception as e:
        data["errors"]["keyframes"] = str(e)
    data["timings_seconds"]["keyframes"] = round(time.perf_counter() - t0, 3)

    # ── Step 3: Speech to text (faster-whisper) ───────────────────────────────
    t0 = time.perf_counter()
    try:
        from src.asr import transcribe, load_whisper

        model = whisper_model
        if model is None:
            model = load_whisper(speech_model_size)

        speech_result = transcribe(model, video_path, language=speech_language)
        data["speech"] = speech_result
    except Exception as e:
        data["errors"]["speech"] = str(e)
    data["timings_seconds"]["speech"] = round(time.perf_counter() - t0, 3)

    # ── Step 4: On-screen text (EasyOCR) ─────────────────────────────────────
    t0 = time.perf_counter()
    try:
        from src.ocr import read_text_from_frames, load_ocr

        reader = ocr_reader
        if reader is None:
            reader = load_ocr(ocr_languages)

        data["ocr"] = read_text_from_frames(reader, frames)
    except Exception as e:
        data["errors"]["ocr"] = str(e)
    data["timings_seconds"]["ocr"] = round(time.perf_counter() - t0, 3)

    # ── Step 4b: Translation of on-screen text & speech ──────────────────────
    if translate_target_lang:
        t0 = time.perf_counter()
        try:
            from src.translator import translate_ocr_data, translate_text

            data["ocr"] = translate_ocr_data(data["ocr"], target_lang=translate_target_lang)
            speech_text = data.get("speech", {}).get("text", "")
            if speech_text:
                data["speech"]["translated_text"] = translate_text(speech_text, target_lang=translate_target_lang)
                data["speech"]["target_language"] = translate_target_lang
        except Exception as e:
            data["errors"]["translation"] = str(e)
        data["timings_seconds"]["translation"] = round(time.perf_counter() - t0, 3)

    # ── Step 5: Visual matching (OpenCLIP + FAISS) ───────────────────────────
    t0 = time.perf_counter()
    try:
        from src.identify import visual_candidates, load_library

        lib = identify_library
        if lib is None:
            lib = load_library()

        bgr_frames = [bgr for _, bgr in frames]
        frame_times = [round(t, 2) for t, _ in frames]
        if bgr_frames:
            data["visual_candidates"] = visual_candidates(
                frames=bgr_frames,
                keyframe_times=frame_times,
                library=lib,
                top_k=10,
            )
            data["visual_status"] = "ok"
        else:
            data["visual_status"] = "No keyframes extracted for visual matching."
    except FileNotFoundError:
        data["visual_status"] = "build the library first"
    except Exception as e:
        data["visual_status"] = f"Visual matching error: {str(e)}"
        data["errors"]["visual_matching"] = str(e)
    data["timings_seconds"]["visual_matching"] = round(time.perf_counter() - t0, 3)

    # ── Step 6: Text Clues & Multimodal Fusion (What is this?) ────────────────
    t0 = time.perf_counter()
    try:
        from src.identify import text_candidates, combine

        ocr_lines = data.get("ocr", {}).get("lines", [])
        transcript = data.get("speech", {}).get("text", "")
        visual_cand = data.get("visual_candidates", [])

        # Extract candidates from OCR lines and speech transcript
        text_cand = text_candidates(ocr_lines=ocr_lines, transcript=transcript)
        data["text_candidates"] = text_cand

        # Multimodal fusion of visual and text evidence
        combined = combine(visual_candidates=visual_cand, text_candidates=text_cand)
        data["combined_candidates"] = combined

        llm_verdict = None
        if enable_llm_rerank:
            from src.llm import rerank_candidates_with_gemini
            llm_verdict = rerank_candidates_with_gemini(
                candidates=combined,
                transcript=transcript,
                ocr_lines=ocr_lines,
                api_key=gemini_api_key,
            )

        data["identification"] = {
            "status": "ok",
            "top_candidate": combined[0] if combined else None,
            "combined_candidates": combined,
            "visual_candidates": visual_cand,
            "text_candidates": text_cand,
            "llm_rerank": llm_verdict,
        }
    except Exception as e:
        data["errors"]["identification"] = str(e)
        data["combined_candidates"] = data.get("visual_candidates", [])
        data["identification"] = {
            "status": f"Identification error: {str(e)}",
            "top_candidate": data.get("visual_candidates", [None])[0] if data.get("visual_candidates") else None,
            "combined_candidates": data.get("visual_candidates", []),
            "visual_candidates": data.get("visual_candidates", []),
            "text_candidates": [],
            "llm_rerank": None,
        }
    data["timings_seconds"]["identification"] = round(time.perf_counter() - t0, 3)

    # ── Step 7: Claim extraction & verification (Evidence assistant) ───────
    t0 = time.perf_counter()
    try:
        step7_res = verify_transcript_claims(
            transcript=data.get("speech", {}).get("text", ""),
            screen_lines=data.get("ocr", {}).get("lines", []),
            verifier_mode=verifier_mode,
            gemini_api_key=gemini_api_key,
        )
        data["claims"] = step7_res.get("claims", [])
        data["claims_verification"] = step7_res.get("claims_verification", [])
    except Exception as e:
        data["errors"]["claims_verification"] = str(e)
    data["timings_seconds"]["claims_verification"] = round(time.perf_counter() - t0, 3)

    # ── Step 8: Manipulation check (Synthetic-media & Provenance) ────────────
    t0 = time.perf_counter()
    try:
        from src.manipulation import check_video_manipulation
        data["manipulation"] = check_video_manipulation(video_path, frames)
    except Exception as e:
        data["errors"]["manipulation"] = str(e)
        data["manipulation"] = {
            "synthetic": {
                "status": f"Error: {e}",
                "average_score": 0.0,
                "summary_label": "possible synthetic-media signal: 0.00",
                "frame_results": [],
            },
            "provenance": {
                "has_provenance": False,
                "note": f"Provenance check failed: {e}",
                "missing_fields": [],
            },
        }
    data["timings_seconds"]["manipulation"] = round(time.perf_counter() - t0, 3)

    return {"data": data, "frames": frames}
