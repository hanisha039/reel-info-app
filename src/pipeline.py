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


def get_title_info(
    title: str,
    media_type: str = "",
    force_refresh: bool = False,
    gemini_api_key: Optional[str] = None,
    tmdb_api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Gather multi-source title info from official public APIs for Tab 2 info panel."""
    from src.info_sources import gather_title_info
    return gather_title_info(
        title=title,
        media_type=media_type,
        force_refresh=force_refresh,
        gemini_api_key=gemini_api_key,
        tmdb_api_key=tmdb_api_key,
    )


def ask_assistant(
    question: str,
    result_data: Optional[Dict[str, Any]] = None,
    info_panel_data: Optional[Dict[str, Any]] = None,
    selected_title: str = "",
    chat_history: Optional[List[Dict[str, Any]]] = None,
    enable_google_search_grounding: bool = False,
    gemini_api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Answer a user question in Tab 5 (Ask) using video context and public sources."""
    from src.ask import answer_question
    return answer_question(
        question=question,
        result_data=result_data,
        info_panel_data=info_panel_data,
        selected_title=selected_title,
        chat_history=chat_history,
        enable_google_search_grounding=enable_google_search_grounding,
        api_key=gemini_api_key,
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
    lib = identify_library
    try:
        from src.identify import visual_candidates, load_library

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

    # ── Step 6: Content Type, Text Clues & Multimodal Fusion (What is this?) ──
    t0 = time.perf_counter()
    try:
        ocr_lines = data.get("ocr", {}).get("lines", [])
        transcript = data.get("speech", {}).get("text", "")
        visual_cand = data.get("visual_candidates", [])
        bgr_frames = [bgr for _, bgr in frames]

        ident_res = _run_identification(
            bgr_frames=bgr_frames,
            ocr_lines=ocr_lines,
            transcript=transcript,
            visual_cand=visual_cand,
            lib=lib,
            enable_llm_rerank=enable_llm_rerank,
            gemini_api_key=gemini_api_key,
        )
        data["text_candidates"] = ident_res["text_candidates"]
        data["combined_candidates"] = ident_res["combined_candidates"]
        data["identification"] = ident_res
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


def _run_identification(
    bgr_frames: List[Any],
    ocr_lines: List[str],
    transcript: str,
    visual_cand: List[Dict[str, Any]],
    lib: Optional[Dict[str, Any]],
    enable_llm_rerank: bool = False,
    gemini_api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Shared identification helper: pre-classify content type, search text APIs, combine, and finalize type."""
    from src.identify import text_candidates, combine, classify_content_type

    pre_type = classify_content_type(
        frames=bgr_frames,
        ocr_lines=ocr_lines,
        transcript=transcript,
        candidates=visual_cand,
        library=lib,
    )
    type_hint = pre_type["type"] if pre_type.get("confidence", 0.0) >= 0.45 else None

    text_cand = text_candidates(
        ocr_lines=ocr_lines,
        transcript=transcript,
        content_type=type_hint,
    )
    combined = combine(visual_candidates=visual_cand, text_candidates=text_cand)

    content_type_res = classify_content_type(
        frames=bgr_frames,
        ocr_lines=ocr_lines,
        transcript=transcript,
        candidates=combined,
        library=lib,
    )

    llm_verdict = None
    if enable_llm_rerank:
        from src.llm import rerank_candidates_with_gemini
        llm_verdict = rerank_candidates_with_gemini(
            candidates=combined,
            transcript=transcript,
            ocr_lines=ocr_lines,
            api_key=gemini_api_key,
            frames=bgr_frames,
        )
        # If Gemini Vision identified a specific title not in the top local match, promote it to #1
        if (
            isinstance(llm_verdict, dict)
            and llm_verdict.get("best_title")
            and llm_verdict.get("confidence") in ("High", "Medium")
        ):
            best_name = llm_verdict["best_title"].strip()
            existing_idx = next(
                (i for i, c in enumerate(combined) if c.get("title", "").strip().lower() == best_name.lower()),
                None,
            )
            if existing_idx is not None:
                top_item = combined.pop(existing_idx)
                top_item["confidence"] = llm_verdict["confidence"]
                top_item["why"] = f"{llm_verdict.get('reason', '')} ({top_item.get('why', '')})".strip()
                combined.insert(0, top_item)
            else:
                conf_score = 0.85 if llm_verdict["confidence"] == "High" else 0.65
                combined.insert(0, {
                    "title_id": f"gemini_{best_name.lower().replace(' ', '_')}",
                    "title": best_name,
                    "type": content_type_res.get("type", "unknown"),
                    "year": "",
                    "visual_score": 0.0,
                    "text_score": 0.0,
                    "final_score": conf_score,
                    "confidence": llm_verdict["confidence"],
                    "why": llm_verdict.get("reason", "Identified directly from keyframes by Gemini Vision."),
                    "source": "gemini_vision",
                    "url": "",
                    "wikipedia_url": "",
                    "tmdb_url": "",
                    "mal_url": "",
                    "overview": "",
                    "poster": "",
                })
                combined = combined[:5]

    return {
        "status": "ok",
        "content_type": content_type_res,
        "top_candidate": combined[0] if combined else None,
        "combined_candidates": combined,
        "visual_candidates": visual_cand,
        "text_candidates": text_cand,
        "llm_rerank": llm_verdict,
    }


def _empty_pipeline_data() -> Dict[str, Any]:
    """Return a fresh default pipeline data dict shared by video, photo, and link flows."""
    return {
        "video_info": {},
        "timings_seconds": {},
        "errors": {},
        "speech": {
            "language": "unknown",
            "language_probability": 0.0,
            "text": "",
            "segments": [],
        },
        "ocr": {"lines": [], "hits": []},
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
                "note": "No provenance data found. This does not mean the media is fake.",
                "missing_fields": [],
            },
        },
    }


def analyze_image(
    image_path: str,
    ocr_reader=None,
    ocr_languages: tuple = ("en",),
    identify_library=None,
    translate_target_lang: Optional[str] = None,
    enable_llm_rerank: bool = False,
    gemini_api_key: Optional[str] = None,
    verifier_mode: str = "gemini",
    extra_text: str = "",
) -> dict:
    """
    Run analysis steps on a photo/image file (OCR, visual + text identification,
    claim verification, and manipulation/EXIF check).
    Returns the same {"data": ..., "frames": ...} shape as analyze_video.
    """
    import os
    import cv2
    import numpy as np
    from PIL import Image

    data = _empty_pipeline_data()
    data["speech"]["language"] = "n/a (photo)"
    frames = []

    # Step 1: Load image and populate media info
    t0 = time.perf_counter()
    try:
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            with Image.open(image_path) as pil_img:
                rgb = np.array(pil_img.convert("RGB"))
                img_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = img_bgr.shape[:2]
        size_bytes = os.path.getsize(image_path)
        size_mb = round(size_bytes / (1024 * 1024), 3)
        data["video_info"] = {
            "width": int(w),
            "height": int(h),
            "fps": 0.0,
            "duration_seconds": 0.0,
            "size_bytes": int(size_bytes),
            "size_mb": size_mb,
            "media_type": "photo",
        }
        frames = [(0.0, img_bgr)]
        data["keyframe_times"] = [0.0]
    except Exception as e:
        data["errors"]["image_load"] = str(e)
    data["timings_seconds"]["video_info"] = round(time.perf_counter() - t0, 3)

    if extra_text:
        data["speech"]["text"] = extra_text

    # Step 2: OCR on the photo
    t0 = time.perf_counter()
    try:
        from src.ocr import read_text_from_frames, load_ocr
        reader = ocr_reader if ocr_reader is not None else load_ocr(ocr_languages)
        data["ocr"] = read_text_from_frames(reader, frames)
    except Exception as e:
        data["errors"]["ocr"] = str(e)
    data["timings_seconds"]["ocr"] = round(time.perf_counter() - t0, 3)

    # Step 2b: Translation
    if translate_target_lang:
        t0 = time.perf_counter()
        try:
            from src.translator import translate_ocr_data, translate_text
            data["ocr"] = translate_ocr_data(data["ocr"], target_lang=translate_target_lang)
            if extra_text:
                data["speech"]["translated_text"] = translate_text(extra_text, target_lang=translate_target_lang)
                data["speech"]["target_language"] = translate_target_lang
        except Exception as e:
            data["errors"]["translation"] = str(e)
        data["timings_seconds"]["translation"] = round(time.perf_counter() - t0, 3)

    # Step 3: Visual matching
    t0 = time.perf_counter()
    lib = identify_library
    try:
        from src.identify import visual_candidates, load_library
        if lib is None:
            lib = load_library()
        if frames:
            data["visual_candidates"] = visual_candidates(
                frames=[bgr for _, bgr in frames],
                keyframe_times=[0.0],
                library=lib,
                top_k=10,
            )
            data["visual_status"] = "ok"
    except FileNotFoundError:
        data["visual_status"] = "build the library first"
    except Exception as e:
        data["visual_status"] = f"Visual matching error: {str(e)}"
        data["errors"]["visual_matching"] = str(e)
    data["timings_seconds"]["visual_matching"] = round(time.perf_counter() - t0, 3)

    # Step 4: Content Type, Text Clues & Multimodal Fusion
    t0 = time.perf_counter()
    try:
        ocr_lines = data.get("ocr", {}).get("lines", [])
        transcript = data.get("speech", {}).get("text", "")
        visual_cand = data.get("visual_candidates", [])
        ident_res = _run_identification(
            bgr_frames=[bgr for _, bgr in frames],
            ocr_lines=ocr_lines,
            transcript=transcript,
            visual_cand=visual_cand,
            lib=lib,
            enable_llm_rerank=enable_llm_rerank,
            gemini_api_key=gemini_api_key,
        )
        data["text_candidates"] = ident_res["text_candidates"]
        data["combined_candidates"] = ident_res["combined_candidates"]
        data["identification"] = ident_res
    except Exception as e:
        data["errors"]["identification"] = str(e)
    data["timings_seconds"]["identification"] = round(time.perf_counter() - t0, 3)

    # Step 5: Claim extraction & verification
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

    # Step 6: Photo manipulation & EXIF check
    t0 = time.perf_counter()
    try:
        from src.manipulation import check_image_manipulation
        data["manipulation"] = check_image_manipulation(image_path, frames)
    except Exception as e:
        data["errors"]["manipulation"] = str(e)
    data["timings_seconds"]["manipulation"] = round(time.perf_counter() - t0, 3)

    return {"data": data, "frames": frames}


def _parse_html_page(html_text: str) -> Dict[str, str]:
    """Extract title, OpenGraph tags, and visible text from an HTML page."""
    from html.parser import HTMLParser
    import re

    class _SimpleHTMLParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.in_title = False
            self.skip_depth = 0
            self.title_parts: List[str] = []
            self.text_parts: List[str] = []
            self.og: Dict[str, str] = {}

        def handle_starttag(self, tag, attrs):
            t = tag.lower()
            if t == "title":
                self.in_title = True
            elif t in ("script", "style", "noscript", "svg"):
                self.skip_depth += 1
            elif t == "meta":
                attr_map = {k.lower(): v for k, v in attrs if v}
                prop = attr_map.get("property", "") or attr_map.get("name", "")
                content = attr_map.get("content", "")
                if prop.lower() in ("og:title", "og:description", "og:image", "og:video", "description") and content:
                    self.og[prop.lower()] = content

        def handle_endtag(self, tag):
            t = tag.lower()
            if t == "title":
                self.in_title = False
            elif t in ("script", "style", "noscript", "svg") and self.skip_depth > 0:
                self.skip_depth -= 1

        def handle_data(self, data):
            if self.skip_depth > 0:
                return
            cleaned = data.strip()
            if not cleaned:
                return
            if self.in_title:
                self.title_parts.append(cleaned)
            else:
                self.text_parts.append(cleaned)

    parser = _SimpleHTMLParser()
    parser.feed(html_text)
    body_text = re.sub(r"\s+", " ", " ".join(parser.text_parts)).strip()
    return {
        "title": " ".join(parser.title_parts).strip(),
        "og_title": parser.og.get("og:title", ""),
        "og_description": parser.og.get("og:description", "") or parser.og.get("description", ""),
        "og_image": parser.og.get("og:image", ""),
        "og_video": parser.og.get("og:video", ""),
        "body_text": body_text[:4000],
    }


def analyze_link(
    url: str,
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
    Fetch a URL (direct video, direct image, or public web page) and run the
    matching analysis pipeline. Fails safely with a clear message if blocked.
    """
    import tempfile
    import requests
    from pathlib import Path
    from urllib.parse import urlparse

    url = (url or "").strip()
    data = _empty_pipeline_data()
    if not url.startswith(("http://", "https://")):
        data["errors"]["link"] = "Please enter a valid http:// or https:// URL."
        return {"data": data, "frames": []}

    headers = {"User-Agent": "Mozilla/5.0 (compatible; ReelInfoAssistant/1.0)"}
    try:
        resp = requests.get(url, headers=headers, timeout=15, stream=True)
        if resp.status_code >= 400:
            data["errors"]["link"] = (
                f"Could not fetch URL (HTTP {resp.status_code}). "
                "If this site requires login (e.g. Instagram/TikTok), download the video or screenshot and upload it directly."
            )
            return {"data": data, "frames": []}
    except Exception as e:
        data["errors"]["link"] = f"Failed to fetch URL: {e}"
        return {"data": data, "frames": []}

    ctype = (resp.headers.get("Content-Type") or "").lower()
    path_lower = urlparse(url).path.lower()

    is_video = ctype.startswith("video/") or path_lower.endswith((".mp4", ".mov", ".mkv", ".webm"))
    is_image = ctype.startswith("image/") or path_lower.endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp"))

    if is_video or is_image:
        suffix = Path(path_lower).suffix or (".mp4" if is_video else ".jpg")
        max_bytes = 50 * 1024 * 1024 if is_video else 15 * 1024 * 1024
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp_path = tmp.name
                total = 0
                for chunk in resp.iter_content(chunk_size=65536):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(f"Remote file exceeds {max_bytes // (1024 * 1024)} MB limit.")
                    tmp.write(chunk)
            if is_video:
                return analyze_video(
                    tmp_path,
                    max_frames=max_frames,
                    whisper_model=whisper_model,
                    speech_model_size=speech_model_size,
                    speech_language=speech_language,
                    ocr_reader=ocr_reader,
                    ocr_languages=ocr_languages,
                    identify_library=identify_library,
                    translate_target_lang=translate_target_lang,
                    enable_llm_rerank=enable_llm_rerank,
                    gemini_api_key=gemini_api_key,
                    verifier_mode=verifier_mode,
                )
            return analyze_image(
                tmp_path,
                ocr_reader=ocr_reader,
                ocr_languages=ocr_languages,
                identify_library=identify_library,
                translate_target_lang=translate_target_lang,
                enable_llm_rerank=enable_llm_rerank,
                gemini_api_key=gemini_api_key,
                verifier_mode=verifier_mode,
            )
        except Exception as e:
            data["errors"]["link"] = f"Error processing media link: {e}"
            return {"data": data, "frames": []}
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)

    # Otherwise treat as HTML / web page
    if "html" in ctype or "text/" in ctype or not ctype:
        try:
            html_content = resp.text[:300000]
            parsed = _parse_html_page(html_content)
            page_title = parsed["og_title"] or parsed["title"]
            combined_text = " ".join(
                p for p in (page_title, parsed["og_description"], parsed["body_text"]) if p
            ).strip()

            # If there is an og:image, download and analyze it as an image with extra_text
            og_image = parsed.get("og_image", "")
            if og_image.startswith(("http://", "https://")):
                img_tmp = None
                try:
                    img_resp = requests.get(og_image, headers=headers, timeout=10)
                    if img_resp.status_code == 200 and len(img_resp.content) <= 15 * 1024 * 1024:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                            img_tmp = tmp.name
                            tmp.write(img_resp.content)
                        res = analyze_image(
                            img_tmp,
                            ocr_reader=ocr_reader,
                            ocr_languages=ocr_languages,
                            identify_library=identify_library,
                            translate_target_lang=translate_target_lang,
                            enable_llm_rerank=enable_llm_rerank,
                            gemini_api_key=gemini_api_key,
                            verifier_mode=verifier_mode,
                            extra_text=combined_text[:2000],
                        )
                        res["data"]["video_info"]["source_url"] = url
                        return res
                except Exception:
                    pass
                finally:
                    if img_tmp:
                        Path(img_tmp).unlink(missing_ok=True)

            # Text-only webpage fallback (no preview image)
            data["speech"] = {
                "language": "web",
                "language_probability": 1.0,
                "text": combined_text[:2000],
                "segments": [],
            }
            if page_title:
                data["ocr"] = {"lines": [page_title], "hits": []}
            data["video_info"] = {"media_type": "link", "source_url": url}

            from src.identify import text_candidates, combine
            text_cand = text_candidates(ocr_lines=[page_title] if page_title else [], transcript=combined_text[:2000])
            data["text_candidates"] = text_cand
            combined = combine(visual_candidates=[], text_candidates=text_cand)
            data["combined_candidates"] = combined
            data["identification"] = {
                "status": "ok",
                "top_candidate": combined[0] if combined else None,
                "combined_candidates": combined,
                "visual_candidates": [],
                "text_candidates": text_cand,
                "llm_rerank": None,
            }

            step7_res = verify_transcript_claims(
                transcript=combined_text[:2000],
                screen_lines=[page_title] if page_title else [],
                verifier_mode=verifier_mode,
                gemini_api_key=gemini_api_key,
            )
            data["claims"] = step7_res.get("claims", [])
            data["claims_verification"] = step7_res.get("claims_verification", [])
            return {"data": data, "frames": []}
        except Exception as e:
            data["errors"]["link"] = f"Could not parse web page: {e}"
            return {"data": data, "frames": []}

    data["errors"]["link"] = f"Unsupported link Content-Type: {ctype}"
    return {"data": data, "frames": []}
