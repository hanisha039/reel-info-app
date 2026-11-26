"""
src/translator.py
Translates extracted on-screen text (OCR) and speech transcripts
into the user's preferred language using a lightweight translation API.
"""

from typing import List, Dict, Optional
import requests

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


def translate_text(text: str, target_lang: str = "en", source_lang: str = "auto") -> str:
    """
    Translates a single text string into the target language.
    If translation fails (e.g. offline or timeout), returns the original text safely.

    Parameters:
    - text: The input string to translate
    - target_lang: ISO language code (e.g., 'en', 'hi', 'es', 'ja', 'fr')
    - source_lang: Source language code (default 'auto' detects automatically)

    Returns:
    - Translated text string
    """
    cleaned = text.strip()
    if not cleaned:
        return ""

    # If target language matches detected or trivial, skip API call
    if target_lang.lower() == source_lang.lower():
        return cleaned

    url = "https://translate.googleapis.com/translate_a/single"
    params = {
        "client": "gtx",
        "sl": source_lang,
        "tl": target_lang,
        "dt": "t",
        "q": cleaned,
    }

    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=6)
        if resp.status_code == 200:
            data = resp.json()
            # Google Translate single API returns nested array of sentence translations
            translated_parts = []
            if data and isinstance(data, list) and data[0]:
                for item in data[0]:
                    if item and len(item) > 0 and item[0]:
                        translated_parts.append(str(item[0]))
            if translated_parts:
                return "".join(translated_parts)
    except Exception:
        pass

    # Safe fallback: return original text if translation cannot complete
    return cleaned


def translate_lines(lines: List[str], target_lang: str = "en") -> List[Dict[str, str]]:
    """
    Translates a list of on-screen text lines into the user's preferred language.

    Returns:
    - List of dicts: [{'original': '...', 'translated': '...'}]
    """
    results = []
    for line in lines:
        cleaned = line.strip()
        if not cleaned:
            continue
        translated = translate_text(cleaned, target_lang=target_lang)
        results.append({
            "original": cleaned,
            "translated": translated,
        })
    return results


def translate_ocr_data(ocr_data: dict, target_lang: str = "en") -> dict:
    """
    Enriches OCR results with translated text lines.
    """
    lines = ocr_data.get("lines", [])
    translated_lines = translate_lines(lines, target_lang=target_lang)
    enriched = dict(ocr_data)
    enriched["translated_lines"] = translated_lines
    enriched["target_language"] = target_lang
    return enriched
