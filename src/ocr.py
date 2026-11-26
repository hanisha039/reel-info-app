"""
src/ocr.py
On-screen text extraction from video keyframes using EasyOCR.
Supports universal multi-script detection across all languages (Indian + Foreign)
by aggregating script-compatible readers without EasyOCR compatibility conflicts.
"""

from typing import List, Tuple, Optional, Set
from pathlib import Path
import numpy as np

# EasyOCR script groups: each group contains languages that are mutually compatible
SCRIPT_MAP = {
    # Devanagari script (Hindi, Marathi, Nepali, Bhojpuri, Maithili)
    "hi": "devanagari",
    "mr": "devanagari",
    "ne": "devanagari",
    "bho": "devanagari",
    "mai": "devanagari",
    # Bengali / Assamese script
    "bn": "bengali",
    "as": "bengali",
    # Arabic / Perso-Arabic script
    "ar": "arabic",
    "fa": "arabic",
    "ur": "arabic",
    # Cyrillic script (Russian, Ukrainian)
    "ru": "cyrillic",
    "uk": "cyrillic",
    # Single-script Asian languages (each only compatible with English in EasyOCR)
    "ja": "japanese",
    "ko": "korean",
    "ch_sim": "chinese_sim",
    "ch_tra": "chinese_tra",
    "th": "thai",
    "vi": "vietnamese",
    # Dravidian & Indic individual scripts
    "ta": "tamil",
    "te": "telugu",
    "kn": "kannada",
    "ml": "malayalam",
    "gu": "gujarati",
    "pa": "punjabi",
    # Latin-script European and global languages (all mutually compatible with 'en')
    "en": "latin",
    "es": "latin",
    "fr": "latin",
    "de": "latin",
    "pt": "latin",
    "it": "latin",
    "id": "latin",
    "tr": "latin",
    "nl": "latin",
    "pl": "latin",
    "sv": "latin",
}


class MultiScriptOCRReader:
    """
    Aggregator that runs multiple script-specific EasyOCR Readers on each frame.
    Allows extracting text across completely incompatible scripts
    (e.g., Hindi + Japanese + English + Spanish + Korean) in a single pass.
    """

    def __init__(self, readers: List[any]):
        self.readers = readers

    def readtext(self, bgr_image: np.ndarray, **kwargs) -> list:
        all_results = []
        seen_texts: Set[str] = set()

        for reader in self.readers:
            try:
                results = reader.readtext(bgr_image, **kwargs)
                for item in results:
                    if len(item) >= 2:
                        raw_text = str(item[1]).strip()
                        key = raw_text.lower()
                        # Deduplicate identical detections from overlapping readers
                        if key and key not in seen_texts:
                            seen_texts.add(key)
                            all_results.append(item)
                    else:
                        all_results.append(item)
            except Exception:
                continue

        return all_results


def _group_languages_by_script(languages: tuple) -> List[List[str]]:
    """
    Groups a collection of language codes into mutually compatible sub-lists
    so EasyOCR can load each script without raising ValueError.
    Ensures 'en' is included in each group for English alphanumeric support.
    """
    groups_dict = {}

    for lang in languages:
        script = SCRIPT_MAP.get(lang, "latin")
        if script not in groups_dict:
            groups_dict[script] = set()
        groups_dict[script].add(lang)

    sub_lang_lists = []
    for script, lang_set in groups_dict.items():
        # Always pair with English ('en') for mixed alphanumeric recognition
        langs = sorted(list(lang_set | {"en"}))
        sub_lang_lists.append(langs)

    return sub_lang_lists if sub_lang_lists else [["en"]]


def load_ocr(
    languages: tuple = ("en", "hi"),
    model_storage_directory: Optional[str] = None,
    gpu: bool = False,
):
    """
    Lazily loads an EasyOCR reader instance supporting any combination of languages.
    If multiple incompatible scripts are requested (e.g. Devanagari + Japanese),
    it returns a MultiScriptOCRReader aggregator that manages sub-readers seamlessly.
    Runs on CPU (gpu=False) and caches weights in data/models/easyocr.
    """
    import easyocr

    if model_storage_directory is None:
        model_storage_directory = str(
            Path(__file__).resolve().parent.parent / "data" / "models" / "easyocr"
        )
    Path(model_storage_directory).mkdir(parents=True, exist_ok=True)
    user_network_dir = str(Path(model_storage_directory) / "user_network")
    Path(user_network_dir).mkdir(parents=True, exist_ok=True)

    # Handle universal auto / all languages mode
    if "all" in languages or languages == ("all",):
        # Default universal coverage: Latin + Devanagari
        target_groups = [["en", "hi"], ["en", "es", "fr", "de"]]
    else:
        target_groups = _group_languages_by_script(languages)

    readers = []
    for lang_list in target_groups:
        try:
            reader = easyocr.Reader(
                lang_list,
                gpu=gpu,
                model_storage_directory=model_storage_directory,
                user_network_directory=user_network_dir,
            )
            readers.append(reader)
        except Exception:
            # If one specific language model fails (e.g. offline without cached weights),
            # continue with the other script groups so OCR never crashes
            continue

    # Fallback to English reader if all specified readers failed
    if not readers:
        try:
            reader = easyocr.Reader(
                ["en"],
                gpu=gpu,
                model_storage_directory=model_storage_directory,
                user_network_directory=user_network_dir,
            )
            readers.append(reader)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize EasyOCR reader: {e}")

    # If only one script group is active, return that reader directly
    if len(readers) == 1:
        return readers[0]

    return MultiScriptOCRReader(readers)


def read_text_from_frames(
    reader,
    frames: List[Tuple[float, np.ndarray]],
    min_confidence: float = 0.4,
) -> dict:
    """
    Reads visible text across extracted keyframes using the provided reader
    (supports both single EasyOCR Reader and MultiScriptOCRReader).

    Parameters:
    - reader: EasyOCR Reader or MultiScriptOCRReader instance
    - frames: List of (time_seconds, bgr_image) tuples
    - min_confidence: Minimum detection confidence threshold (default: 0.4)

    Returns:
    - dict with keys:
        'lines': list of unique text strings in order of first appearance (case-insensitive)
        'hits': list of dicts [{'time': float, 'text': str, 'confidence': float}]
    """
    hits = []
    seen_lower = set()
    lines = []

    for time_sec, bgr_img in frames:
        results = reader.readtext(bgr_img)

        for item in results:
            if len(item) == 3:
                _, text, conf = item
            elif len(item) == 2:
                text, conf = item
            else:
                continue

            text_clean = str(text).strip()

            # Ignore results shorter than 2 characters
            if len(text_clean) < 2:
                continue

            # Filter by confidence threshold
            conf_val = float(conf)
            if conf_val < min_confidence:
                continue

            hits.append(
                {
                    "time": round(float(time_sec), 2),
                    "text": text_clean,
                    "confidence": round(conf_val, 2),
                }
            )

            # Track unique lines in order (case-insensitive deduplication)
            lowered = text_clean.lower()
            if lowered not in seen_lower:
                seen_lower.add(lowered)
                lines.append(text_clean)

    return {
        "lines": lines,
        "hits": hits,
    }
