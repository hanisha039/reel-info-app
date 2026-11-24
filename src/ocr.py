"""
src/ocr.py
On-screen text extraction from video keyframes using EasyOCR.
Extracts visible text and filters results by confidence and length.
"""

from typing import List, Tuple, Optional
from pathlib import Path
import numpy as np


def load_ocr(languages: tuple = ("en",), model_storage_directory: Optional[str] = None):
    """
    Lazily loads an EasyOCR Reader instance.
    Runs on CPU with gpu=False as required.
    Stores model weights inside data/models/easyocr to avoid OS permission issues.
    """
    import easyocr

    if model_storage_directory is None:
        model_storage_directory = str(
            Path(__file__).resolve().parent.parent / "data" / "models" / "easyocr"
        )
    Path(model_storage_directory).mkdir(parents=True, exist_ok=True)

    return easyocr.Reader(
        list(languages),
        gpu=False,
        model_storage_directory=model_storage_directory,
    )


def read_text_from_frames(
    reader,
    frames: List[Tuple[float, np.ndarray]],
    min_confidence: float = 0.4,
) -> dict:
    """
    Reads visible text across extracted keyframes using the provided reader.

    Parameters:
    - reader: EasyOCR Reader instance (or mock reader in tests)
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
        # EasyOCR accepts OpenCV BGR arrays directly
        results = reader.readtext(bgr_img)

        for item in results:
            # EasyOCR returns (bbox, text, confidence)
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

            hits.append({
                "time": round(float(time_sec), 2),
                "text": text_clean,
                "confidence": round(conf_val, 2),
            })

            # Track unique lines in order (case-insensitive deduplication)
            lowered = text_clean.lower()
            if lowered not in seen_lower:
                seen_lower.add(lowered)
                lines.append(text_clean)

    return {
        "lines": lines,
        "hits": hits,
    }
