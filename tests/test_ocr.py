"""
tests/test_ocr.py
Tests for OCR text extraction module (src/ocr.py) using fake/mock readers.
Ensures testing without requiring model weight downloads.
"""

from pathlib import Path
import numpy as np
import pytest

from src.ocr import read_text_from_frames
from src.pipeline import analyze_video

TEST_CLIP = Path(__file__).parent.parent / "sample_videos" / "test_clip.mp4"


class FakeOCRReader:
    """Mock EasyOCR Reader returning pre-set detection bounding boxes and texts."""
    def __init__(self, detections_per_frame=None):
        # Default: simulate detection on 2 frames
        self.call_count = 0
        self.detections_per_frame = detections_per_frame

    def readtext(self, image):
        self.call_count += 1
        if self.detections_per_frame is not None:
            idx = (self.call_count - 1) % len(self.detections_per_frame)
            return self.detections_per_frame[idx]

        # Standard sample detections:
        # 1. High confidence valid text
        # 2. Short text (< 2 chars) -> should be filtered
        # 3. Low confidence (< 0.4) -> should be filtered
        # 4. Duplicate with different case -> should be deduplicated in 'lines'
        if self.call_count == 1:
            return [
                ([(0, 0), (100, 0), (100, 30), (0, 30)], "MANHWA RECOMMENDATION", 0.95),
                ([(0, 0), (10, 0), (10, 10), (0, 10)], "x", 0.99),       # too short (< 2)
                ([(0, 0), (50, 0), (50, 20), (0, 20)], "blurry text", 0.25),  # low conf (< 0.4)
            ]
        else:
            return [
                ([(0, 0), (100, 0), (100, 30), (0, 30)], "manhwa recommendation", 0.91),  # duplicate
                ([(0, 0), (80, 0), (80, 25), (0, 25)], "Top 3 reasons", 0.88),
            ]


class BrokenOCRReader:
    """Mock reader simulating runtime failure."""
    def readtext(self, image):
        raise RuntimeError("OCR model memory error")


def test_ocr_extraction_with_fake_reader():
    """Verify filtering (confidence, length) and case-insensitive unique lines."""
    reader = FakeOCRReader()
    fake_frames = [
        (0.0, np.zeros((100, 100, 3), dtype=np.uint8)),
        (3.0, np.zeros((100, 100, 3), dtype=np.uint8)),
    ]

    result = read_text_from_frames(reader, fake_frames, min_confidence=0.4)

    # Hits: only valid confidence (>=0.4) and length (>=2)
    # Frame 1 has 1 hit ("MANHWA RECOMMENDATION")
    # Frame 2 has 2 hits ("manhwa recommendation", "Top 3 reasons")
    assert len(result["hits"]) == 3
    assert result["hits"][0]["text"] == "MANHWA RECOMMENDATION"
    assert result["hits"][0]["time"] == 0.0
    assert result["hits"][0]["confidence"] == 0.95

    # Lines: case-insensitive unique lines preserved in appearance order
    assert len(result["lines"]) == 2
    assert result["lines"][0] == "MANHWA RECOMMENDATION"
    assert result["lines"][1] == "Top 3 reasons"


def test_ocr_failure_does_not_crash_pipeline():
    """Verify that if OCR fails, errors are captured and other steps continue."""
    assert TEST_CLIP.exists(), "test_clip.mp4 must exist"

    broken_reader = BrokenOCRReader()
    result = analyze_video(
        str(TEST_CLIP),
        max_frames=4,
        ocr_reader=broken_reader,
    )

    data = result["data"]
    frames = result["frames"]

    # 1. OCR error recorded
    assert "ocr" in data["errors"]
    assert "OCR model memory error" in data["errors"]["ocr"]

    # 2. Video info and keyframes still succeeded
    assert data["video_info"]["duration_seconds"] == 12.0
    assert len(frames) == 4
    assert "ocr" in data["timings_seconds"]


def test_ocr_empty_frames():
    """Test OCR on empty frames list returns empty results without crashing."""
    reader = FakeOCRReader()
    result = read_text_from_frames(reader, [])
    assert result["lines"] == []
    assert result["hits"] == []
