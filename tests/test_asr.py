"""
tests/test_asr.py
Tests for speech recognition module (src/asr.py) and pipeline fault-tolerance.
Uses fake/mock objects to avoid downloading weights during automated testing.
"""

from types import SimpleNamespace
from pathlib import Path
import pytest

from src.asr import transcribe
from src.pipeline import analyze_video

TEST_CLIP = Path(__file__).parent.parent / "sample_videos" / "test_clip.mp4"


class FakeSegment:
    """Mock segment object matching faster-whisper's Segment structure."""
    def __init__(self, start: float, end: float, text: str):
        self.start = start
        self.end = end
        self.text = text


class FakeWhisperModel:
    """Mock WhisperModel that returns pre-defined segments without running inference."""
    def __init__(self, segments=None, language="en", language_probability=0.96):
        self.segments = segments or [
            FakeSegment(0.0, 2.5, "This is an anime recommendation."),
            FakeSegment(2.6, 5.0, "Make sure to watch episode one."),
        ]
        self.info = SimpleNamespace(
            language=language,
            language_probability=language_probability,
        )

    def transcribe(self, video_path, **kwargs):
        # Generator yielding segments, just like faster-whisper
        def _gen():
            for s in self.segments:
                yield s
        return _gen(), self.info


class BrokenWhisperModel:
    """Mock model that raises an unexpected runtime exception."""
    def transcribe(self, video_path, **kwargs):
        raise RuntimeError("Audio codec initialization failed")


def test_transcribe_with_fake_model():
    """Verify transcribe() unpacks segments generator into list and formats plain dict."""
    model = FakeWhisperModel()
    result = transcribe(model, "dummy_video.mp4")

    assert result["language"] == "en"
    assert result["language_probability"] == 0.96
    assert result["text"] == "This is an anime recommendation. Make sure to watch episode one."
    assert len(result["segments"]) == 2
    assert result["segments"][0] == {
        "start": 0.0,
        "end": 2.5,
        "text": "This is an anime recommendation.",
    }
    assert result["segments"][1] == {
        "start": 2.6,
        "end": 5.0,
        "text": "Make sure to watch episode one.",
    }


def test_one_step_fails_others_still_run():
    """
    Core project rule: if one step (e.g. speech) fails, the rest of the pipeline
    must continue and return video info + keyframes.
    """
    assert TEST_CLIP.exists(), "test_clip.mp4 must exist for pipeline integration test"

    broken_model = BrokenWhisperModel()
    result = analyze_video(str(TEST_CLIP), max_frames=8, whisper_model=broken_model)

    data = result["data"]
    frames = result["frames"]

    # 1. Speech failed and logged its error
    assert "speech" in data["errors"]
    assert "Audio codec initialization failed" in data["errors"]["speech"]
    assert data["speech"]["text"] == ""

    # 2. But video metadata succeeded
    assert data["video_info"]["duration_seconds"] == 12.0
    assert data["video_info"]["width"] == 360
    assert data["video_info"]["height"] == 640

    # 3. And keyframes succeeded
    assert len(frames) == 4

    # 4. Timings recorded for all steps
    assert "video_info" in data["timings_seconds"]
    assert "keyframes" in data["timings_seconds"]
    assert "speech" in data["timings_seconds"]


def test_no_audio_track_logs_warning_cleanly():
    """
    test_clip.mp4 has no audio track. Transcribing it should log an error in
    data['errors']['speech'] without crashing the pipeline.
    """
    assert TEST_CLIP.exists(), "test_clip.mp4 must exist"

    # Analyze with real transcribe path (or default loader) on silent video
    result = analyze_video(str(TEST_CLIP), max_frames=4, whisper_model=None)
    data = result["data"]

    # Either no audio track or model download unavailable offline
    assert "speech" in data["errors"]
    assert len(result["frames"]) == 4
