"""
tests/test_video_utils.py
Pytest tests for src/video_utils.py.

Run with:  .venv/Scripts/python -m pytest tests/ -v
"""

import os
import tempfile
from pathlib import Path

import pytest

from src.video_utils import extract_keyframes, get_video_info

# Path to the test clip created by scripts/make_test_video.py
TEST_CLIP = Path(__file__).parent.parent / "sample_videos" / "test_clip.mp4"


# ── Fixtures / helpers ────────────────────────────────────────────────────────

def skip_if_no_clip():
    """Skip a test if the sample clip hasn't been generated yet."""
    return pytest.mark.skipif(
        not TEST_CLIP.exists(),
        reason=f"Test clip not found: {TEST_CLIP}. "
               "Run scripts/make_test_video.py first.",
    )


# ── Tests ─────────────────────────────────────────────────────────────────────

@skip_if_no_clip()
def test_keyframes_default_gives_four():
    """
    The 12-second clip has 4 distinct colour scenes.
    With max_frames=8 and 1-second sampling we expect exactly 4 keyframes
    (one per scene; subsequent same-scene frames are filtered by min_change).
    """
    frames = extract_keyframes(str(TEST_CLIP), max_frames=8, every_seconds=1.0)
    assert len(frames) == 4, (
        f"Expected 4 keyframes (one per colour scene), got {len(frames)}"
    )
    # Each element must be (float, numpy array)
    for t, img in frames:
        assert isinstance(t, float)
        assert img.ndim == 3  # H x W x C (BGR)


@skip_if_no_clip()
def test_keyframes_max_two():
    """With max_frames=2 we must get exactly 2 keyframes."""
    frames = extract_keyframes(str(TEST_CLIP), max_frames=2, every_seconds=1.0)
    assert len(frames) == 2, (
        f"Expected 2 keyframes (max_frames=2), got {len(frames)}"
    )


def test_bad_file_raises_value_error():
    """
    A text file renamed .mp4 is not a valid video;
    get_video_info must raise ValueError, not crash with an unhandled exception.
    """
    # Create a tiny fake 'video' (just text bytes)
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(b"this is not a video file")
        fake_path = f.name

    try:
        with pytest.raises(ValueError):
            get_video_info(fake_path)
    finally:
        os.unlink(fake_path)
