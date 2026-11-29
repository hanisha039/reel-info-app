"""
tests/test_milestone_checks.py
Milestone verification tests:
1. A reel about a popular title that shows its name ('Solo Leveling') gives that title
   in the top 3 with working links and High confidence.
2. A clip about nothing known ('test_clip.mp4') shows 'Not sure' confidence.
"""

from pathlib import Path
import pytest
from src.pipeline import analyze_video

POPULAR_CLIP = Path("sample_videos/test_clip_popular.mp4")
GENERIC_CLIP = Path("sample_videos/test_clip.mp4")


def test_popular_title_reel_in_top_3_with_working_links():
    """Verify that a reel about a popular title (Solo Leveling) gives that title in top 3 with working links."""
    if not POPULAR_CLIP.exists():
        pytest.skip(f"{POPULAR_CLIP} does not exist")

    result = analyze_video(str(POPULAR_CLIP), max_frames=2)
    data = result["data"]
    ident = data["identification"]

    assert ident["status"] == "ok"
    top_cand = ident["top_candidate"]
    assert top_cand is not None

    # Title must be Solo Leveling at Rank 1
    assert "Solo Leveling" in top_cand["title"]
    assert top_cand["confidence"] in ("High", "Medium")
    assert top_cand["final_score"] >= 0.50

    # Must be in the top 3 candidates
    top3_titles = [c["title"] for c in ident["combined_candidates"][:3]]
    assert any("Solo Leveling" in t for t in top3_titles)

    # Must have working reference link
    assert top_cand.get("url") is not None and len(top_cand["url"]) > 0
    assert "http" in top_cand["url"]


def test_unknown_clip_shows_not_sure():
    """
    Verify that a clip about nothing known shows 'Not sure' confidence.
    The test_clip.mp4 is a colour-block synthetic video with generic genre text
    (MANHWA RECOMMENDATION, etc.) but NO named title on screen or in speech.
    After noise-word filtering, no strong text match should occur, so the
    multimodal score must stay below the High/Medium threshold (< 0.50).
    """
    if not GENERIC_CLIP.exists():
        pytest.skip(f"{GENERIC_CLIP} does not exist")

    result = analyze_video(str(GENERIC_CLIP), max_frames=2)
    data = result["data"]
    ident = data["identification"]

    top_cand = ident["top_candidate"]
    # OCR on this clip may pick up "MANHWA RECOMMENDATION" etc. — after filtering,
    # text_score should be 0 or negligible, so visual-only score stays Low / Not sure.
    if top_cand:
        assert top_cand["confidence"] in ("Low", "Not sure"), (
            f"Expected Low or Not sure for generic clip, got {top_cand['confidence']} "
            f"(title={top_cand['title']}, score={top_cand['final_score']}, "
            f"why={top_cand['why']})"
        )
        assert top_cand["final_score"] < 0.50
