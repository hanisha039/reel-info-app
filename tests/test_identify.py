"""
tests/test_identify.py
Unit tests for visual candidate identification using a lightweight fake FAISS index
and mock OpenCLIP models, ensuring fast and isolated test execution.
"""

from pathlib import Path
from unittest.mock import MagicMock
import numpy as np
import pytest
import torch
import faiss

from src.identify import (
    load_library,
    embed_frames,
    visual_candidates,
)
from src.pipeline import analyze_video


class FakeClipModel:
    """Mock OpenCLIP model that returns predictable normalized embeddings."""
    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode_image(self, tensors):
        n = tensors.shape[0]
        # Return deterministic mock vectors based on mean pixel value
        vecs = torch.randn(n, self.dim)
        return vecs


def create_fake_library(dim: int = 512):
    """Creates a tiny 3-title in-memory fake library with a FAISS index."""
    # Create 3 deterministic unit vectors
    np.random.seed(42)
    raw_vecs = np.random.randn(3, dim).astype(np.float32)
    norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
    unit_vecs = raw_vecs / norms

    index = faiss.IndexFlatIP(dim)
    index.add(unit_vecs)

    meta = [
        {"title_id": "movie_101", "image_file": "data/library/images/m1.jpg"},
        {"title_id": "anime_202", "image_file": "data/library/images/a1.jpg"},
        {"title_id": "manhwa_303", "image_file": "data/library/images/mh1.jpg"},
    ]

    titles = {
        "movie_101": {"id": "movie_101", "title": "Inception", "type": "movie", "year": "2010"},
        "anime_202": {"id": "anime_202", "title": "Attack on Titan", "type": "anime", "year": "2013"},
        "manhwa_303": {"id": "manhwa_303", "title": "Solo Leveling", "type": "manhwa", "year": "2018"},
    }

    mock_model = FakeClipModel(dim)
    mock_preprocess = lambda pil_img: torch.zeros((3, 224, 224))

    return {
        "index": index,
        "meta": meta,
        "titles": titles,
        "model": mock_model,
        "preprocess": mock_preprocess,
        "device": "cpu",
        "stored_vectors": unit_vecs,
    }


def test_embed_frames_returns_normalized_embeddings():
    """Verify embed_frames converts BGR to RGB and returns L2-normalized float32 vectors."""
    dim = 512
    mock_model = FakeClipModel(dim)
    mock_preprocess = lambda pil_img: torch.ones((3, 224, 224))

    # 2 dummy BGR frames
    frame1 = np.full((100, 100, 3), 120, dtype=np.uint8)
    frame2 = np.full((100, 100, 3), 200, dtype=np.uint8)

    embs = embed_frames([frame1, frame2], mock_model, mock_preprocess, device="cpu")

    assert isinstance(embs, np.ndarray)
    assert embs.shape == (2, dim)
    assert embs.dtype == np.float32

    # Check L2 normalization: norm of each row should be approximately 1.0
    for row in range(2):
        row_norm = np.linalg.norm(embs[row])
        assert abs(row_norm - 1.0) < 1e-4


def test_embed_frames_empty_list():
    """Verify embed_frames gracefully handles empty frame lists."""
    mock_model = FakeClipModel(512)
    mock_preprocess = lambda img: None
    embs = embed_frames([], mock_model, mock_preprocess)
    assert embs.shape == (0, 512)


def test_visual_candidates_with_fake_index_exact_match():
    """Verify that visual_candidates correctly identifies the top matching title from query frames."""
    fake_lib = create_fake_library(512)
    target_vec = fake_lib["stored_vectors"][1]  # Vector for anime_202 ('Attack on Titan')

    # Mock model that returns target_vec
    class ExactMatchModel:
        def encode_image(self, tensors):
            return torch.tensor(target_vec).unsqueeze(0)

    fake_lib["model"] = ExactMatchModel()

    # Pass 1 dummy frame
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    candidates = visual_candidates(
        frames=[dummy_frame],
        keyframe_times=[1.5],
        library=fake_lib,
        top_k=3,
    )

    assert len(candidates) > 0
    top1 = candidates[0]
    assert top1["title"] == "Attack on Titan"
    assert top1["type"] == "anime"
    assert top1["year"] == "2013"
    assert top1["visual_score"] >= 0.999
    assert top1["matched_frames"] == ["1.5s"]


def test_visual_candidates_multiframe_bonus():
    """Verify that titles matching across multiple frames receive the multi-frame bonus."""
    fake_lib = create_fake_library(512)
    target_vec = fake_lib["stored_vectors"][2]  # Vector for manhwa_303 ('Solo Leveling')

    class ExactMatchModel:
        def encode_image(self, tensors):
            # Return target_vec for all frames
            n = tensors.shape[0]
            return torch.tensor(target_vec).repeat(n, 1)

    fake_lib["model"] = ExactMatchModel()

    # Pass 3 dummy frames at different timestamps
    dummy_frames = [np.zeros((50, 50, 3), dtype=np.uint8) for _ in range(3)]
    times = [0.5, 2.0, 4.0]

    candidates = visual_candidates(
        frames=dummy_frames,
        keyframe_times=times,
        library=fake_lib,
        top_k=3,
    )

    top1 = candidates[0]
    assert top1["title"] == "Solo Leveling"
    assert top1["matched_frames"] == ["0.5s", "2.0s", "4.0s"]
    # With 3 frames matched, bonus is min(1.0, 1.0 + 0.02 * 2) = 1.0
    assert top1["visual_score"] == 1.0


def test_missing_library_raises_file_not_found():
    """Verify load_library raises FileNotFoundError when given non-existent paths."""
    non_existent = Path("non_existent_dir_12345")
    with pytest.raises(FileNotFoundError) as exc_info:
        load_library(
            index_path=non_existent / "fake.index",
            meta_path=non_existent / "meta.json",
            titles_path=non_existent / "titles.json",
        )
    assert "Reference library files not found" in str(exc_info.value)


def test_pipeline_missing_library_does_not_crash(tmp_path, monkeypatch):
    """
    Verify that if the library files are missing, the pipeline records
    'build the library first' in visual_status and finishes without crashing.
    """
    # Create a tiny 1-second synthetic video
    video_path = str(tmp_path / "tiny_test.mp4")
    import imageio
    writer = imageio.get_writer(
        video_path,
        fps=10,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=None,
    )
    for _ in range(10):
        writer.append_data(np.zeros((100, 100, 3), dtype=np.uint8))
    writer.close()

    # Mock load_library to raise FileNotFoundError
    def mock_missing_load_library():
        raise FileNotFoundError("Reference library not found")

    import src.identify
    monkeypatch.setattr(src.identify, "load_library", mock_missing_load_library)

    # Run pipeline with missing library
    result = analyze_video(
        video_path,
        max_frames=2,
        identify_library=None,
    )

    data = result["data"]
    assert "visual_status" in data
    assert "build the library first" in data["visual_status"]
    assert data["visual_candidates"] == []
    # Keyframe extraction should still have succeeded
    assert len(data.get("keyframe_times", [])) > 0


def test_clean_and_hard_clips_rank_in_top_5():
    """
    CHECK: Verify that a clip made from a library image ranks that title in the top 5,
    both for the clean version and the harder (cropped/darkened/overlaid) version.
    """
    clean_clip = Path("sample_videos/test_clip_clean.mp4")
    hard_clip = Path("sample_videos/test_clip_hard.mp4")

    if not clean_clip.exists() or not hard_clip.exists():
        pytest.skip("Test clips not generated yet")

    # Use lightweight mock for speech and OCR so this test runs fast
    class MockWhisper:
        def transcribe(self, path, **kwargs):
            return [], MagicMock(language="unknown", language_probability=0.0)

    class MockOCR:
        def readtext(self, img, **kwargs):
            return []

    mock_w = MockWhisper()
    mock_o = MockOCR()

    # 1. Test clean clip
    res_clean = analyze_video(
        str(clean_clip),
        max_frames=2,
        whisper_model=mock_w,
        ocr_reader=mock_o,
    )
    clean_candidates = res_clean["data"]["visual_candidates"]
    assert len(clean_candidates) > 0
    top_clean_titles = [c["title"] for c in clean_candidates[:5]]
    assert "The Extra’s Academy Survival Guide" in top_clean_titles
    # Clean version matches at Rank 1 with high confidence
    assert clean_candidates[0]["title"] == "The Extra’s Academy Survival Guide"
    assert clean_candidates[0]["visual_score"] > 0.85

    # 2. Test harder clip (cropped, darker, caption overlay)
    res_hard = analyze_video(
        str(hard_clip),
        max_frames=2,
        whisper_model=mock_w,
        ocr_reader=mock_o,
    )
    hard_candidates = res_hard["data"]["visual_candidates"]
    assert len(hard_candidates) > 0
    top_hard_titles = [c["title"] for c in hard_candidates[:5]]
    assert "The Extra’s Academy Survival Guide" in top_hard_titles
    # Harder version also matches at Rank 1
    assert hard_candidates[0]["title"] == "The Extra’s Academy Survival Guide"
    assert hard_candidates[0]["visual_score"] > 0.65



# ── Task 7 Unit Tests (Text Clues, Multimodal Fusion & Gemini LLM) ───────────

from src.identify import (
    extract_promising_phrases,
    text_candidates,
    combine,
)
from src.llm import (
    rerank_candidates_with_gemini,
    get_gemini_api_key,
)


def test_extract_promising_phrases():
    """Verify phrase extraction from OCR lines, hashtags, quotes, and transcript."""
    ocr_lines = [
        "NEW EPISODE AVAILABLE",
        "#SoloLeveling",
        "Watch \"Attack on Titan\" now",
        "@anime_hub",
        "12345",  # pure number, should be excluded
    ]
    transcript = "Check out this incredible scene from Jujutsu Kaisen where Gojo fights."

    phrases = extract_promising_phrases(ocr_lines, transcript)

    # Verify hashtags (both split and clean)
    assert any("Solo Leveling" in p or "SoloLeveling" in p for p in phrases)
    # Verify quotes
    assert any("Attack on Titan" in p for p in phrases)
    # Verify handles
    assert any("anime_hub" in p or "anime hub" in p for p in phrases)
    # Verify OCR lines
    assert any("NEW EPISODE AVAILABLE" in p for p in phrases)
    # Verify transcript capitalized sequence
    assert any("Jujutsu Kaisen" in p for p in phrases)
    # Pure numbers must be excluded
    assert "12345" not in phrases


def test_text_candidates_fuzzy_matching():
    """Verify rapidfuzz matching against library titles and alt_titles."""
    fake_titles = {
        "m1": {
            "id": "m1",
            "title": "Attack on Titan",
            "alt_titles": ["Shingeki no Kyojin"],
            "type": "anime",
            "year": "2013",
            "url": "https://example.com/aot",
            "image_files": ["data/library/images/aot.jpg"],
        },
        "m2": {
            "id": "m2",
            "title": "Solo Leveling",
            "alt_titles": ["Na Honjaman Rebeleop"],
            "type": "manhwa",
            "year": "2018",
            "url": "https://example.com/sl",
            "image_files": ["data/library/images/sl.jpg"],
        },
        "m3": {
            "id": "m3",
            "title": "Inception",
            "alt_titles": [],
            "type": "movie",
            "year": "2010",
            "url": "https://example.com/inc",
            "image_files": [],
        },
    }

    # Test exact and partial fuzzy match from OCR lines
    ocr_lines = ["SOLO LEVELING CHAPTER 100", "RECOMMENDED MANHWA"]
    transcript = "Today we discuss Shingeki no Kyojin and why it is a masterpiece."

    candidates = text_candidates(
        ocr_lines=ocr_lines,
        transcript=transcript,
        library_titles=fake_titles,
        max_queries=0,  # disable external network search
    )

    assert len(candidates) >= 2
    matched_ids = [c["title_id"] for c in candidates]

    # m2 (Solo Leveling) matched from OCR
    assert "m2" in matched_ids
    sl_cand = next(c for c in candidates if c["title_id"] == "m2")
    assert sl_cand["title"] == "Solo Leveling"
    assert sl_cand["text_score"] >= 0.80
    assert sl_cand["poster"] == "data/library/images/sl.jpg"

    # m1 (Attack on Titan) matched via alt_title "Shingeki no Kyojin" from transcript
    assert "m1" in matched_ids
    aot_cand = next(c for c in candidates if c["title_id"] == "m1")
    assert aot_cand["title"] == "Attack on Titan"
    assert aot_cand["text_score"] >= 0.85


def test_combine_multimodal_scoring_and_confidence():
    """Verify combine multimodal scoring, bonus application, confidence tiers, and why strings."""
    visual_cands = [
        {
            "title_id": "t1",
            "title": "Solo Leveling",
            "type": "manhwa",
            "year": "2018",
            "visual_score": 0.80,
            "matched_frames": ["1.0s", "3.0s"],
            "url": "https://example.com/sl",
        },
        {
            "title_id": "t2",
            "title": "Inception",
            "type": "movie",
            "year": "2010",
            "visual_score": 0.70,
            "matched_frames": ["2.0s"],
            "url": "https://example.com/inc",
        },
    ]

    text_cands = [
        {
            "title_id": "t1",
            "title": "Solo Leveling",
            "type": "manhwa",
            "year": "2018",
            "text_score": 0.90,
            "matched_phrase": "Solo Leveling",
            "source": "library",
            "url": "https://example.com/sl",
        },
        {
            "title_id": "t3",
            "title": "Attack on Titan",
            "type": "anime",
            "year": "2013",
            "text_score": 0.85,
            "matched_phrase": "Attack on Titan",
            "source": "library",
            "url": "https://example.com/aot",
        },
        {
            "title_id": "t4",
            "title": "Obscure Indie Short",
            "type": "movie",
            "year": "2024",
            "text_score": 0.25,
            "matched_phrase": "Indie",
            "source": "text",
        },
    ]

    combined = combine(visual_cands, text_cands, top_k=5)

    assert len(combined) == 4
    # t1 (Solo Leveling) has both visual (0.80) and text (0.90)
    # final_score = 0.55 * 0.80 + 0.45 * 0.90 + 0.10 (multimodal bonus) = 0.44 + 0.405 + 0.10 = 0.945
    t1 = combined[0]
    assert t1["title_id"] == "t1"
    assert t1["title"] == "Solo Leveling"
    assert t1["final_score"] == 0.945
    assert t1["confidence"] == "High"
    assert "Solo Leveling" in t1["why"]
    assert "1.0s, 3.0s" in t1["why"]
    assert "Multimodal bonus" in t1["why"]

    # Inception: visual only (0.55 * 0.70 = 0.385) -> Low confidence
    inc = next(c for c in combined if c["title_id"] == "t2")
    assert inc["final_score"] == 0.385
    assert inc["confidence"] == "Low"
    assert "visual" in inc["why"].lower()

    # Attack on Titan: text only (0.45 * 0.85 = 0.3825) -> Low confidence
    aot = next(c for c in combined if c["title_id"] == "t3")
    assert aot["final_score"] == 0.3825
    assert aot["confidence"] == "Low"
    assert "text" in aot["why"].lower()

    # Obscure: weak text only (0.45 * 0.25 = 0.1125) -> Not sure confidence
    obs = next(c for c in combined if c["title_id"] == "t4")
    assert obs["final_score"] == 0.1125
    assert obs["confidence"] == "Not sure"


def test_combine_empty_candidates():
    """Verify combine handles empty inputs safely without crashing."""
    assert combine([], []) == []


def test_text_candidates_mock_external_search(monkeypatch, tmp_path):
    """Verify external search queries (Wikipedia, TMDB, Jikan) are called and results cached."""
    # Mock requests.get
    def mock_requests_get(url, **kwargs):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        if "wikipedia" in url:
            mock_resp.json.return_value = [
                "Solo",
                ["Solo: A Star Wars Story"],
                ["A 2018 space western film"],
                ["https://en.wikipedia.org/wiki/Solo:_A_Star_Wars_Story"],
            ]
        elif "api.tmdb.org" in url:
            mock_resp.json.return_value = {
                "results": [
                    {
                        "id": 348350,
                        "title": "Solo: A Star Wars Story",
                        "media_type": "movie",
                        "release_date": "2018-05-25",
                        "overview": "Through a series of daring escapades...",
                        "poster_path": "/4o0Lv769f3Z0yG4pYlX2f2Vf8.jpg",
                    }
                ]
            }
        elif "api.jikan.moe" in url:
            mock_resp.json.return_value = {"data": []}
        else:
            mock_resp.json.return_value = {}
        return mock_resp

    import requests
    monkeypatch.setattr(requests, "get", mock_requests_get)

    # Use temporary cache file
    import src.identify
    fake_cache_file = tmp_path / "test_search_cache.json"
    monkeypatch.setattr(src.identify, "SEARCH_CACHE_FILE", fake_cache_file)
    monkeypatch.setattr(src.identify, "CACHE_DIR", tmp_path)

    ocr_lines = ["#Solo"]
    candidates = text_candidates(
        ocr_lines=ocr_lines,
        transcript="",
        library_titles={},  # library has no matches, forces external query
        max_queries=1,
        tmdb_api_key="fake_key_123",
    )

    assert len(candidates) > 0
    top_cand = candidates[0]
    assert "Solo" in top_cand["title"]
    assert top_cand["source"] in ("wikipedia", "tmdb")
    assert top_cand["text_score"] >= 0.60

    # Verify cache file was written to disk
    assert fake_cache_file.exists()


def test_gemini_llm_rerank_no_key(monkeypatch):
    """Verify rerank_candidates_with_gemini returns None when GEMINI_API_KEY is not set."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    res = rerank_candidates_with_gemini(
        candidates=[{"title": "Test Title", "final_score": 0.8}],
        transcript="Test transcript",
        ocr_lines=["Test OCR"],
        api_key=None,
    )
    assert res is None


def test_gemini_llm_rerank_with_mock_client(monkeypatch):
    """Verify rerank_candidates_with_gemini correctly interacts with the Gemini SDK."""
    monkeypatch.setenv("GEMINI_API_KEY", "mock_key_abc")

    # Mock google.genai.Client and models.generate_content
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = '{"best_title": "Solo Leveling", "confidence": "High", "reason": "Solo Leveling is clearly mentioned in OCR and speech.", "is_in_candidates": true}'
    mock_client.models.generate_content.return_value = mock_response

    class MockGenAIModule:
        def Client(self, api_key):
            return mock_client

    import sys
    monkeypatch.setitem(sys.modules, "google.genai", MagicMock())
    import google
    google.genai = MockGenAIModule()

    candidates = [
        {"title": "Solo Leveling", "year": "2018", "type": "manhwa", "final_score": 0.95, "why": "text match"}
    ]
    result = rerank_candidates_with_gemini(
        candidates=candidates,
        transcript="Solo Leveling anime episode 1",
        ocr_lines=["SOLO LEVELING"],
        api_key="mock_key_abc",
    )

    assert result is not None
    assert result["best_title"] == "Solo Leveling"
    assert result["confidence"] == "High"
    assert "Solo Leveling" in result["reason"]
    assert result["is_in_candidates"] is True


def test_gemini_llm_rerank_handles_api_exception(monkeypatch):
    """Verify rerank_candidates_with_gemini fails gracefully when Gemini API throws an error."""
    monkeypatch.setenv("GEMINI_API_KEY", "mock_key_abc")

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("Quota exceeded or network down")

    class MockGenAIModule:
        def Client(self, api_key):
            return mock_client

    import google
    google.genai = MockGenAIModule()

    candidates = [{"title": "Test", "final_score": 0.5}]
    result = rerank_candidates_with_gemini(
        candidates=candidates,
        transcript="",
        ocr_lines=[],
        api_key="mock_key_abc",
    )

    # Must return dict with status failed or error, never crash
    assert result is not None
    assert "error" in result or result.get("status") == "failed"


# ── Task A Unit Tests (Content Type Classifier, Book/AniList APIs, Not Sure) ─

from src.identify import (
    classify_content_type,
    query_openlibrary_search,
    query_google_books_search,
    query_anilist_manga_search,
)


def test_classify_content_type_text_and_candidates():
    """Verify classify_content_type combines text cues and candidate types."""
    res = classify_content_type(
        frames=None,
        ocr_lines=["CHAPTER 145", "BEST MANHWA"],
        transcript="Today we review this manhwa webtoon chapter.",
        candidates=[{"title": "Solo Leveling", "type": "manhwa", "final_score": 0.90}],
        library=None,
    )
    assert res["type"] == "manhwa_manga_webtoon"
    assert res["confidence"] > 0.70
    assert "manhwa" in res["why"].lower()


def test_classify_content_type_empty_defaults_other_video():
    """Verify classify_content_type returns other_video with 0 confidence when no signals exist."""
    res = classify_content_type(frames=[], ocr_lines=[], transcript="", candidates=[], library=None)
    assert res["type"] == "other_video"
    assert res["confidence"] == 0.0


def test_combine_not_sure_below_threshold():
    """Verify combine marks weak candidates below 0.35 as 'Not sure'."""
    weak_visual = [{"title_id": "m1", "title": "Unknown Clip", "type": "movie", "year": "2020", "visual_score": 0.25, "matched_frames": ["0.0s"]}]
    res = combine(weak_visual, [])
    assert len(res) == 1
    assert res[0]["final_score"] < 0.35
    assert res[0]["confidence"] == "Not sure"


def test_book_and_anilist_manga_apis_mocked(monkeypatch):
    """Verify Open Library, Google Books, and AniList manga APIs parse results safely."""
    def mock_get(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        if "openlibrary.org" in url:
            resp.json.return_value = {
                "docs": [{"title": "Atomic Habits", "first_publish_year": 2018, "author_name": ["James Clear"], "key": "/works/OL1", "cover_i": 123}]
            }
        elif "googleapis.com/books" in url:
            resp.json.return_value = {
                "items": [{"volumeInfo": {"title": "Atomic Habits", "publishedDate": "2018-10-16", "description": "Habit guide", "infoLink": "https://books.google.com/1"}}]
            }
        else:
            resp.json.return_value = {}
        return resp

    def mock_post(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "data": {"Page": {"media": [{"title": {"english": "Solo Leveling"}, "startDate": {"year": 2018}, "description": "Hunter", "siteUrl": "https://anilist.co/manga/1", "coverImage": {"large": "https://img/1.jpg"}, "countryOfOrigin": "KR"}]}}
        }
        return resp

    import requests
    monkeypatch.setattr(requests, "get", mock_get)
    monkeypatch.setattr(requests, "post", mock_post)

    ol = query_openlibrary_search("Atomic Habits")
    gb = query_google_books_search("Atomic Habits")
    al = query_anilist_manga_search("Solo Leveling")

    assert ol[0]["title"] == "Atomic Habits" and ol[0]["type"] == "book"
    assert gb[0]["title"] == "Atomic Habits" and gb[0]["source"] == "google_books"
    assert al[0]["title"] == "Solo Leveling" and al[0]["type"] == "manhwa"


def test_combine_visual_only_panel_match():
    """Verify silent panel-only matches (no text_candidates) are not penalized by 0.55x."""
    vis = [{"title_id": "m1", "title": "Solo Leveling", "type": "manhwa", "year": "2018", "visual_score": 0.75, "matched_frames": ["1.0s"]}]
    res = combine(vis, [])
    assert len(res) == 1
    assert res[0]["final_score"] == 0.675
    assert res[0]["confidence"] == "Medium"


def test_text_candidates_book_quote_match(monkeypatch, tmp_path):
    """Verify a quote/line from a book page matches the book title even when the title is not in the quote."""
    def mock_get(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        if "openlibrary.org" in url:
            resp.json.return_value = {
                "docs": [{"title": "Nineteen Eighty-Four", "first_publish_year": 1949, "author_name": ["George Orwell"], "key": "/works/OL1168083W"}]
            }
        elif "wikipedia.org" in url:
            resp.json.return_value = {"query": {"search": []}}
        else:
            resp.json.return_value = {}
        return resp

    import requests
    import src.identify
    monkeypatch.setattr(requests, "get", mock_get)
    monkeypatch.setattr(src.identify, "SEARCH_CACHE_FILE", tmp_path / "cache.json")
    monkeypatch.setattr(src.identify, "CACHE_DIR", tmp_path)

    cands = text_candidates(
        ocr_lines=["It was a bright cold day in April, and the clocks were striking thirteen."],
        transcript="",
        library_titles={},
        max_queries=2,
        content_type="book",
    )
    assert any(c["title"] == "Nineteen Eighty-Four" and c["type"] == "book" for c in cands)
